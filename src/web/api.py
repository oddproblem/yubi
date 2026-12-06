"""
Request handlers for the web UI, written as plain functions.

Every handler takes a JSON-decoded dict and returns a JSON-serializable
dict. Nothing here knows about HTTP: the server in server.py only routes,
decodes and encodes. That keeps all validation and behaviour unit-testable
without starting a server.

Safety boundaries enforced here (the UI is untrusted input):
  * every numeric input is type-checked and range-limited (see LIMITS);
  * request sizes are capped so one call cannot pin the CPU for minutes
    (GP fitting is O(n^3) in the number of comparables);
  * fitted engines are cached (bounded LRU) and fits are serialized, so
    concurrent identical requests fit once and memory stays bounded.
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections import OrderedDict
from datetime import date
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.data.synthetic_market import RATING_SCALE, SECTORS, generate_market
from src.engine.daycount import (
    BondTermSheet, DayCount, accrued_interest, clean_price,
    discount_cashflows, generate_cashflow_schedule, year_fraction,
)
from src.engine.valuation import INTERVAL_TYPES, MIN_COMPARABLES, IlliquidValuationEngine

LIMITS = {
    "seed": (0, 2**31 - 1),
    "comparables": (MIN_COMPARABLES, 2000),
    "confidence": (0.01, 0.999),
    "sector_idx": (-1_000_000, 1_000_000),
    "targets": (1, 1000),
    "duration": (0.05, 50.0),
    "liquidity_score": (0.0, 1.0),
    "base_yield": (-0.05, 0.5),
    "yield_rate": (-0.05, 1.0),
    "coupon_rate": (0.0, 1.0),
    "face_value": (0.01, 1e9),
    "bonds_per_request": (1, 200),
    "sweep_points": (5, 200),
    "schedule_years": (0, 100),
}
CALIBRATION_LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
SWEEP_FEATURES = {
    "duration": (0.5, 30.0),
    "rating_score": (0, 6),
    "liquidity_score": (0.0, 1.0),
}
_CACHE_SIZE = 8
_MAX_CONCURRENT_FITS = 2
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ApiError(ValueError):
    """A client error: bad input. Carries an HTTP status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ----------------------------------------------------------------------
# input validation helpers
# ----------------------------------------------------------------------
def _get(params: dict, key: str, default: Any = None) -> Any:
    if not isinstance(params, dict):
        raise ApiError("request body must be a JSON object")
    return params.get(key, default)


def _number(v: Any, key: str) -> float:
    """Any JSON number that fits in a finite float; rejects bools, strings,
    NaN/Infinity and integers too large for a float."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ApiError(f"'{key}' must be a finite number")
    try:
        f = float(v)
    except OverflowError:
        raise ApiError(f"'{key}' is out of range") from None
    if not math.isfinite(f):
        raise ApiError(f"'{key}' must be a finite number")
    return f


def _int(params: dict, key: str, default: int | None = None, limit: str | None = None) -> int:
    v = _get(params, key, default)
    if v is None:
        raise ApiError(f"'{key}' is required")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ApiError(f"'{key}' must be an integer")
    f = _number(v, key)
    if not f.is_integer():
        raise ApiError(f"'{key}' must be an integer")
    lo, hi = LIMITS[limit or key]
    if not lo <= f <= hi:
        raise ApiError(f"'{key}' must be between {lo} and {hi}")
    return int(f)


def _float(params: dict, key: str, default: float | None = None, limit: str | None = None) -> float:
    v = _get(params, key, default)
    if v is None:
        raise ApiError(f"'{key}' is required")
    f = _number(v, key)
    lo, hi = LIMITS[limit or key]
    if not lo <= f <= hi:
        raise ApiError(f"'{key}' must be between {lo} and {hi}")
    return f


def _int_choice(params: dict, key: str, options, default=None) -> int:
    v = _get(params, key, default)
    if isinstance(v, bool) or not isinstance(v, int) or v not in options:
        raise ApiError(f"'{key}' must be one of {list(options)}")
    return v


def _choice(params: dict, key: str, options, default=None):
    v = _get(params, key, default)
    if not isinstance(v, str) or v not in options:
        raise ApiError(f"'{key}' must be one of {list(options)}")
    return v


def _date(params: dict, key: str) -> date:
    v = _get(params, key)
    if not isinstance(v, str) or not _DATE_RE.match(v):
        raise ApiError(f"'{key}' must be a date string YYYY-MM-DD")
    try:
        return date.fromisoformat(v)
    except ValueError:
        raise ApiError(f"'{key}' is not a valid date (YYYY-MM-DD)") from None


def _confidence(params: dict) -> float:
    return _float(params, "confidence", 0.95)


def _day_count(params: dict, key: str = "day_count") -> DayCount:
    value = _choice(params, key, [d.value for d in DayCount], DayCount.THIRTY_360.value)
    return DayCount(value)


def _rating(value: Any, where: str) -> int:
    message = f"{where}: rating must be one of {list(RATING_SCALE)} or 0-6"
    if isinstance(value, str):
        if value.upper() in RATING_SCALE:
            return RATING_SCALE[value.upper()]
        raise ApiError(message)
    try:
        f = _number(value, "rating")
    except ApiError:
        raise ApiError(message) from None
    if not f.is_integer() or not 0 <= f <= 6:
        raise ApiError(message)
    return int(f)


def _bond(raw: Any, i: int) -> dict:
    where = f"bond {i + 1}"
    if not isinstance(raw, dict):
        raise ApiError(f"{where} must be an object")
    try:
        sector = _int(raw, "sector_idx")
    except ApiError as e:
        raise ApiError(f"{where}: {e}") from None
    bond_id = raw.get("bond_id") or f"BOND{i + 1}"
    if not isinstance(bond_id, str) or len(bond_id) > 64:
        raise ApiError(f"{where}: bond_id must be a string of at most 64 characters")
    try:
        duration = _float(raw, "duration")
        liquidity = _float(raw, "liquidity_score")
    except ApiError as e:
        raise ApiError(f"{where}: {e}") from None
    return {
        "bond_id": bond_id,
        "duration": duration,
        "rating_score": _rating(raw.get("rating_score", raw.get("rating")), where),
        "sector_idx": sector,
        "liquidity_score": liquidity,
    }


# ----------------------------------------------------------------------
# fitted-engine cache
# ----------------------------------------------------------------------
class EngineCache:
    """Bounded LRU of fitted engines keyed by (seed, n_comparables).

    Locking is per market: requests for a market that is already cached
    never wait, even while another market is being fitted. Two requests for
    the same uncached market wait on that market's lock, so it is fitted
    exactly once. A semaphore caps simultaneous fits, because GP fitting is
    CPU-bound and NumPy already uses several cores.

    The fitted engine depends only on the comparables, which depend only on
    (seed, n_comparables); the illiquid targets are regenerated per request
    (milliseconds), so asking for a different number of targets reuses the
    fit.
    """

    def __init__(self, size: int = _CACHE_SIZE, max_concurrent_fits: int = _MAX_CONCURRENT_FITS):
        self.size = size
        self._items: OrderedDict[tuple, tuple] = OrderedDict()
        self._lock = threading.Lock()                 # guards _items and _key_locks only
        self._key_locks: dict[tuple, threading.Lock] = {}
        self._fit_slots = threading.Semaphore(max_concurrent_fits)
        self.hits = 0
        self.misses = 0

    def _lookup(self, key):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self.hits += 1
                return self._items[key]
            return None

    def get(self, seed: int, n_comparables: int, n_targets: int):
        key = (seed, n_comparables)
        comparables, illiquid = generate_market(n_comparables, n_targets, seed)
        found = self._lookup(key)
        if found is None:
            with self._lock:
                key_lock = self._key_locks.setdefault(key, threading.Lock())
            with key_lock:
                found = self._lookup(key)  # another request may have fitted it meanwhile
                if found is None:
                    with self._fit_slots:
                        t0 = time.perf_counter()
                        engine = IlliquidValuationEngine(random_state=0).fit(comparables)
                        fit_ms = (time.perf_counter() - t0) * 1000
                    with self._lock:
                        self.misses += 1
                        self._items[key] = (engine, fit_ms)
                        while len(self._items) > self.size:
                            evicted, _ = self._items.popitem(last=False)
                            self._key_locks.pop(evicted, None)
                    return engine, comparables, illiquid, fit_ms, False
        engine, fit_ms = found
        return engine, comparables, illiquid, fit_ms, True

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._key_locks.clear()


CACHE = EngineCache()


def _market(params: dict):
    seed = _int(params, "seed", 42)
    n_comp = _int(params, "comparables", 400)
    n_tgt = _int(params, "targets", 60)
    return (seed, n_comp, n_tgt, *CACHE.get(seed, n_comp, n_tgt))


def _result_dict(r) -> dict:
    return {
        "bond_id": r.bond_id,
        "point_estimate_spread_bps": r.point_estimate_spread_bps,
        "std_bps": r.std_bps,
        "ci_low_bps": r.ci_low_bps,
        "ci_high_bps": r.ci_high_bps,
        "confidence_level": r.confidence_level,
        "is_extrapolation": r.is_extrapolation,
    }


def _coverage(results, values) -> float:
    return float(np.mean([r.ci_low_bps <= v <= r.ci_high_bps for r, v in zip(results, values)]))


# ----------------------------------------------------------------------
# handlers
# ----------------------------------------------------------------------
def meta(_: dict | None = None) -> dict:
    return {
        "ratings": list(RATING_SCALE),
        "sectors": SECTORS,
        "day_counts": [d.value for d in DayCount],
        "interval_types": list(INTERVAL_TYPES),
        "sweep_features": list(SWEEP_FEATURES),
        "limits": {k: list(v) for k, v in LIMITS.items()},
        "cache": {"hits": CACHE.hits, "misses": CACHE.misses},
    }


def run_market(params: dict) -> dict:
    """Generate a market, fit (or reuse) the engine, price every target and
    score it against the hidden truth."""
    confidence = _confidence(params)
    interval = _choice(params, "interval", INTERVAL_TYPES, "fair_value")
    seed, n_comp, n_tgt, engine, comparables, illiquid, fit_ms, cached = _market(params)

    t0 = time.perf_counter()
    results = engine.predict(illiquid, confidence_level=confidence, interval=interval)
    predict_ms = (time.perf_counter() - t0) * 1000

    truth = illiquid["true_spread_bps"].to_numpy()
    quotes = illiquid["observed_spread_bps"].to_numpy()
    scored = truth if interval == "fair_value" else quotes
    errors = np.array([r.point_estimate_spread_bps - t for r, t in zip(results, truth)])
    naive = float(np.mean(np.abs(truth - comparables["observed_spread_bps"].mean())))

    calibration = []
    for level in CALIBRATION_LEVELS:
        fair = engine.predict(illiquid, confidence_level=level, interval="fair_value")
        quote = engine.predict(illiquid, confidence_level=level, interval="observed_quote")
        calibration.append({"level": level, "fair_value_vs_truth": _coverage(fair, truth),
                            "observed_quote_vs_quote": _coverage(quote, quotes)})

    rows = []
    for r, (_, b) in zip(results, illiquid.iterrows()):
        d = _result_dict(r)
        d.update({
            "duration": float(b.duration), "rating": b.rating, "sector": b.sector,
            "liquidity_score": float(b.liquidity_score),
            "true_spread_bps": float(b.true_spread_bps),
            "covered": bool(r.ci_low_bps <= (b.true_spread_bps if interval == "fair_value"
                                             else b.observed_spread_bps) <= r.ci_high_bps),
        })
        rows.append(d)

    return {
        "settings": {"seed": seed, "comparables": n_comp, "targets": n_tgt,
                     "confidence": confidence, "interval": interval},
        "summary": {
            "empirical_coverage": _coverage(results, scored),
            "mean_absolute_error_bps": float(np.mean(np.abs(errors))),
            "median_absolute_error_bps": float(np.median(np.abs(errors))),
            "max_absolute_error_bps": float(np.max(np.abs(errors))),
            "naive_baseline_mae_bps": naive,
            "mean_interval_width_bps": float(np.mean([r.ci_high_bps - r.ci_low_bps for r in results])),
            "fitted_quote_noise_std_bps": engine.quote_noise_std_bps,
            "n_extrapolation_flags": int(sum(r.is_extrapolation for r in results)),
        },
        "timing": {"fit_ms": fit_ms, "predict_ms": predict_ms, "engine_cached": cached},
        "kernel": str(engine._gp.kernel_),
        "calibration": calibration,
        "valuations": rows,
        "comparables_sample": comparables[["duration", "rating_score", "liquidity_score",
                                           "observed_spread_bps"]].head(400).round(4).to_dict("records"),
    }


def price_bonds(params: dict) -> dict:
    """Price user-defined bonds against a fitted market."""
    raw = _get(params, "bonds")
    if not isinstance(raw, list):
        raise ApiError("'bonds' must be a list")
    lo, hi = LIMITS["bonds_per_request"]
    if not lo <= len(raw) <= hi:
        raise ApiError(f"'bonds' must contain between {lo} and {hi} bonds")
    bonds = [_bond(b, i) for i, b in enumerate(raw)]
    confidence = _confidence(params)
    base_yield = _float(params, "base_yield", 0.04)
    _, _, _, engine, *_ = _market(params)

    frame = pd.DataFrame(bonds)
    fair = engine.predict(frame, confidence_level=confidence, interval="fair_value")
    quote = engine.predict(frame, confidence_level=confidence, interval="observed_quote")
    out = []
    for b, f, q in zip(bonds, fair, quote):
        price = lambda s: engine.spread_to_price(s, base_yield, b["duration"])
        out.append({
            **b,
            "fair_value": _result_dict(f),
            "observed_quote": _result_dict(q),
            "price": price(f.point_estimate_spread_bps),
            # price falls as spread rises, so the bounds swap
            "price_low": price(f.ci_high_bps),
            "price_high": price(f.ci_low_bps),
        })
    return {"base_yield": base_yield, "confidence": confidence, "bonds": out}


def sensitivity(params: dict) -> dict:
    """Sweep one feature of a base bond across a range and return the
    estimate and both interval types at each point."""
    feature = _choice(params, "feature", list(SWEEP_FEATURES), "duration")
    base = _bond(_get(params, "base", {}), 0)
    confidence = _confidence(params)
    points = _int(params, "points", 40, limit="sweep_points")
    lo, hi = SWEEP_FEATURES[feature]
    _, _, _, engine, comparables, *_ = _market(params)

    if feature == "rating_score":
        xs = np.arange(lo, hi + 1, dtype=float)
    else:
        xs = np.linspace(lo, hi, points)
    frame = pd.DataFrame([{**base, feature: x, "bond_id": f"P{i}"} for i, x in enumerate(xs)])
    fair = engine.predict(frame, confidence_level=confidence, interval="fair_value")
    quote = engine.predict(frame, confidence_level=confidence, interval="observed_quote")
    observed_range = [float(comparables[feature].min()), float(comparables[feature].max())]
    return {
        "feature": feature,
        "base": base,
        "observed_range": observed_range,
        "points": [
            {"x": float(x), "mean": f.point_estimate_spread_bps,
             "fair_low": f.ci_low_bps, "fair_high": f.ci_high_bps,
             "quote_low": q.ci_low_bps, "quote_high": q.ci_high_bps,
             "std": f.std_bps, "is_extrapolation": f.is_extrapolation}
            for x, f, q in zip(xs, fair, quote)
        ],
    }


def day_count(params: dict) -> dict:
    start, end = _date(params, "start"), _date(params, "end")
    if end < start:
        raise ApiError("'end' must not be before 'start'")
    if (end - start).days > 366 * LIMITS["schedule_years"][1]:
        raise ApiError("date range is too long")
    return {
        "start": start.isoformat(), "end": end.isoformat(), "actual_days": (end - start).days,
        "fractions": {d.value: year_fraction(start, end, d) for d in DayCount},
    }


def cashflows(params: dict) -> dict:
    face = _float(params, "face_value", 100.0)
    coupon = _float(params, "coupon_rate", 0.05)
    freq = _int_choice(params, "coupons_per_year", [1, 2, 3, 4, 6, 12], 2)
    issue, maturity, settlement = (_date(params, k) for k in ("issue_date", "maturity_date", "settlement_date"))
    yld = _float(params, "yield_rate", 0.05)
    dc = _day_count(params)
    if maturity <= issue:
        raise ApiError("'maturity_date' must be after 'issue_date'")
    if (maturity - issue).days > 366 * LIMITS["schedule_years"][1]:
        raise ApiError(f"bond life must be at most {LIMITS['schedule_years'][1]} years")
    if not issue <= settlement < maturity:
        raise ApiError("'settlement_date' must be on or after issue and before maturity")

    sheet = BondTermSheet(face, coupon, freq, issue, maturity, dc)
    flows = generate_cashflow_schedule(sheet)
    dirty = discount_cashflows(flows, settlement, yld, dc, compounding_per_year=freq)
    accrued = accrued_interest(sheet, settlement)
    return {
        "schedule": [{"date": cf.date.isoformat(), "amount": cf.amount,
                      "is_principal": cf.is_principal, "after_settlement": cf.date > settlement}
                     for cf in flows],
        "accrued_interest": accrued,
        "dirty_price": dirty,
        "clean_price": clean_price(dirty, sheet, settlement),
    }


def invariant_checks(params: dict) -> dict:
    """Run the engine's key invariants live against the selected market."""
    seed, n_comp, n_tgt, engine, comparables, illiquid, *_ = _market(params)
    checks = []

    def check(name: str, fn: Callable[[], tuple[bool, str]]):
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception as e:  # report, never crash the endpoint
            ok, detail = False, f"raised {type(e).__name__}: {e}"
        checks.append({"name": name, "passed": bool(ok), "detail": detail,
                       "ms": (time.perf_counter() - t0) * 1000})

    base = {"bond_id": "B", "duration": 6.0, "rating_score": 3, "sector_idx": 1, "liquidity_score": 0.2}

    def monotone():
        spreads = [engine.predict(pd.DataFrame([{**base, "rating_score": r}]))[0].point_estimate_spread_bps
                   for r in range(7)]
        ok = all(b > a for a, b in zip(spreads, spreads[1:]))
        return ok, "AAA..CCC: " + ", ".join(f"{s:.0f}" for s in spreads) + " bps"

    def extrapolation():
        inside = engine.predict(pd.DataFrame([base]))[0]
        outside = engine.predict(pd.DataFrame([{**base, "duration": 45.0}]))[0]
        ok = outside.is_extrapolation and not inside.is_extrapolation and outside.std_bps > inside.std_bps
        return ok, f"std in range {inside.std_bps:.2f} bps, at 45y {outside.std_bps:.2f} bps (flagged={outside.is_extrapolation})"

    def determinism():
        again = IlliquidValuationEngine(random_state=0).fit(comparables)
        a = engine.predict(illiquid); b = again.predict(illiquid)
        diff = max(abs(x.point_estimate_spread_bps - y.point_estimate_spread_bps) for x, y in zip(a, b))
        return diff < 1e-9, f"max difference after refit {diff:.2e} bps"

    def nesting():
        narrow = engine.predict(illiquid, confidence_level=0.8)
        wide = engine.predict(illiquid, confidence_level=0.99)
        ok = all(w.ci_low_bps < n.ci_low_bps and n.ci_high_bps < w.ci_high_bps for n, w in zip(narrow, wide))
        return ok, f"80% intervals nested inside 99% for {len(narrow)} bonds"

    def quote_wider():
        f = engine.predict(illiquid, interval="fair_value"); q = engine.predict(illiquid, interval="observed_quote")
        ok = all(b.std_bps > a.std_bps for a, b in zip(f, q))
        return ok, f"mean std fair {np.mean([a.std_bps for a in f]):.2f} vs quote {np.mean([b.std_bps for b in q]):.2f} bps"

    def baseline():
        r = engine.predict(illiquid); t = illiquid["true_spread_bps"].to_numpy()
        mae = np.mean([abs(a.point_estimate_spread_bps - x) for a, x in zip(r, t)])
        naive = np.mean(np.abs(t - comparables["observed_spread_bps"].mean()))
        return mae < 0.5 * naive, f"engine MAE {mae:.2f} bps vs naive mean {naive:.1f} bps"

    def rejects_bad_input():
        bad = [pd.DataFrame([{**base, "sector_idx": 2.5}]),
               pd.DataFrame([{**base, "duration": float("nan")}]),
               pd.DataFrame([base]).drop(columns=["rating_score"])]
        caught = 0
        for frame in bad:
            try:
                engine.predict(frame)
            except (KeyError, ValueError):
                caught += 1
        return caught == len(bad), f"{caught}/{len(bad)} malformed inputs rejected"

    def par_bond():
        sheet = BondTermSheet(100, 0.05, 2, date(2025, 1, 1), date(2030, 1, 1), DayCount.THIRTY_360)
        pv = discount_cashflows(generate_cashflow_schedule(sheet), date(2025, 1, 1), 0.05, DayCount.THIRTY_360)
        return abs(pv - 100) < 1e-9, f"5y 5% par bond at 5% yield prices {pv:.9f}"

    check("Worse rating never lowers the spread", monotone)
    check("Out-of-range bond is flagged and less certain", extrapolation)
    check("Refit reproduces identical estimates", determinism)
    check("Higher confidence gives nested, wider intervals", nesting)
    check("Quote interval is wider than fair-value interval", quote_wider)
    check("Beats naive comparable-mean baseline by 2x", baseline)
    check("Malformed bonds are rejected, not priced", rejects_bad_input)
    check("Par bond prices at exactly 100", par_bond)
    return {"settings": {"seed": seed, "comparables": n_comp, "targets": n_tgt},
            "passed": sum(c["passed"] for c in checks), "total": len(checks), "checks": checks}


ROUTES: dict[str, Callable[[dict], dict]] = {
    "market": run_market,
    "price": price_bonds,
    "sensitivity": sensitivity,
    "daycount": day_count,
    "cashflows": cashflows,
    "checks": invariant_checks,
}
