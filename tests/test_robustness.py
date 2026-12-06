"""
Regression tests for defects found by an adversarial review, plus the
engine's hard input boundaries. Each test names the failure it prevents.
"""
import json
import socket
import threading
import time
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.gaussian_process.kernels import RBF

from src.data.synthetic_market import generate_market
from src.engine.daycount import (
    BondTermSheet, DayCount, accrued_interest, clean_price, discount_cashflows,
    generate_cashflow_schedule,
)
from src.engine.kernels import OnColumns
from src.engine.valuation import MIN_COMPARABLES, IlliquidValuationEngine
from src.web import api
from src.web.server import make_server


# ----------------------------------------------------------------------
# day count: short first coupons
# ----------------------------------------------------------------------
@pytest.mark.parametrize("issue, maturity", [
    (date(2025, 2, 28), date(2026, 3, 1)),   # one-day first period
    (date(2025, 3, 17), date(2030, 1, 1)),   # off-cycle issue
    (date(2025, 1, 1), date(2025, 1, 2)),    # one-day bond
    (date(2024, 11, 30), date(2027, 5, 31)), # month-end, off-cycle
])
def test_off_cycle_bond_prices_at_par_at_its_coupon_yield(issue, maturity):
    """A short first period used to pay a full coupon (a 1-day stub paid
    2.5), so an off-cycle 5% bond priced at 101.66 at a 5% yield."""
    sheet = BondTermSheet(100, 0.05, 2, issue, maturity, DayCount.ACT_365)
    pv = discount_cashflows(generate_cashflow_schedule(sheet), issue, 0.05, DayCount.ACT_365)
    assert pv == pytest.approx(100.0, abs=0.05)


def test_stub_coupon_is_prorated_and_accrual_reaches_it():
    sheet = BondTermSheet(100, 0.06, 2, date(2025, 4, 1), date(2027, 1, 1), DayCount.THIRTY_360)
    first = generate_cashflow_schedule(sheet)[0]
    assert first.date == date(2025, 7, 1)
    assert first.amount == pytest.approx(3.0 * 90 / 180)  # 3 of 6 months in 30/360
    assert accrued_interest(sheet, date(2025, 6, 30)) == pytest.approx(3.0 * 89 / 180)


@pytest.mark.parametrize("dc", list(DayCount))
def test_accrued_interest_is_monotone_within_every_period(dc):
    sheet = BondTermSheet(100, 0.07, 4, date(2024, 2, 13), date(2026, 11, 30), dc)
    coupon = 100 * 0.07 / 4
    d, last, prev_cf = sheet.issue_date, -1.0, None
    cf_dates = {cf.date for cf in generate_cashflow_schedule(sheet)}
    while d < sheet.maturity_date:
        ai = accrued_interest(sheet, d)
        assert 0.0 <= ai <= coupon + 1e-12
        if d in cf_dates:
            assert ai == 0.0
        else:
            assert ai >= last - 1e-12
        last = ai
        d = date.fromordinal(d.toordinal() + 1)


def test_clean_plus_accrued_equals_dirty():
    sheet = BondTermSheet(100, 0.045, 2, date(2025, 3, 17), date(2031, 9, 30), DayCount.THIRTY_360_US)
    flows = generate_cashflow_schedule(sheet)
    s = date(2026, 1, 20)
    dirty = discount_cashflows(flows, s, 0.05, sheet.day_count)
    assert clean_price(dirty, sheet, s) + accrued_interest(sheet, s) == pytest.approx(dirty)


def test_coupons_per_year_must_be_a_true_integer():
    for bad in (2.0, True):
        with pytest.raises(ValueError):
            generate_cashflow_schedule(BondTermSheet(100, .05, bad, date(2025, 1, 1), date(2030, 1, 1)))


# ----------------------------------------------------------------------
# engine boundaries
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def engine_and_targets():
    comparables, illiquid = generate_market(200, 10, seed=12)
    return IlliquidValuationEngine(random_state=0).fit(comparables), illiquid


def test_refuses_to_fit_on_too_few_comparables():
    """With one comparable the engine used to return +/-0.06 bps intervals."""
    comparables, _ = generate_market(MIN_COMPARABLES - 1, 1, seed=1)
    with pytest.raises(ValueError, match="at least"):
        IlliquidValuationEngine().fit(comparables)


def test_refuses_constant_spreads():
    comparables, _ = generate_market(150, 1, seed=1)
    comparables["observed_spread_bps"] = 200.0
    with pytest.raises(ValueError, match="zero variance"):
        IlliquidValuationEngine().fit(comparables)


@pytest.mark.parametrize("level", [0.9999999999999999, 1.0, 0.0, -0.5, float("nan"), True])
def test_confidence_levels_that_give_infinite_or_invalid_z_are_rejected(engine_and_targets, level):
    """0.9999999999999999 passed `0 < level < 1` but gave infinite bounds."""
    engine, illiquid = engine_and_targets
    with pytest.raises(ValueError):
        IlliquidValuationEngine(confidence_level=level)
    with pytest.raises(ValueError):
        engine.predict(illiquid, confidence_level=level)


def test_extreme_but_valid_confidence_gives_finite_ordered_intervals(engine_and_targets):
    engine, illiquid = engine_and_targets
    for level in (1e-6, 0.999999):
        for r in engine.predict(illiquid, confidence_level=level):
            assert np.isfinite([r.ci_low_bps, r.ci_high_bps]).all()
            assert r.ci_low_bps <= r.point_estimate_spread_bps <= r.ci_high_bps


@pytest.mark.parametrize("value", [1.5, -1, "3", True])
def test_restart_count_must_be_non_negative_integer(value):
    with pytest.raises(ValueError):
        IlliquidValuationEngine(n_restarts_optimizer=value)


def test_spread_to_price_rejects_impossible_yields(engine_and_targets):
    engine, _ = engine_and_targets
    with pytest.raises(ValueError):
        engine.spread_to_price(-25_000, 0.04, 5)
    with pytest.raises(ValueError):
        engine.spread_to_price(100, 0.04, -1)


def test_prediction_independent_of_batching_and_row_order(engine_and_targets):
    engine, illiquid = engine_and_targets
    batch = engine.predict(illiquid)
    single = [engine.predict(illiquid.iloc[[i]])[0] for i in range(len(illiquid))]
    shuffled = engine.predict(illiquid.iloc[::-1])[::-1]
    for a, b, c in zip(batch, single, shuffled):
        assert a.point_estimate_spread_bps == pytest.approx(b.point_estimate_spread_bps, abs=1e-6)
        assert a.std_bps == pytest.approx(c.std_bps, abs=1e-6)


def test_on_columns_kernel_equality_respects_columns():
    a, b = OnColumns(RBF(), (0,)), OnColumns(RBF(), (1,))
    assert a != b
    assert a == OnColumns(RBF(), (0,))
    assert clone(a) == a


def test_on_columns_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 4))
    k = OnColumns(RBF(length_scale=[0.7, 1.3]), (1, 3))
    _, grad = k(X, eval_gradient=True)
    eps = 1e-6
    for j in range(len(k.theta)):
        theta = k.theta.copy(); theta[j] += eps
        up = k.clone_with_theta(theta)(X)
        theta[j] -= 2 * eps
        down = k.clone_with_theta(theta)(X)
        assert np.allclose((up - down) / (2 * eps), grad[:, :, j], atol=1e-6)


# ----------------------------------------------------------------------
# API: types that used to cause 500s
# ----------------------------------------------------------------------
HUGE = 10 ** 400  # a valid JSON integer, too large for a float


@pytest.mark.parametrize("route, params", [
    ("cashflows", {"issue_date": "2025-01-01", "maturity_date": "2030-01-01",
                   "settlement_date": "2025-03-01", "coupons_per_year": 2.0}),
    ("cashflows", {"issue_date": "2025-01-01", "maturity_date": "2030-01-01",
                   "settlement_date": "2025-03-01", "coupons_per_year": True}),
    ("market", {"confidence": HUGE}),
    ("market", {"seed": HUGE}),
    ("price", {"bonds": [{"duration": HUGE, "rating_score": 3, "sector_idx": 1, "liquidity_score": .2}]}),
    ("price", {"bonds": [{"duration": 5, "rating": HUGE, "sector_idx": 1, "liquidity_score": .2}]}),
    ("price", {"bonds": [{"duration": 5, "rating_score": 3, "sector_idx": 2 ** 70, "liquidity_score": .2}]}),
    ("daycount", {"start": "2025-W01-1", "end": "2025-03-01"}),
    ("daycount", {"start": "20250105", "end": "2025-03-01"}),
    ("market", {"confidence": 0.9999999999999999}),
], ids=lambda v: v if isinstance(v, str) else None)
def test_api_rejects_with_client_error(route, params):
    with pytest.raises(api.ApiError):
        api.ROUTES[route](params)


def test_cache_key_ignores_target_count():
    api.CACHE.clear()
    misses = api.CACHE.misses
    for n in (5, 10, 20):
        api.run_market({"seed": 9, "comparables": 100, "targets": n})
    assert api.CACHE.misses - misses == 1


def test_cached_requests_are_not_blocked_by_a_slow_fit(monkeypatch):
    """A 25 s fit used to make a cached /api/price wait 22.7 s."""
    cache = api.EngineCache()
    cache.get(1, 100, 5)  # warm one market
    release = threading.Event()
    original_fit = IlliquidValuationEngine.fit

    def slow_fit(self, comparables):
        release.wait(10)
        return original_fit(self, comparables)

    monkeypatch.setattr(IlliquidValuationEngine, "fit", slow_fit)
    t = threading.Thread(target=cache.get, args=(2, 100, 5))
    t.start()
    time.sleep(0.2)  # the slow fit now holds its market's lock
    t0 = time.perf_counter()
    *_, cached = cache.get(1, 100, 5)
    waited = time.perf_counter() - t0
    release.set()
    t.join()
    assert cached and waited < 1.0


# ----------------------------------------------------------------------
# HTTP: malformed transport
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def server():
    srv = make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _raw(server, payload: bytes, timeout: float = 30) -> bytes:
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=timeout) as s:
        s.sendall(payload)
        chunks = []
        while True:
            try:
                c = s.recv(65536)
            except socket.timeout:
                break
            if not c:
                break
            chunks.append(c)
        return b"".join(chunks)


def _post(server, body: bytes, length: int | None = None) -> bytes:
    n = len(body) if length is None else length
    head = (f"POST /api/market HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            f"Content-Length: {n}\r\nConnection: close\r\n\r\n").encode()
    return _raw(server, head + body)


@pytest.mark.parametrize("body", [
    b"[" * 50_000 + b"]" * 50_000,   # used to raise RecursionError: no response at all
    b'{"seed": ' + b"9" * 5000 + b"}",  # used to hit the int digit limit: no response
], ids=["deep-nesting", "5000-digit-int"])
def test_pathological_json_gets_a_400(server, body):
    reply = _post(server, body)
    assert reply.startswith(b"HTTP/1.0 400") or reply.startswith(b"HTTP/1.1 400"), reply[:80]
    assert b"valid JSON" in reply


def test_negative_content_length_is_400(server):
    assert b" 400 " in _post(server, b"{}", length=-1)[:20]


def test_client_that_stalls_mid_body_is_dropped(server, monkeypatch):
    """Content-Length larger than the body used to hold a thread forever."""
    from src.web import server as server_module
    monkeypatch.setattr(server_module.Handler, "timeout", 1)
    t0 = time.perf_counter()
    _post(server, b"{}", length=100)
    assert time.perf_counter() - t0 < 10


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS"])
def test_other_methods_get_json_405(server, method):
    reply = _raw(server, f"{method} /api/market HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())
    assert b" 405 " in reply[:20]
    assert json.loads(reply.split(b"\r\n\r\n", 1)[1])["error"] == "method not allowed"
