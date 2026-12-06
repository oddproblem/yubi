"""
Reproducible performance and accuracy benchmark.

    python -m src.bench            # full run (a few minutes)
    python -m src.bench --quick    # smaller run (about a minute)

Measures, and writes to sample_data/benchmark.json:

  1. Fit latency against comparable-set size (repeated, with p50/p95) and
     the empirical scaling exponent from a log-log fit.
  2. Pricing latency and throughput against batch size.
  3. Accuracy and calibration over many independent, unseen markets, with
     99% confidence intervals computed ACROSS markets (errors within one
     market are correlated, so per-bond binomial intervals would be
     falsely tight).
  4. The same accuracy/calibration/latency for the original engine design
     (single RBF over raw features, sector as an integer, 3 optimizer
     restarts, interval including quote noise), so every improvement
     claimed in the README is measured here, not asserted.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import norm, t as student_t
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

from src.data.synthetic_market import generate_market
from src.engine.valuation import IlliquidValuationEngine

OUT = Path(__file__).resolve().parent.parent / "sample_data" / "benchmark.json"
LEVELS = [0.5, 0.8, 0.9, 0.95, 0.99]


class LegacyEngine:
    """The engine as originally submitted, kept only as a benchmark baseline."""

    FEATURES = ["duration", "rating_score", "sector_idx", "liquidity_score"]

    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level
        self._scaler = StandardScaler()
        kernel = (ConstantKernel(1.0, (1e-2, 1e3))
                  * RBF(np.ones(4), (1e-2, 1e3))
                  + WhiteKernel(1.0, (1e-3, 1e3)))
        self._gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                            n_restarts_optimizer=3, random_state=0)

    def fit(self, comparables: pd.DataFrame) -> "LegacyEngine":
        X = self._scaler.fit_transform(comparables[self.FEATURES].to_numpy(float))
        self._gp.fit(X, comparables["observed_spread_bps"].to_numpy(float))
        return self

    def predict_arrays(self, targets: pd.DataFrame, level: float):
        X = self._scaler.transform(targets[self.FEATURES].to_numpy(float))
        mean, std = self._gp.predict(X, return_std=True)
        z = norm.ppf(0.5 + level / 2)
        return mean, std, mean - z * std, mean + z * std


def _arrays(engine, targets: pd.DataFrame, level: float):
    if isinstance(engine, LegacyEngine):
        return engine.predict_arrays(targets, level)
    r = engine.predict(targets, confidence_level=level)
    return (np.array([x.point_estimate_spread_bps for x in r]), np.array([x.std_bps for x in r]),
            np.array([x.ci_low_bps for x in r]), np.array([x.ci_high_bps for x in r]))


def _mean_ci(values, conf: float = 0.99, bounds: tuple[float, float] = (-math.inf, math.inf)) -> dict:
    """Mean with a Student-t interval across independent markets, clipped
    to `bounds` (coverage cannot leave [0, 1])."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    half = student_t.ppf(0.5 + conf / 2, n - 1) * v.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    lo, hi = bounds
    return {"mean": float(v.mean()), "ci99_low": float(max(lo, v.mean() - half)),
            "ci99_high": float(min(hi, v.mean() + half)),
            "min": float(v.min()), "max": float(v.max()), "n": n}


def _latency(samples_s) -> dict:
    ms = np.asarray(samples_s) * 1000
    return {"mean_ms": float(ms.mean()), "p50_ms": float(np.percentile(ms, 50)),
            "p95_ms": float(np.percentile(ms, 95)), "std_ms": float(ms.std(ddof=1)) if len(ms) > 1 else 0.0,
            "n": len(ms)}


def bench_fit_scaling(sizes, repeats) -> dict:
    rows = []
    for n in sizes:
        times = []
        for rep in range(repeats):
            comparables, _ = generate_market(n, 5, seed=10_000 + rep)
            t0 = time.perf_counter()
            IlliquidValuationEngine().fit(comparables)
            times.append(time.perf_counter() - t0)
        rows.append({"comparables": n, **_latency(times)})
        print(f"  fit n={n:5d}: p50 {rows[-1]['p50_ms']:8.1f} ms   p95 {rows[-1]['p95_ms']:8.1f} ms")
    x = np.log([r["comparables"] for r in rows])
    y = np.log([r["p50_ms"] for r in rows])
    slope = float(np.polyfit(x, y, 1)[0])
    print(f"  empirical scaling exponent (log-log slope of p50): {slope:.2f}")
    return {"by_size": rows, "scaling_exponent": slope}


def bench_predict(batch_sizes, repeats) -> dict:
    comparables, _ = generate_market(400, 5, seed=1)
    engine = IlliquidValuationEngine().fit(comparables)
    rows = []
    for b in batch_sizes:
        _, targets = generate_market(5, b, seed=2)
        engine.predict(targets)  # warm-up
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            engine.predict(targets)
            times.append(time.perf_counter() - t0)
        lat = _latency(times)
        rows.append({"batch": b, **lat, "bonds_per_second": b / (lat["p50_ms"] / 1000)})
        print(f"  predict batch={b:5d}: p50 {lat['p50_ms']:7.2f} ms   {rows[-1]['bonds_per_second']:10.0f} bonds/s")
    return {"by_batch": rows}


def bench_calibration_by_size(sizes, seeds) -> dict:
    """Coverage and error as the comparable set shrinks or grows. This is
    what justifies MIN_COMPARABLES: below ~100 comparables the kernel
    hyperparameters are poorly identified and intervals under-cover."""
    rows = []
    for n in sizes:
        cov95, cov80, mae = [], [], []
        for seed in seeds:
            comparables, illiquid = generate_market(n, 100, seed)
            engine = IlliquidValuationEngine().fit(comparables)
            truth = illiquid["true_spread_bps"].to_numpy()
            for lv, bucket in ((0.95, cov95), (0.8, cov80)):
                mean, _, lo, hi = _arrays(engine, illiquid, lv)
                bucket.append(float(np.mean((lo <= truth) & (truth <= hi))))
            mae.append(float(np.mean(np.abs(mean - truth))))
        row = {"comparables": n, "coverage_95": _mean_ci(cov95, bounds=(0.0, 1.0)),
               "coverage_80": _mean_ci(cov80, bounds=(0.0, 1.0)), "mae_bps": _mean_ci(mae)}
        rows.append(row)
        c = row["coverage_95"]
        print(f"  n={n:4d}: 95% coverage {c['mean']:6.1%} [{c['ci99_low']:6.1%}, {c['ci99_high']:6.1%}]  "
              f"80% coverage {row['coverage_80']['mean']:6.1%}  MAE {row['mae_bps']['mean']:.2f} bps")
    return {"markets_per_size": len(seeds), "targets_per_market": 100, "by_size": rows}


def bench_quality(make_engine, seeds, label) -> dict:
    mae, fit_s, z_all = [], [], []
    coverage = {lv: [] for lv in LEVELS}
    width95 = []
    for seed in seeds:
        comparables, illiquid = generate_market(400, 150, seed)
        t0 = time.perf_counter()
        engine = make_engine().fit(comparables)
        fit_s.append(time.perf_counter() - t0)
        truth = illiquid["true_spread_bps"].to_numpy()
        for lv in LEVELS:
            mean, std, lo, hi = _arrays(engine, illiquid, lv)
            coverage[lv].append(float(np.mean((lo <= truth) & (truth <= hi))))
            if lv == 0.95:
                mae.append(float(np.mean(np.abs(mean - truth))))
                width95.append(float(np.mean(hi - lo)))
                z_all.append((mean - truth) / std)
    z = np.concatenate(z_all)
    rng = np.random.default_rng(0)
    boot = [np.std(rng.choice(z, len(z))) for _ in range(1000)]
    out = {
        "markets": len(seeds), "targets_per_market": 150,
        "mae_bps": _mean_ci(mae),
        "interval_width_95_bps": _mean_ci(width95),
        "coverage_of_true_spread": {str(lv): _mean_ci(coverage[lv], bounds=(0.0, 1.0)) for lv in LEVELS},
        "standardized_error": {"mean": float(z.mean()), "std": float(z.std()),
                               "std_ci99": [float(np.percentile(boot, 0.5)), float(np.percentile(boot, 99.5))]},
        "fit": _latency(fit_s),
    }
    print(f"  [{label}] MAE {out['mae_bps']['mean']:.2f} bps  fit p50 {out['fit']['p50_ms']:.0f} ms  "
          f"z-std {out['standardized_error']['std']:.2f}")
    for lv in LEVELS:
        c = out["coverage_of_true_spread"][str(lv)]
        print(f"     nominal {lv:4.0%}: coverage {c['mean']:6.1%}  99% CI [{c['ci99_low']:6.1%}, {c['ci99_high']:6.1%}]"
              f"  range {c['min']:.0%}-{c['max']:.0%}")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m src.bench", description=__doc__.split("\n\n")[0])
    p.add_argument("--quick", action="store_true", help="smaller run, about a minute")
    p.add_argument("--no-legacy", action="store_true", help="skip the original-engine comparison")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    sizes = [100, 200, 400, 800] if not args.quick else [100, 200, 400]
    markets = list(range(2001, 2031)) if not args.quick else list(range(2001, 2011))
    legacy_markets = markets[:10] if not args.quick else markets[:4]

    t0 = time.time()
    print("Fit latency vs comparable count")
    fit = bench_fit_scaling(sizes, repeats=5 if not args.quick else 3)
    print("Pricing latency vs batch size")
    pred = bench_predict([1, 10, 100, 1000], repeats=30)
    print(f"Accuracy and calibration over {len(markets)} unseen markets")
    current = bench_quality(lambda: IlliquidValuationEngine(), markets, "current")
    print("Calibration by comparable count (justifies the 100-comparable minimum)")
    by_size = bench_calibration_by_size([100, 200, 400, 800] if not args.quick else [100, 400],
                                        list(range(3001, 3016)) if not args.quick else list(range(3001, 3006)))
    legacy = None
    if not args.no_legacy:
        print(f"Original engine on the first {len(legacy_markets)} of those markets")
        legacy = bench_quality(lambda: LegacyEngine(), legacy_markets, "original")
        current_same = bench_quality(lambda: IlliquidValuationEngine(), legacy_markets, "current, same markets")

    result = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "fit_scaling": fit, "predict": pred, "quality": current, "calibration_by_size": by_size,
        "comparison": None if legacy is None else {"original": legacy, "current": current_same},
        "wall_time_s": time.time() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"Done in {result['wall_time_s']:.0f}s. Results written to {args.out}")


if __name__ == "__main__":
    main()
