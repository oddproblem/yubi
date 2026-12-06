"""
One-command end-to-end entrypoint.

Generates a synthetic comparables market + a held-out illiquid target set,
fits the valuation engine on the comparables only, prices every illiquid
target with point estimate + confidence interval, and writes the results
(plus a calibration summary against the held-out ground truth) to
sample_data/valuations.json.

Usage:
    python -m src.cli
    python -m src.cli --seed 7 --targets 150 --confidence 0.9
    python -m src.cli --interval observed_quote --out results/
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from src.data.synthetic_market import generate_market
from src.engine.valuation import INTERVAL_TYPES, MIN_COMPARABLES, IlliquidValuationEngine

DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def _confidence(value: str) -> float:
    level = float(value)
    if not 0.01 <= level <= 0.999:
        raise argparse.ArgumentTypeError("must be between 0.01 and 0.999")
    return level


def _int_at_least(minimum: int):
    def parse(value: str) -> int:
        n = int(value)
        if n < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}")
        return n
    return parse


def _seed(value: str) -> int:
    n = int(value)
    if not 0 <= n < 2**32:
        raise argparse.ArgumentTypeError("must be between 0 and 2**32 - 1")
    return n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Fit the valuation engine on a synthetic comparable market "
                    "and price a held-out set of illiquid bonds.",
    )
    p.add_argument("--seed", type=_seed, default=42, help="market seed (default: 42)")
    p.add_argument("--comparables", type=_int_at_least(MIN_COMPARABLES), default=400,
                   help=f"number of liquid comparables, at least {MIN_COMPARABLES} (default: 400)")
    p.add_argument("--targets", type=_int_at_least(1), default=60,
                   help="number of illiquid targets (default: 60)")
    p.add_argument("--confidence", type=_confidence, default=0.95,
                   help="confidence level, 0.01 to 0.999 (default: 0.95)")
    p.add_argument("--interval", choices=INTERVAL_TYPES, default="fair_value",
                   help="fair_value: interval for the true spread; observed_quote: "
                        "interval for the next noisy quote (default: fair_value)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,
                   help="output directory (default: sample_data/)")
    p.add_argument("--quiet-warnings", action="store_true",
                   help="hide optimizer convergence warnings")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.quiet_warnings:
        warnings.filterwarnings("ignore", category=ConvergenceWarning)

    t0 = time.time()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    comparables, illiquid = generate_market(
        n_comparables=args.comparables, n_illiquid=args.targets, seed=args.seed
    )
    comparables.to_csv(out_dir / "comparables.csv", index=False)
    illiquid.drop(columns=["true_spread_bps", "observed_spread_bps"]).to_csv(
        out_dir / "illiquid_bonds.csv", index=False
    )

    engine = IlliquidValuationEngine(
        confidence_level=args.confidence, random_state=0, interval=args.interval
    )
    engine.fit(comparables)
    results = engine.predict(illiquid)

    # Score against ground truth (available in this synthetic harness only;
    # a live desk would instead track realized trade prices over time).
    # A fair_value interval is scored against the noise-free true spread,
    # an observed_quote interval against a noisy quote of it.
    truth = illiquid["true_spread_bps"].to_numpy()
    scored_against = truth if args.interval == "fair_value" else illiquid["observed_spread_bps"].to_numpy()
    covered = sum(
        1 for r, t in zip(results, scored_against) if r.ci_low_bps <= t <= r.ci_high_bps
    )
    coverage = covered / len(results)
    abs_errors = [abs(r.point_estimate_spread_bps - t) for r, t in zip(results, truth)]
    n_extrap = sum(r.is_extrapolation for r in results)

    output = {
        "seed": args.seed,
        "n_comparables": len(comparables),
        "n_illiquid_targets": len(illiquid),
        "interval": args.interval,
        "nominal_confidence_level": args.confidence,
        "empirical_coverage": coverage,
        "mean_absolute_error_bps": float(np.mean(abs_errors)),
        "median_absolute_error_bps": float(np.median(abs_errors)),
        "fitted_quote_noise_std_bps": engine.quote_noise_std_bps,
        "n_extrapolation_flags": n_extrap,
        "valuations": [
            {
                "bond_id": r.bond_id,
                "point_estimate_spread_bps": round(r.point_estimate_spread_bps, 3),
                "std_bps": round(r.std_bps, 3),
                "ci_low_bps": round(r.ci_low_bps, 3),
                "ci_high_bps": round(r.ci_high_bps, 3),
                "confidence_level": r.confidence_level,
                "is_extrapolation": r.is_extrapolation,
            }
            for r in results
        ],
    }

    with open(out_dir / "valuations.json", "w") as f:
        json.dump(output, f, indent=2)

    elapsed = time.time() - t0
    target = "true spread" if args.interval == "fair_value" else "observed quote"
    print(f"Fit {len(comparables)} comparables, priced {len(illiquid)} illiquid bonds "
          f"in {elapsed:.2f}s")
    print(f"Empirical {args.confidence:.0%} CI coverage of {target}: {coverage:.1%}  "
          f"({covered}/{len(results)}, expected ~{round(args.confidence * len(results))})")
    print(f"Mean absolute spread error: {np.mean(abs_errors):.2f} bps")
    print(f"Fitted quote noise: {engine.quote_noise_std_bps:.2f} bps   "
          f"Extrapolation flags: {n_extrap}/{len(results)}")
    print(f"Full results written to {out_dir / 'valuations.json'}")


if __name__ == "__main__":
    main()
