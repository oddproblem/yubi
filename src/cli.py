"""
One-command end-to-end entrypoint.

Generates a synthetic comparables market + a held-out illiquid target set,
fits the valuation engine on the comparables only, prices every illiquid
target with point estimate + confidence interval, and writes the results
(plus a calibration summary against the held-out ground truth) to
sample_data/valuations.json.

Usage:
    python -m src.cli
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.data.synthetic_market import generate_market
from src.engine.valuation import IlliquidValuationEngine

OUT_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(exist_ok=True)

    comparables, illiquid = generate_market(n_comparables=400, n_illiquid=60, seed=42)
    comparables.to_csv(OUT_DIR / "comparables.csv", index=False)
    illiquid.drop(columns=["true_spread_bps", "observed_spread_bps"]).to_csv(
        OUT_DIR / "illiquid_bonds.csv", index=False
    )

    engine = IlliquidValuationEngine(confidence_level=0.95, random_state=0)
    engine.fit(comparables)
    results = engine.predict(illiquid)

    # Score against ground truth (available in this synthetic harness only;
    # a live desk would instead track realized trade prices over time).
    truth = illiquid["true_spread_bps"].to_numpy()
    covered = sum(
        1 for r, t in zip(results, truth) if r.ci_low_bps <= t <= r.ci_high_bps
    )
    coverage = covered / len(results)
    abs_errors = [abs(r.point_estimate_spread_bps - t) for r, t in zip(results, truth)]

    output = {
        "n_comparables": len(comparables),
        "n_illiquid_targets": len(illiquid),
        "nominal_confidence_level": 0.95,
        "empirical_coverage": coverage,
        "mean_absolute_error_bps": float(np.mean(abs_errors)),
        "median_absolute_error_bps": float(np.median(abs_errors)),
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

    with open(OUT_DIR / "valuations.json", "w") as f:
        json.dump(output, f, indent=2)

    elapsed = time.time() - t0
    print(f"Fit {len(comparables)} comparables, priced {len(illiquid)} illiquid bonds "
          f"in {elapsed:.2f}s")
    print(f"Empirical 95% CI coverage: {coverage:.1%}  "
          f"(target: 95%, i.e. ~{int(0.95 * len(results))}/{len(results)} bonds)")
    print(f"Mean absolute spread error: {np.mean(abs_errors):.2f} bps")
    print(f"Full results written to {OUT_DIR / 'valuations.json'}")


if __name__ == "__main__":
    main()
