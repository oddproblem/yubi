# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

An inference engine that prices non-actively-traded fixed-income instruments,
returning a point estimate **and** a mathematically grounded confidence
interval derived from Bayesian posterior inference (Gaussian Process
regression), not an ad-hoc heuristic.

## One-command execution

```bash
make run
```

This builds a pinned Docker image and runs, end-to-end, on sample evaluation
data: the full invariant test suite (`pytest`), then the valuation pipeline
(`src/cli.py`), writing results to `sample_data/valuations.json`. Completes
in well under 3 minutes (test suite ~60s, pipeline ~4s on a single core).

Without Docker:

```bash
pip install -r requirements.txt
python3 -m pytest tests/ -v      # invariant proofs
python3 -m src.cli               # end-to-end valuation run
```

## Architectural execution flow

```
src/data/synthetic_market.py   -> generates a liquid comparables market
                                   + a held-out illiquid target set from a
                                   shared (hidden) generative process
src/engine/valuation.py        -> IlliquidValuationEngine: fits a GP
                                   regressor on comparables, predicts
                                   (mean, std) -> point estimate + CI for
                                   any illiquid target
src/engine/daycount.py         -> day-count conventions (ACT/360, ACT/365,
                                   30/360), cash-flow schedules, accrued
                                   interest, clean/dirty price -- the
                                   cash-flow-exact pricing layer the spread
                                   model composes with when a full term
                                   sheet is available
src/cli.py                     -> orchestrates the above into one run,
                                   including an empirical calibration
                                   check against held-out ground truth
tests/                         -> invariant proofs (see SUBMISSION.md §5)
```

## Repository layout

```
yubi-challenge-2/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── requirements.txt
├── src/
│   ├── cli.py
│   ├── data/synthetic_market.py
│   └── engine/{daycount.py, valuation.py}
├── sample_data/           # generated at runtime (gitignored)
└── tests/
    ├── test_daycount.py
    ├── test_calibration.py
    └── test_invariants_and_generalization.py
```

See `SUBMISSION.md` for the full technical write-up.
