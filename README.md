# Illiquid Asset Valuation Engine

Prices fixed-income instruments that do not trade actively. For each illiquid
bond it returns a fair-value credit spread, a confidence interval taken from a
Gaussian Process posterior, and a flag when the bond is unlike anything in the
market data the model learned from. A browser UI exposes every capability, and
a reproducible benchmark measures every quantitative claim below.

![Web UI: market run](docs/images/ui-market.png)

**Headline results.** Measured on synthetic markets never used during design,
150 illiquid bonds each. Reproduce with `python -m src.bench`.

| Metric | Original design | Current engine |
| --- | --- | --- |
| Mean absolute spread error (same 10 markets) | 3.25 bps, worst market 16.0 | **1.23 bps**, worst market 1.7 |
| Coverage of the true spread at nominal 50% / 80% / 95% | 94% / 98% / 100% | **51.5% / 80.4% / 94.7%** (30 markets) |
| Standardized error std (1.00 = perfectly calibrated) | 0.41 | **0.99** (99% CI 0.97 to 1.02) |
| Mean width of the 95% interval | 37.7 bps | **6.6 bps** |
| Fit time with 400 comparables, p50 (same 10 markets) | 5,968 ms | **764 ms** |
| Automated tests | 25 tests, 85 s | **163 tests, 22 s** |

---

## Contents

- [Quick start](#quick-start)
- [Web UI](#web-ui)
- [Command-line pipeline](#command-line-pipeline)
- [Architecture](#architecture)
- [How the model works](#how-the-model-works)
- [Benchmarks](#benchmarks)
- [Python API](#python-api)
- [HTTP API](#http-api)
- [Day-count and cash-flow module](#day-count-and-cash-flow-module)
- [Correctness: invariants, boundaries and tests](#correctness-invariants-boundaries-and-tests)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Changing the constraints](#changing-the-constraints)
- [Known limitations](#known-limitations)
- [Repository layout](#repository-layout)

---

## Quick start

| Goal | Command | Time |
| --- | --- | --- |
| Tests and pipeline in Docker (one command) | `make run` | about 30 s after the image build |
| Install dependencies locally | `pip install -r requirements.txt` | under 1 min |
| Open the web UI | `python -m src.web`, then visit http://127.0.0.1:8000 | ready in about 1 s |
| Run the test suite | `python -m pytest tests/` | about 22 s |
| Run the valuation pipeline | `python -m src.cli` | under 1 s |
| Pipeline with your own settings | `python -m src.cli --seed 7 --targets 150 --confidence 0.9` | |
| Reproduce every benchmark number | `python -m src.bench` (or `--quick`) | about 3 min (quick: about 1 min) |

### Local Python

Requires Python 3.13 or newer. Verified on 3.14.2. No system packages needed.

macOS / Linux:

```bash
git clone https://github.com/oddproblem/yubi.git && cd yubi
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests/
python -m src.web            # UI on http://127.0.0.1:8000
```

Windows (PowerShell):

```powershell
git clone https://github.com/oddproblem/yubi.git; cd yubi
py -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests/
python -m src.web
```

### Docker

```bash
make run            # build, run all tests, run the pipeline
make docker-serve   # build, then serve the UI on http://127.0.0.1:8000
```

The image uses `python:3.13.18-slim` with pinned dependency versions and runs
as an unprivileged user.

| Make target | Does |
| --- | --- |
| `run` | Build the image, run the test suite, then the pipeline |
| `build` | Build the image only |
| `test` | Run the test suite locally |
| `valuate` | Run the pipeline locally |
| `serve` | Serve the UI locally (`PORT=8000` by default) |
| `docker-serve` | Serve the UI from the container |
| `bench`, `bench-quick` | Run the benchmark locally |

Targets call `python3`. Where only `python` exists, use `make test PYTHON=python`.

---

## Web UI

`python -m src.web` starts a local server. It uses only the standard library,
loads nothing from the internet, and fits the default market at startup so the
first page load is instant. Every tab prices against the market chosen in the
shared **Market** panel. Fitted engines are cached, so switching tabs or
re-running takes milliseconds.

| Tab | What it lets you check |
| --- | --- |
| Market run | Fit on a synthetic market (seed, size, confidence, interval type), price every illiquid bond, and compare with the hidden truth. Stat tiles, a chart with hover detail, a sortable table, filters for flagged bonds and misses, and the fitted kernel. |
| Price a bond | Price any bonds you enter, with rating by name or score and any sector, including an unseen one. Returns both interval types and a price range. "Add edge cases" inserts a 45-year bond and a new-sector bond. |
| Sensitivity | Sweep duration, rating or liquidity for a fixed bond. Shows the estimate, both interval bands, the comparables' observed range, and where the extrapolation flag switches on. |
| Calibration | Nominal against empirical coverage for the current market, for both interval types. |
| Day count and cash flows | Year fractions under all four conventions. Full coupon schedule with dirty price, accrued interest and clean price. |
| Invariant checks | Runs eight core guarantees live against the current market and reports pass or fail with the measured values. |

| Price a bond | Sensitivity |
| --- | --- |
| ![Price a bond](docs/images/ui-price.png) | ![Sensitivity sweep](docs/images/ui-sensitivity.png) |
| **Day count and cash flows** | **Invariant checks** |
| ![Day count and cash flows](docs/images/ui-cashflows.png) | ![Invariant checks](docs/images/ui-checks.png) |

Server options: `--host` (use `0.0.0.0` inside Docker), `--port` and
`--no-warmup`. The server binds to `127.0.0.1` by default.

---

## Command-line pipeline

![CLI output](docs/images/cli-run.png)

| Option | Default | Meaning |
| --- | --- | --- |
| `--seed` | 42 | Seed for the synthetic market, 0 to 2^32 - 1 |
| `--comparables` | 400 | Liquid comparables to fit on, at least 100 |
| `--targets` | 60 | Illiquid bonds to price |
| `--confidence` | 0.95 | Confidence level, 0.01 to 0.999 |
| `--interval` | `fair_value` | `fair_value` or `observed_quote` (see [Two kinds of interval](#two-kinds-of-interval)) |
| `--out` | `sample_data/` | Output directory, created if missing |
| `--quiet-warnings` | off | Hide scikit-learn optimizer warnings |

The pipeline writes `comparables.csv`, `illiquid_bonds.csv` (features only, no
spreads) and `valuations.json`:

```json
{
  "seed": 42,
  "n_comparables": 400,
  "n_illiquid_targets": 60,
  "interval": "fair_value",
  "nominal_confidence_level": 0.95,
  "empirical_coverage": 0.9666666666666667,
  "mean_absolute_error_bps": 1.2922005594370423,
  "median_absolute_error_bps": 1.1662276215037366,
  "fitted_quote_noise_std_bps": 8.049076489217367,
  "n_extrapolation_flags": 8,
  "valuations": [
    {
      "bond_id": "BND00000",
      "point_estimate_spread_bps": 614.331,
      "std_bps": 2.219,
      "ci_low_bps": 609.981,
      "ci_high_bps": 618.681,
      "confidence_level": 0.95,
      "is_extrapolation": false
    }
  ]
}
```

---

## Architecture

### Components

```mermaid
flowchart LR
    subgraph entry["Entry points"]
        CLI["src/cli.py<br/>batch pipeline"]
        WEB["src/web/server.py<br/>stdlib HTTP server"]
        BENCH["src/bench.py<br/>benchmark"]
    end

    subgraph web["src/web"]
        API["api.py<br/>validation, limits,<br/>engine cache, handlers"]
        UI["static/index.html<br/>single-page UI"]
    end

    subgraph engine["src/engine"]
        VAL["valuation.py<br/>IlliquidValuationEngine"]
        KER["kernels.py<br/>OnColumns"]
        DC["daycount.py<br/>conventions, schedules,<br/>accrual, discounting"]
    end

    GEN["src/data/synthetic_market.py<br/>generate_market()"]
    OUT[("sample_data/<br/>csv, valuations.json,<br/>benchmark.json")]

    WEB --> UI
    WEB --> API
    API --> VAL
    API --> DC
    API --> GEN
    CLI --> GEN
    CLI --> VAL
    CLI --> OUT
    BENCH --> GEN
    BENCH --> VAL
    BENCH --> OUT
    VAL --> KER
```

The engine knows nothing about HTTP or files. `api.py` doesn't know about HTTP
either: every handler is a plain function from a dict to a dict. All
validation is therefore unit-tested without a server, and `server.py` only
routes, decodes and encodes.

### Request flow in the UI

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant S as server.py
    participant A as api.py
    participant C as EngineCache
    participant E as Engine

    B->>S: POST /api/market {seed, comparables, ...}
    S->>S: size check (256 KB), 15 s socket timeout, JSON decode
    S->>A: run_market(params)
    A->>A: type and range validation (LIMITS)
    A->>C: get(seed, comparables, targets)
    alt market already fitted
        C-->>A: engine (never waits on other fits)
    else not fitted yet
        C->>C: per-market lock, at most 2 fits at once
        C->>E: fit(comparables)
        E-->>C: engine stored (LRU, 8 markets)
    end
    A->>E: predict(targets, level, interval)
    E-->>A: estimates, intervals, flags
    A-->>S: dict
    S-->>B: 200 JSON
    Note over S,B: bad input: 400 with a message. Unknown route: 404.<br/>Other methods: 405. Oversized body: 413.<br/>Unexpected error: 500 "internal error", details only in the server log
```

### Batch pipeline

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant C as cli.main()
    participant G as generate_market()
    participant E as IlliquidValuationEngine
    participant F as sample_data/

    U->>C: python -m src.cli [options]
    C->>G: n_comparables, n_illiquid, seed
    G-->>C: comparables (noisy quotes), targets (hidden truth)
    C->>F: comparables.csv, illiquid_bonds.csv
    C->>E: fit(comparables)
    C->>E: predict(targets)
    E-->>C: estimate, interval, flag per bond
    C->>C: score against the hidden truth
    C->>F: valuations.json
    C-->>U: coverage, MAE, quote noise, flags, timing
```

### Docker execution path

```mermaid
flowchart TD
    A["make run"] --> B["docker build<br/>python:3.13.18-slim, pinned deps,<br/>non-root user"]
    B --> C["docker run"]
    C --> D["pytest: 163 tests"]
    D -->|pass| E["python -m src.cli"]
    D -->|fail| X["stop, non-zero exit"]
    E --> F["sample_data/valuations.json"]
    A2["make docker-serve"] --> B
    B --> W["python -m src.web --host 0.0.0.0<br/>port 8000"]
```

---

## How the model works

### Problem

An illiquid bond has no usable market price, but its spread depends on
characteristics it shares with bonds that do trade. The engine models

```
quote(x) = f(x) + noise,            noise ~ N(0, sigma^2)
f        ~ GP(0, k)
k(x, x') = s1 * RBF_ARD(duration, rating, liquidity)
         + s2 * [sector(x) == sector(x')]
```

`f(x)` is the fair spread. Quotes on liquid comparables are noisy readings of it.

### Pipeline

```mermaid
flowchart LR
    N["duration, rating_score,<br/>liquidity_score"] --> S["StandardScaler"]
    SEC["sector_idx"] --> OH["one-hot<br/>(sectors seen in fit)"]
    S --> K1["s1 x RBF with one<br/>length scale per feature"]
    OH --> K2["s2 x DotProduct<br/>= per-sector random offset"]
    K1 --> K["k = K1 + K2 + WhiteKernel(sigma^2)"]
    K2 --> K
    K --> H["Hyperparameters by<br/>max marginal likelihood"]
    H --> P["Posterior mean, variance"]
    P --> PE["Point estimate = mean"]
    P --> FV["fair_value std<br/>= sqrt(var - sigma^2)"]
    P --> OQ["observed_quote std<br/>= sqrt(var)"]
    FV --> CI["Interval = mean -/+ z * std"]
    OQ --> CI
    S --> X["Extrapolation checks"]
    OH --> X
    X --> FL["is_extrapolation"]
```

Each kernel term sees only its own columns, through `OnColumns`
([src/engine/kernels.py](src/engine/kernels.py)). This small wrapper gives
scikit-learn the "active dimensions" feature it lacks. It reuses
scikit-learn's hyperparameter plumbing, so cloning and bounds work unchanged,
and a test checks its analytic gradient against finite differences.

### Two kinds of interval

| `interval` | Answers | Standard deviation | Scored against |
| --- | --- | --- | --- |
| `fair_value` (default) | Where is the true spread? | Posterior std of `f(x)`, quote noise removed | True spread |
| `observed_quote` | Where will the next quote print? | Posterior std of `f(x)` plus quote noise | A noisy quote |

Both share the same point estimate. On the default market the fitted quote
noise is about 8 bps and the `fair_value` std is about 2 bps, so the
`observed_quote` interval is roughly four times wider. Mixing these up was the
original design's main flaw. It scored a quote-noise interval against the
noise-free truth, so a nominal 50% interval covered 94% of bonds.

### Extrapolation flag

| Check | Catches |
| --- | --- |
| A numeric feature outside the comparables' min/max | Durations, ratings or liquidity beyond anything observed |
| `sector_idx` never seen among the comparables | A sector the model has no data for |
| Distance to the nearest same-sector comparable over 5x the typical gap between comparables | A bond inside every individual range but in an empty corner, such as a short-dated CCC bond when every short-dated comparable is investment grade |

Distances use the fitted RBF length scales, so features the model finds
unimportant count for less. On the benchmark markets no comparable is more
than about 3.7x the typical gap from its neighbour, so the 5x threshold fires
only in genuinely empty regions. Flagged bonds also get wider intervals
automatically, because GP variance grows away from data.

### Synthetic market

`generate_market()` draws bonds from a hidden nonlinear function of duration,
rating, sector and liquidity, plus 8 bps of Gaussian quote noise. Comparables
have liquidity scores drawn from Beta(2, 2). Illiquid targets come from the
same function, with liquidity in [0, 0.25]. The engine sees only the
comparables' noisy quotes.

| Rating | AAA | AA | A | BBB | BB | B | CCC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rating_score` | 0 | 1 | 2 | 3 | 4 | 5 | 6 |

| `sector_idx` | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Sector | Financials | Industrials | Energy | Technology | Utilities | Consumer |

---

## Benchmarks

All figures come from `python -m src.bench`, which writes the raw data to
`sample_data/benchmark.json`. Measured on Windows 11 with an Intel Core
(Raptor Lake) laptop, Python 3.14.2, NumPy 2.5.3 and scikit-learn 1.9.1, in a
single process.

### Calibration

![Calibration on unseen markets](docs/images/calibration.png)

| Nominal | Mean coverage, 30 markets | 99% CI of the mean | Range across markets |
| --- | --- | --- | --- |
| 50% | 51.5% | 45.5% to 57.4% | 34% to 83% |
| 80% | 80.4% | 74.8% to 86.1% | 59% to 99% |
| 90% | 89.6% | 85.4% to 93.8% | 62% to 100% |
| 95% | 94.7% | 91.6% to 97.8% | 71% to 100% |
| 99% | 99.0% | 98.0% to 100% | 92% to 100% |

Every nominal level sits inside the 99% interval of its measured coverage.
Pooled standardized errors `(estimate - truth) / std` over 4,500 bonds have
mean -0.05 and std 0.99 (bootstrap 99% CI 0.97 to 1.02). An independent
reviewer re-ran this on 40 further markets and got 94.7% (92.8% to 96.6%) at
the 95% level, with a std of 0.996.

The confidence intervals are computed **across markets** with a Student t
interval, not with a binomial interval over bonds. Within one market the
errors share one fitted surface and are correlated, so treating 150 bonds as
independent would give falsely tight bounds. The same correlation explains the
wide range across markets: any single market is one draw.

### Calibration by market size

15 markets per size, 100 illiquid bonds each:

| Comparables | 95% coverage (99% CI) | 80% coverage (99% CI) | Mean abs. error |
| --- | --- | --- | --- |
| 100 | 91.8% (86.7% to 96.9%) | 74.3% (64.8% to 83.9%) | 3.05 bps |
| 200 | 92.2% (84.3% to 100%) | 76.3% (66.0% to 86.6%) | 2.00 bps |
| 400 | 93.9% (87.4% to 100%) | 75.9% (65.1% to 86.8%) | 1.51 bps |
| 800 | 97.0% (93.6% to 100%) | 82.9% (75.0% to 90.9%) | 0.88 bps |

The nominal level lies inside the interval at every size. Point coverage runs
a little under nominal at smaller sizes. Below 100 comparables the reviewer
measured 84.6% at the 95% level with 20 comparables, so the engine refuses to
fit on fewer than 100 (`MIN_COMPARABLES`).

### Latency and throughput

![Fit latency by comparable count](docs/images/fit-scaling.png)

| Comparables | Fit p50 | Fit p95 |
| --- | --- | --- |
| 100 | 34 ms | 39 ms |
| 200 | 118 ms | 128 ms |
| 400 | 740 ms | 799 ms |
| 800 | 3,007 ms | 3,242 ms |

The measured scaling exponent is **2.20** (log-log slope of p50). Exact GP
inference is O(n^3) in the Cholesky factorization. At these sizes the
optimizer's per-iteration overhead still dominates, so the cubic term has not
fully taken over yet.

| Batch size | Pricing p50 | p95 | Throughput |
| --- | --- | --- | --- |
| 1 | 2.2 ms | 2.6 ms | 446 bonds/s |
| 10 | 2.8 ms | 3.2 ms | 3,584 bonds/s |
| 100 | 4.5 ms | 5.4 ms | 22,028 bonds/s |
| 1,000 | 30.0 ms | 32.0 ms | 33,324 bonds/s |

Once fitted, pricing costs O(n) per bond. The expensive step, fitting, happens
once per market and the web server caches it.

### Where the speed-up came from

| Change | Effect, 400 comparables |
| --- | --- |
| Additive kernel with 3 RBF length scales instead of 4 (or 9 with one-hot) | Fewer hyperparameters, and no optimizer stalls at the bounds |
| Optimizer restarts cut from 3 to 0 | Measured on 15 markets: restarts never improved the optimum (maximum gain 0.0 nats) and cost 5x the time |
| Length-scale upper bound widened to 1e5 | Near-linear effects no longer pin against the bound |
| Net | 5,968 ms down to 764 ms (7.8x), with lower error and correct calibration |

---

## Python API

```python
import pandas as pd
from src.data.synthetic_market import generate_market
from src.engine.valuation import IlliquidValuationEngine

comparables, _ = generate_market(n_comparables=400, seed=42)
engine = IlliquidValuationEngine(confidence_level=0.95, random_state=0).fit(comparables)

target = pd.DataFrame([{
    "bond_id": "MY-BOND-1",
    "duration": 6.5,
    "rating_score": 3,      # BBB
    "sector_idx": 2,        # Energy
    "liquidity_score": 0.05,
}])

r = engine.predict(target)[0]
print(r.point_estimate_spread_bps, r.ci_low_bps, r.ci_high_bps, r.is_extrapolation)

# Same fitted engine, different settings, no refit:
quote_view = engine.predict(target, confidence_level=0.9, interval="observed_quote")[0]
price = engine.spread_to_price(r.point_estimate_spread_bps, base_yield=0.04, duration=6.5)
```

| Member | Input | Output | Raises |
| --- | --- | --- | --- |
| `IlliquidValuationEngine(confidence_level=0.95, random_state=0, interval="fair_value", n_restarts_optimizer=0)` | settings | engine | `ValueError` on a bad level (including one so close to 1 that z is infinite), interval or restart count |
| `fit(comparables)` | DataFrame with `duration`, `rating_score`, `sector_idx`, `liquidity_score`, `observed_spread_bps` | `self` | `KeyError` on missing columns. `ValueError` on fewer than 100 rows, empty input, NaN or infinite values, constant spreads or a non-integer sector |
| `predict(targets, confidence_level=None, interval=None)` | The four features, `bond_id` optional, per-call overrides | `list[ValuationResult]` | `RuntimeError` before `fit`, plus the same input checks as `fit` |
| `quote_noise_std_bps` | | Fitted quote noise in bps | `RuntimeError` before `fit` |
| `spread_to_price(spread_bps, base_yield, duration, face_value=100)` | Spread, base yield | Price of a single cash flow at `duration` | `ValueError` if the yield is -100% or below, or the duration is negative |

---

## HTTP API

All `POST` bodies are JSON objects. Every field has a default except where noted.

| Route | Purpose | Main fields |
| --- | --- | --- |
| `GET /api/health` | Liveness | |
| `GET /api/meta` | Ratings, sectors, conventions, limits, cache stats | |
| `POST /api/market` | Fit (or reuse) and price a synthetic market | `seed`, `comparables`, `targets`, `confidence`, `interval` |
| `POST /api/price` | Price user bonds | `bonds` (required list), `base_yield`, market fields |
| `POST /api/sensitivity` | Sweep one feature | `feature`, `base`, `points`, market fields |
| `POST /api/daycount` | Year fractions | `start`, `end` (required, `YYYY-MM-DD`) |
| `POST /api/cashflows` | Schedule and prices | Term sheet, `settlement_date`, `yield_rate`, `day_count` |
| `POST /api/checks` | Live invariant checks | Market fields |

| Limit | Value |
| --- | --- |
| Comparables per market | 100 to 2,000 |
| Illiquid targets per market | 1 to 1,000 |
| Bonds per pricing request | 1 to 200 |
| Confidence level | 0.01 to 0.999 |
| Request body | 256 KB |
| Socket idle timeout | 15 s |
| Cached fitted markets | 8 (LRU) |
| Simultaneous fits | 2 |

```bash
curl -s -X POST http://127.0.0.1:8000/api/price \
  -d '{"bonds":[{"bond_id":"X","duration":7,"rating":"BBB","sector_idx":2,"liquidity_score":0.05}]}'
```

---

## Day-count and cash-flow module

[src/engine/daycount.py](src/engine/daycount.py) contains only pure functions.

```mermaid
flowchart LR
    TS["BondTermSheet"] --> PER["coupon_periods()<br/>dates offset from maturity,<br/>short first stub detected"]
    PER --> SCH["generate_cashflow_schedule()<br/>stub coupon prorated"]
    PER --> AI["accrued_interest()"]
    SCH --> PV["discount_cashflows()<br/>dirty price"]
    PV --> CP["clean_price() = dirty - accrued"]
    AI --> CP
    YF["year_fraction()"] --> PER
    YF --> PV
```

| Convention | Enum | Rule |
| --- | --- | --- |
| `ACT/360` | `DayCount.ACT_360` | Actual days / 360 |
| `ACT/365` | `DayCount.ACT_365` | Actual days / 365 (Fixed) |
| `30/360` | `DayCount.THIRTY_360` | ISDA Bond Basis: day 31 becomes 30; end day 31 becomes 30 only if the start day is 30 or 31 |
| `30/360 US` | `DayCount.THIRTY_360_US` | As above, plus the SIA rule: the last day of February counts as day 30 |

28 Feb 2026 to 31 Mar 2026 is 33 days under `30/360` and 30 under `30/360 US`.

| Function | Behaviour |
| --- | --- |
| `coupon_periods` | Dates offset from maturity, so month-end maturities stay on month end (31 Aug, 28/29 Feb, 31 Aug). An off-cycle issue gives a short first stub. Frequency must be an integer dividing 12, and maturity must follow issue. |
| `generate_cashflow_schedule` | Regular periods pay the full coupon. The stub pays the coupon times its share of a regular period. Off-cycle bonds price at par at their coupon yield. |
| `accrued_interest` | Zero on every coupon date, monotone within each period, and equal to the stub coupon at the end of the stub. Settlement must be in [issue, maturity). |
| `discount_cashflows` | Skips flows on or before settlement. A par bond at its coupon yield prices to 100.000000000. |
| `clean_price` | Dirty price minus accrued interest. |

---

## Correctness: invariants, boundaries and tests

There are 163 tests and the suite takes about 22 seconds. Every guarantee
below has at least one test. `tests/test_robustness.py` holds one regression
test per defect found by an independent adversarial review, so none can
silently return.

```mermaid
flowchart TD
    T["tests/ : 163 tests"] --> C["test_calibration.py : 23"]
    T --> D["test_daycount.py : 20"]
    T --> I["test_invariants_and_generalization.py : 16"]
    T --> R["test_robustness.py : 48"]
    T --> W["test_web.py : 52"]
    T --> L["test_cli.py : 4"]

    C --> C1["coverage consistent with nominal<br/>at 50/80/95% on 12 unseen markets"]
    C --> C2["standardized errors unit-scale, unbiased"]
    I --> I1["monotone in rating, deterministic,<br/>extrapolation flags, bad input rejected"]
    D --> D1["4 conventions, month-end schedules,<br/>accrual resets, par bond at par"]
    R --> R1["stub coupons prorated, monotone accrual,<br/>engine boundaries, kernel gradient"]
    R --> R2["huge ints, deep JSON, stalled clients,<br/>cache never blocks on another fit"]
    W --> W1["every bad input gives a 4xx with a message"]
    W --> W2["12 parallel requests fit once,<br/>identical answers"]
```

| Invariant or boundary | How it is enforced | Tests |
| --- | --- | --- |
| Stated confidence equals real coverage | Fair-value variance excludes quote noise; additive kernel | `test_fair_value_coverage_matches_nominal_across_markets`, `test_standardized_errors_are_unit_scale` |
| Intervals are not padded to pass | A 50% interval must stay well below 80% coverage | `test_fair_value_interval_is_not_trivially_wide` |
| Worse credit never lowers the spread | Learned from data, checked across all seven ratings | `test_worse_credit_rating_increases_point_estimate_spread_holding_else_equal`, `test_sensitivity_rating_sweep_is_monotone` |
| Unfamiliar bonds are flagged and less certain | Three-part extrapolation check plus GP variance | `test_extrapolation_*`, `test_unseen_sector_*`, `test_target_inside_every_range_but_far_from_any_comparable_is_flagged` |
| Same input, same output, whatever the batching | Fixed `random_state`, deterministic optimizer | `test_deterministic_given_fixed_random_state`, `test_prediction_independent_of_batching_and_row_order` |
| No overconfident intervals from too little data | Minimum of 100 comparables; constant spreads refused | `test_refuses_to_fit_on_too_few_comparables`, `test_refuses_constant_spreads` |
| Intervals are always finite and ordered | Levels that give an infinite z are rejected | `test_confidence_levels_that_give_infinite_or_invalid_z_are_rejected` |
| Bad input is rejected, never priced | Validation in the engine and again in the API | `test_predict_rejects_malformed_targets`, `test_api_rejects_with_client_error`, `test_*_rejects_*` |
| Client mistakes never cause a 500 or a hang | Overflow-safe parsing, decode errors caught, socket timeout | `test_pathological_json_gets_a_400`, `test_client_that_stalls_mid_body_is_dropped` |
| No unbounded work, no head-of-line blocking | Size limits, body cap, LRU, per-market locks, fit semaphore | `test_cache_is_bounded`, `test_cached_requests_are_not_blocked_by_a_slow_fit`, `test_http_concurrent_requests_fit_once_and_agree` |
| Cash flows are exact | Prorated stubs, month-end schedules, hand-computed references | `tests/test_daycount.py`, `test_off_cycle_bond_prices_at_par_at_its_coupon_yield` |

---

## Design decisions and trade-offs

| Decision | Alternative considered | Why this one |
| --- | --- | --- |
| Gaussian Process | Gradient boosting, linear regression, neural nets | Uncertainty comes out of the same posterior as the estimate and grows away from data on its own. Boosting needs a separate quantile or conformal layer. With hundreds of comparables, O(n^3) is cheap. |
| Additive kernel (RBF plus a sector random effect) | One RBF over all features, with sector as an integer or one-hot | Sector premia are additive offsets. A single RBF cannot express "same sector, add b", so it blended sectors and was confidently wrong on some markets (73% coverage at 95% on one). The additive form fixed calibration, cut error and made fitting 12x faster. |
| Two interval types | One interval | "Where is fair value" and "where will the next quote print" are different questions with different answers (about 2 bps against 8 bps std). Desks need both: the first for marks, the second for validating quotes. |
| Calibration tested across markets | A binomial test over bonds | Bonds in one market share a fitted surface, so their errors are correlated. The market is the honest unit. |
| Under-coverage tested strictly, over-coverage with a margin | A symmetric test | Too-narrow intervals are the dangerous failure for a pricing desk. Too-wide ones are wasteful but safe, and the 100% ceiling pulls the mean up near 95%. |
| A hard minimum of 100 comparables | Fit on anything | Below 100, hyperparameters are poorly identified and coverage drops (85% at a nominal 95% with 20 comparables). Refusing beats returning confident numbers that are wrong. |
| No optimizer restarts by default | 3 restarts | Measured zero gain on 15 markets at 5x the cost. Still configurable. |
| Standard-library web server | Flask or FastAPI | No new dependency, nothing for a reviewer to install, and it works offline and in the existing image. `api.py` doesn't depend on any framework, so moving to FastAPI later only touches `server.py`. |
| Per-market locks in the cache | One global lock | A global lock made a cached request wait 22.7 s behind an unrelated fit. Per-market locks keep cached requests instant and still fit each market exactly once. |
| Validation in the engine and in the API | One layer | The engine guards library users. The API adds limits that matter only for untrusted network input, such as size caps and JSON type checks. |

---

## Changing the constraints

How the design adapts if requirements change:

| If... | Change | Where |
| --- | --- | --- |
| Comparables grow to 10,000+ | A sparse or inducing-point GP (O(n m^2)), or local GPs per sector | `IlliquidValuationEngine._build_kernel` and `fit` |
| A new feature (for example seniority) is added | Add it to `NUMERIC_FEATURES` (it gets its own ARD length scale), or add another additive categorical term | `valuation.py` |
| The desk needs guaranteed coverage in every market | Wrap predictions in split or weighted conformal prediction around the GP mean | A new module; the engine is unchanged |
| Full term sheets are available | Price with `discount_cashflows` at the risk-free curve plus the inferred spread, instead of `spread_to_price` | `daycount.py` is ready; it only needs wiring |
| Real quotes are noisier for worse credits | Replace `WhiteKernel` with a per-point noise vector (`alpha`) or a noise model per rating | `fit` |
| Many concurrent users | Run several server processes behind a load balancer. The cache is per process and fits are deterministic, so replicas agree. | Deployment only |

---

## Known limitations

- **Coverage varies between markets.** Calibration holds on average across
  markets, but a single market can land anywhere from about 71% to 100% at the
  95% level, because its errors are correlated. Guaranteed per-market coverage
  needs a conformal layer on top.
- **Slight under-coverage with smaller markets.** With 100 to 400 comparables,
  point coverage at 80% is 74% to 76%. That is within the statistical interval
  but consistently a little under nominal.
- **Hyperparameter uncertainty is not propagated.** Kernel parameters are point
  estimates (type-II maximum likelihood). A full Bayesian treatment would widen
  intervals slightly in sparse regions.
- **`spread_to_price` approximates the bond as a single cash flow.** It uses
  duration in place of a schedule. The day-count module can price from a full
  term sheet, but it isn't wired into the valuation pipeline.
- **The data is synthetic.** Every accuracy and calibration figure comes from
  the built-in generator, whose true spread function is smooth and whose quote
  noise is Gaussian and constant. Real markets are less regular.
- **The Docker image was not built here.** The Dockerfile and the base image
  tag were checked, and the same commands run locally, but `make run` itself
  was not executed in this environment.

---

## Repository layout

```
yubi/
├── README.md                    this file
├── SUBMISSION.md                technical write-up for the challenge
├── Dockerfile                   pinned python:3.13.18-slim, non-root
├── Makefile                     run, build, test, valuate, serve, docker-serve, bench
├── requirements.txt             numpy, pandas, scikit-learn, scipy, pytest (pinned)
├── docs/images/                 screenshots and figures used here
├── src/
│   ├── cli.py                   batch pipeline
│   ├── bench.py                 benchmark: latency, scaling, calibration, comparison
│   ├── data/
│   │   └── synthetic_market.py  comparable and illiquid market generator
│   ├── engine/
│   │   ├── valuation.py         Gaussian Process valuation engine
│   │   ├── kernels.py           OnColumns kernel wrapper
│   │   └── daycount.py          day counts, coupon periods, accrual, discounting
│   └── web/
│       ├── api.py               validated handlers, limits, engine cache
│       ├── server.py            standard-library HTTP server
│       ├── __main__.py          python -m src.web
│       └── static/index.html    single-page UI
├── sample_data/                 created at run time (gitignored)
└── tests/
    ├── test_calibration.py
    ├── test_cli.py
    ├── test_daycount.py
    ├── test_invariants_and_generalization.py
    ├── test_robustness.py
    └── test_web.py
```

See [SUBMISSION.md](SUBMISSION.md) for the problem statement, the approach and
the AI assistance audit log.
