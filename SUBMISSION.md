Submission Header: Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Argha Saha
Institution & Roll Identifier: Vellore Institute of Technology, AP | 23BCE8806
GitHub Repository Link: https://github.com/oddproblem/yubi
Target Commit Hash: be9c2e0c5af15db1fde3229d5d774af2d825b6b4

## 1. Problem Definition

Illiquid fixed-income instruments have no reliable traded price: quotes are
stale, sparse or absent. A desk still needs a defensible fair value. The
hard part isn't a number — it's an honest, mathematically justified
statement of how much to trust it, derived from the same model that
produced the estimate, not bolted on after.

## 2. Solution Approach with Usecase

A trader holds an illiquid bond; the engine is fit on liquid comparables
(duration, rating, sector, liquidity → observed spread) and returns a point
estimate, a credible interval at any level, and an extrapolation flag for
bonds unlike the comparable set. Two interval types: `fair_value` (where
the true spread is, for marks) and `observed_quote` (where the next quote
prints, to sanity-check dealer quotes).

**Trade-off:** a Gaussian Process beats linear/Bayesian-ridge here — nonlinear
fit *and* uncertainty that widens away from data, which a fixed-variance
model can't do. Cost is O(n³) in comparables, fine at desk scale.

## 3. User Interface Design

Two interfaces over one engine: a batch CLI (`python -m src.cli`) and a
stdlib-only web UI (`python -m src.web`, six tabs: market run, pricing,
sensitivity, calibration, cash-flow calculator, live invariant checks). The
engine's `.fit`/`.predict` API is the real integration point; the web layer
splits into validated handlers (`api.py`) and routing (`server.py`), so
input validation is unit-tested without a server.

## 4. System Architecture & Technical Approach

`quote(x) = f(x) + e`, `e ~ N(0,s²)`, `f ~ GP(0,k)`, additive kernel:

    k = s1·RBF_ARD(duration, rating, liquidity) + s2·[same sector] + noise

The RBF term fits a smooth surface over numeric features; the sector term
is a one-hot dot product — a random effect per sector — via `OnColumns`
(`engine/kernels.py`), restricting any sklearn kernel to a column subset
(gradient tested against finite differences). Posterior mean → point
estimate; `fair_value` strips the fitted noise variance, `observed_quote`
keeps it. Extrapolation = out-of-range OR unseen sector OR
nearest-comparable distance beyond 5× the median within-sector gap.
`engine/daycount.py` covers ACT/360, ACT/365, 30/360, prorated stub
coupons, accrued interest and clean/dirty pricing.

## 5. Invariants, Concurrency & Edge Conditions

163 tests (~13s). **Calibration**: coverage at nominal 50/80/95% is
statistically consistent across 12+ unseen markets; standardized errors
have unit scale. **Monotonicity**: worse rating never lowers spread.
**Extrapolation honesty**: flagged bonds get wider intervals.
**Determinism**: identical inputs → identical outputs, regardless of
batching/order. **Safety**: engine refuses <100 comparables, constant
spreads, NaN/Inf, degenerate confidence levels; API caps body size, enforces
socket timeouts, maps bad input to 4xx, never leaks tracebacks.
**Cash-flow exactness**: hand-computed day-count references, prorated
stubs, zero accrual on coupon dates. **Concurrency**: web server caches
fitted engines in a bounded LRU with per-market locks — one fit per market
under concurrent load, cached requests never block on another's fit (both
load-tested).

## 6. Empirical Benchmarks & Performance Metrics

From `python -m src.bench` (`sample_data/benchmark.json`; Python 3.13,
scikit-learn 1.9.1): coverage 51.5/80.4/89.6/94.7/99.0% at nominal
50/80/90/95/99%, 30 unseen markets × 150 bonds, each within its 99% CI.
MAE 1.33 bps (99% CI 1.18–1.48) vs. ~165 bps naive baseline. Fit latency
p50: 34/118/740/3,007 ms at 100/200/400/800 comparables; pricing ~33,000
bonds/s batched. The additive kernel cut error 3.25→1.23 bps and fit ~8×
faster than a single-RBF baseline.

## 7. Trade-Off Analysis & Scalability Limits

GP uncertainty is a free byproduct of the posterior; boosting/linear models
need a bolted-on quantile/conformal layer. A single RBF over one-hot
sectors blended them and was confidently wrong (73% coverage at 95%) — the
additive form fixed this. Optimizer restarts measured zero likelihood gain
over 15 markets at 5× cost, so default is 0. At 10× scale (>5–10k
comparables): sparse/inducing-point GPs or local GPs per sector.
Hyperparameter uncertainty isn't propagated; `spread_to_price` still uses
duration as a single cash flow rather than a real term sheet.

## 8. AI Assistance Audit Log (Mandatory)

LLM used: Claude (Anthropic), for drafting and iterating on this codebase,
plus a separate review pass that adversarially probed the engine and API.

Caught bug (original draft): `spread_to_price` contained a dead,
self-cancelling term — syntactically valid, numerically inert, left over
from two unreconciled derivation attempts. Fixed to the single closed form
`face_value / (1+total_yield)**duration`, with a regression test added.

Caught during review-pass verification: the interval originally included
quote noise but was scored against the noise-free true spread, so a
nominal 50% interval silently covered ~94% of bonds — fixed by splitting
`fair_value`/`observed_quote` and adding a padding-detection test.
Cash-flow schedules drifted off month-end dates and mis-handled short
first coupons (an off-cycle bond mispriced at 101.66 instead of par) —
fixed with half-open period lookup and prorated stubs. The AI's own first
fix attempt (a linear kernel term) missed the real cause (additive sector
offsets forced through RBF distance), caught by measuring coverage
per-market rather than pooled.
