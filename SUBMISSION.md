Submission Header: Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Argha Saha
Institution & Roll Identifier: Vellore Institute of Technology, AP | 23BCE8806
GitHub Repository Link: https://github.com/oddproblem/yubi
Target Commit Hash: 5359333e69fa05a47b48f6836d52d92632e322c9

## 1. Problem Definition

Illiquid fixed-income instruments have no reliable traded price: quotes are
stale, sparse, or absent entirely. A desk still needs a defensible fair
value for risk, collateral and reporting purposes. The core difficulty
isn't computing a number — it's producing a number *and* an honest,
mathematically justified statement of how much to trust it, derived from
the same model that produced the estimate rather than bolted on after.

## 2. Solution Approach with Usecase

- A trader holds an illiquid bond and needs a fair-value spread.
- The engine is fit on the liquid, actively-quoted comparable market
  (duration, credit rating, sector, liquidity score → observed spread).
- For the illiquid bond, the engine returns a point estimate spread, a
  95% credible interval, and an explicit extrapolation flag if the bond's
  characteristics fall outside the comparable set's coverage.
- **Trade-off:** a Gaussian Process (GP) was chosen over a simpler linear/
  Bayesian-ridge model. GPs cost more to fit (cubic in comparable count)
  but give nonlinear fit *and* input-dependent uncertainty for free — the
  interval widens automatically in sparse/out-of-range regions, which a
  fixed-variance linear model cannot do. At desk scale (hundreds, not
  millions, of comparables) the cubic cost is a non-issue.

## 3. User Interface Design

CLI only (`src/cli.py`): intentional, since the deliverable is a pricing
*engine* to be embedded in existing desk tooling, not an end-user app. The
engine's public API (`IlliquidValuationEngine.fit` / `.predict`) is the
real interface.

## 4. System Architecture & Technical Approach

Formulation: spread(x) = f(x) + ε, f ~ GP(0, k), x = [duration, rating
score, sector, liquidity score]. Kernel: `Constant × RBF + WhiteKernel`,
giving a flexible fit plus explicit observation noise, hyperparameters
optimized by marginal-likelihood maximization (`n_restarts_optimizer=3`,
fixed `random_state`). Features standardized before fitting. Posterior
mean → point estimate; posterior std → interval via `mean ± z·std` — an
exact credible interval under the GP's Bayesian model, not a heuristic
band. A separate deterministic module (`engine/daycount.py`) implements
ACT/360, ACT/365, 30/360 conventions, backward-generated cash-flow
schedules, and accrued/clean-dirty pricing, so the spread model composes
with exact cash-flow discounting given a full term sheet.

## 5. Invariants, Concurrency & Edge Conditions

Guaranteed invariants, each with a dedicated automated test:
- **Calibration**: empirical coverage of the stated confidence level holds
  out-of-sample (checked via Wilson score interval around observed
  coverage, across 3 independent seeds) — the central claim of the brief.
- **Monotonicity**: worse credit rating, all else equal, never decreases
  the inferred spread.
- **Extrapolation honesty**: targets outside the comparable set's feature
  range are flagged `is_extrapolation=True` and receive strictly wider
  intervals than comparable in-range targets.
- **Determinism**: identical inputs + `random_state` reproduce identical
  outputs bit-for-bit (required for an auditable pricing engine).
- **Day-count exactness**: ACT/360, ACT/365, 30/360 and schedule generation
  verified against hand-computed references, including the 30/360
  month-end edge case.
- **No single point of failure on bad config**: invalid confidence levels
  and predict-before-fit both raise explicit errors rather than silently
  producing nonsense.
This is a single-threaded, stateless-per-call engine — no concurrency
invariants apply (fit/predict are pure functions of their inputs).

## 6. Empirical Benchmarks & Performance Metrics

On 400 comparables / 60–150 held-out illiquid bonds (synthetic, seeded,
nonlinear generative process unseen by the engine): mean absolute spread
error ≈ 2–6 bps across seeds; empirical 95% CI coverage 93–100% across 3
independent seeds (nominal 95%); engine beats a naive comparable-mean
baseline by >2× on every tested seed; full fit+predict for 400+60 bonds
completes in ~4 seconds single-threaded. Environment: Python 3.13,
scikit-learn 1.9.1, pinned in `requirements.txt`.

## 7. Trade-Off Analysis & Scalability Limits

GP inference is O(n³) in comparable-set size — fine at n≈400, a bottleneck
past n≈5,000–10,000. At 10× scale: sparse/inducing-point GP approximations
(e.g. FITC) or a Bayesian neural net with MC-dropout, trading calibration
sharpness for O(n) scaling. Second limit: `spread_to_price` uses duration
as a scalar proxy for the full schedule; at scale, routing valuations
through `daycount.discount_cashflows` with real term sheets (implemented,
not yet wired into the CLI) removes that approximation.

## 8. AI Assistance Audit Log (Mandatory)

LLM used: Claude (Anthropic), for drafting and iterating on this codebase.
Caught bug: an early draft of `spread_to_price` contained a dead,
self-cancelling term (`... - face_value * duration * spread_bps/10000 * 0 +
...`) — syntactically valid, numerically inert, but a tell-tale sign of
unreviewed generated arithmetic. Diagnosis: the AI had tried two different
derivations of the duration-approximation price formula and left the
first attempt's dead remnant in place rather than removing it. Fix:
collapsed the function to the single correct closed form,
`face_value / (1 + total_yield) ** duration`, and added
`test_discounting_at_zero_yield_equals_sum_of_cashflows` as a regression
guard against similar silent arithmetic errors elsewhere in the pricing
path.
