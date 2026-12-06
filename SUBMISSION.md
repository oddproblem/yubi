Submission Header: Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Argha Saha
Institution & Roll Identifier: Vellore Institute of Technology, AP | 23BCE8806
GitHub Repository Link: https://github.com/oddproblem/yubi
Target Commit Hash: 357fb5601fad242d4cdca0fd1e38c941d643af39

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
  credible interval at any chosen level, and an explicit extrapolation
  flag if the bond is unlike the comparable set (outside its range, in an
  unseen sector, or in an empty corner of feature space).
- Two interval types answer two desk questions: `fair_value` (where is
  the true spread, used for marks) and `observed_quote` (where will the
  next quote print, used to sanity-check dealer quotes).
- **Trade-off:** a Gaussian Process (GP) was chosen over a simpler linear/
  Bayesian-ridge model. GPs cost more to fit (cubic in comparable count)
  but give nonlinear fit *and* input-dependent uncertainty for free — the
  interval widens automatically in sparse/out-of-range regions, which a
  fixed-variance linear model cannot do. At desk scale (hundreds, not
  millions, of comparables) the cubic cost is a non-issue.

## 3. User Interface Design

Two interfaces over one engine:

- **CLI** (`python -m src.cli`): batch pipeline with options for seed,
  market size, confidence level and interval type; writes CSV and JSON.
- **Web UI** (`python -m src.web`): a single page served by a
  standard-library HTTP server (no new dependency, works offline). Six
  tabs: market run against hidden truth, pricing of user-entered bonds,
  sensitivity sweeps that show where extrapolation starts, calibration,
  day-count and cash-flow calculator, and live invariant checks.

The engine's public API (`IlliquidValuationEngine.fit` / `.predict`) stays
the real integration point for desk tooling. The web layer is split into
`api.py` (pure, validated handler functions) and `server.py` (routing and
encoding only), so all request validation is unit-tested without a server.

## 4. System Architecture & Technical Approach

Formulation: quote(x) = f(x) + e, e ~ N(0, s^2), f ~ GP(0, k), with an
additive kernel

    k(x, x') = s1 * RBF_ARD(duration, rating, liquidity) + s2 * [same sector]

The RBF term models a smooth surface over the numeric features, one length
scale each. The sector term is a dot product of one-hot vectors, i.e. a
Bayesian random effect per sector, matching how sector premia behave
(additive offsets). Each term sees only its own columns through `OnColumns`
(`src/engine/kernels.py`), a wrapper adding "active dimensions" to
scikit-learn kernels; its analytic gradient is tested against finite
differences. Hyperparameters are fitted by marginal likelihood.

Posterior mean gives the point estimate. The `fair_value` interval uses the
posterior variance of f(x) with the fitted noise variance removed; the
`observed_quote` interval keeps it. Extrapolation is flagged by a range
check, an unseen-sector check and a nearest-comparable distance check in
the kernel's own length-scale units. `engine/daycount.py` implements
ACT/360, ACT/365, 30/360 Bond Basis and 30/360 US, backward-generated
schedules with prorated short first coupons, accrued interest and
clean/dirty pricing.

## 5. Invariants, Concurrency & Edge Conditions

163 automated tests (about 22 s). Guaranteed invariants:

- **Calibration**: for nominal 50%, 80% and 95%, mean coverage of the true
  spread across 12 unseen markets is statistically consistent with the
  level (no significant under-coverage; at most 10 points of over-coverage),
  and pooled standardized errors have unit scale and no bias. Statistics are
  computed across markets because errors within one market are correlated.
- **Monotonicity**: worse rating never lowers the spread (all seven ratings).
- **Extrapolation honesty**: out-of-range, unseen-sector and empty-corner
  bonds are flagged and receive wider intervals.
- **Determinism**: identical inputs reproduce identical outputs, independent
  of batching and row order.
- **Safety boundaries**: the engine refuses fewer than 100 comparables
  (coverage measurably degrades below that), constant spreads, NaN or
  infinite inputs, fractional sectors, and confidence levels that would give
  infinite intervals. The API adds type and range checks, a 256 KB body cap,
  a 15 s socket timeout, overflow-safe number parsing, and maps every client
  mistake to a 4xx with a message; tracebacks never reach a client.
- **Cash-flow exactness**: hand-computed day-count references, month-end
  schedules, prorated stubs (off-cycle bonds price at par at their coupon
  yield), accrual zero on coupon dates and monotone within periods.
- **Concurrency**: the web server is multi-threaded. Fitted engines are cached
  in a bounded LRU with per-market locks, so a market is fitted exactly once
  under concurrent requests (tested with 12 parallel requests), cached
  requests never wait on another market's fit (tested), and at most two fits
  run at once.

An independent adversarial review reproduced 11 defects; each is fixed and
has a regression test in `tests/test_robustness.py`.

## 6. Empirical Benchmarks & Performance Metrics

From `python -m src.bench` (raw data in `sample_data/benchmark.json`;
Windows 11, Intel Raptor Lake laptop, Python 3.14.2, scikit-learn 1.9.1):

- **Calibration, 30 unseen markets x 150 bonds**: coverage 51.5% / 80.4% /
  89.6% / 94.7% / 99.0% at nominal 50 / 80 / 90 / 95 / 99%, every nominal
  level inside the 99% CI of the measured mean; standardized error std 0.99
  (bootstrap 99% CI 0.97-1.02).
- **Accuracy**: mean absolute error 1.33 bps (99% CI 1.18-1.48), against a
  naive comparable-mean baseline of about 165 bps
  on the default market (seed 42).
- **Against the original design** (same 10 markets): error 3.25 to 1.23
  bps, 95% interval width 37.7 to 6.6 bps, fit time 5,968 to 764 ms, and
  50%-interval coverage from 94% (badly over-wide) to 54%.
- **Latency**: fit p50 34 / 118 / 740 / 3,007 ms at 100 / 200 / 400 / 800
  comparables (measured scaling exponent 2.20); pricing 2.2 ms for one bond,
  33,000 bonds/s in batches of 1,000.
- **By market size**: the 95% level stays inside the measured CI from 100
  to 800 comparables; error falls from 3.05 to 0.88 bps.

## 7. Trade-Off Analysis & Scalability Limits

- **GP vs boosting/linear**: uncertainty comes from the same posterior as the
  estimate and grows away from data; boosting needs a bolted-on quantile or
  conformal layer. Cost is O(n^3) in comparables: fine to a few thousand.
- **Additive vs single RBF kernel**: a single RBF cannot express additive
  sector offsets; it blended sectors and was confidently wrong on some
  markets (73% coverage at 95%). The additive form fixed calibration, cut
  error from 3.25 to 1.23 bps and fitted about 8x faster.
- **No optimizer restarts**: measured zero likelihood gain over 15 markets at
  5x the cost; still configurable.
- **Strict under-coverage test, lenient over-coverage test**: narrow intervals
  are the dangerous failure for a desk.
- **Limits at 10x scale**: past about 5,000-10,000 comparables move to sparse
  or inducing-point GPs, or local GPs per sector. Per-market coverage varies
  (71-100% at 95%) because errors within a market are correlated; guaranteed
  per-market coverage would need a conformal layer. Hyperparameter
  uncertainty is not propagated. `spread_to_price` still uses duration as a
  single cash flow; routing through `daycount.discount_cashflows` with real
  term sheets removes that approximation.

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

Further issues caught during AI-assisted verification (Claude ran the
project, probed every public function, and a separate review agent tried to
break the engine and API). Each was diagnosed, fixed and covered by a test:

- **Interval scored against the wrong target.** The original interval
  included quote noise but was scored against the noise-free true spread,
  so a nominal 50% interval covered about 94% of bonds and the calibration
  test could not detect over-wide intervals (it passed whenever coverage was
  at least 95%). Fix: separate `fair_value` and `observed_quote` intervals,
  and a test that fails on padded intervals.
- **Kernel misspecification.** After that fix, one unseen market showed 73%
  coverage at 95%: a single RBF over one-hot sectors could not represent
  additive sector premia. Fix: additive kernel via the new `OnColumns`
  wrapper; calibration now verified across 30 markets.
- **Cash-flow bugs.** Schedules drifted off month-end dates (31 Aug became
  28 Aug); accrued interest on a coupon date returned a full coupon; a short
  first period paid a full coupon (an off-cycle 5% bond priced at 101.66 at
  a 5% yield). Fix: dates offset from maturity, half-open period lookup, and
  prorated stub coupons.
- **Boundary and robustness defects.** Intervals of +/-0.06 bps from a single
  comparable; infinite intervals at confidence 0.9999999999999999; several
  JSON inputs (huge integers, deep nesting, `2.0` for an integer) producing a
  500 or no response; a global cache lock that made a cached request wait
  22.7 s behind an unrelated fit. Fix: minimum training size, level checks,
  overflow-safe parsing, socket timeout, per-market locks.

Mistakes the AI made while producing these fixes, caught by its own tests,
measurements or the review agent before they reached this commit:

- **Wrong first hypothesis for the kernel.** Claude first added a linear
  (DotProduct) kernel term to fix the under-coverage. It did not
  help; the real cause was that sector offsets were forced through the
  RBF's distance. Measuring coverage per market, not pooled, exposed this.
- **`OnColumns` broke scikit-learn's cloning twice.** The first version
  left `columns` out of `get_params`, the second converted it inside the
  constructor ("constructor modifies parameter"). Both failed at fit time;
  the fix stores the argument unmodified and a test now checks clone,
  equality and the analytic gradient.
- **Equality ignored the columns.** The same wrapper compared only the
  inner kernel, so two kernels on different columns compared equal. Found by
  the review agent.
- **Extrapolation threshold too tight.** A 99th-percentile nearest-neighbour
  cut-off flagged an in-range test bond as extrapolation. Replaced with 5x
  the median within-sector gap, which leaves in-range bonds unflagged and
  still flags empty corners (both tested).
- **Test suite too slow.** The first calibration rewrite fitted a fresh
  engine per test and took 195 s, which would have broken the three-minute
  container budget. Shared module-scoped fixtures and predict-time overrides
  brought it to about 22 s.
- **Over-strict two-sided test.** The first market-level test also failed
  on over-coverage and tripped at the 95% level (97.6% on held-out seeds),
  because coverage cannot exceed 100% and is pulled upward near the top.
  Under-coverage stays strictly tested; over-coverage gets a 10-point
  margin, and a separate test still fails padded intervals.
- **Bugs in the AI's own new web layer.** Several of the reviewer's 11
  findings were in code written earlier in this same session: a single
  global lock (cached requests waited on unrelated fits), a cache key that
  included the target count (needless refits), a negative Content-Length
  answered with 413 instead of 400, and a stalled request body that held a
  connection open indefinitely. All are fixed and in `tests/test_robustness.py`.
- **Stale write-up.** After the model changed, this document still described
  the old kernel, a CLI-only interface and old benchmark figures. It was
  rewritten from `sample_data/benchmark.json` and every figure re-checked
  against that file.
