"""
Core invariant: empirical calibration of the confidence intervals.

The brief demands confidence metrics that are "rigorous, mathematically
sound" -- not just plausible-looking. The only real test of that claim is
empirical: does a stated (1 - alpha) confidence interval actually contain
the true value roughly (1 - alpha) of the time, on data the engine was
NOT fit on? This file is the empirical proof.

We use a Wilson score interval around the observed coverage rate itself,
rather than a bare point comparison, because with ~60-300 held-out bonds
a point estimate of coverage is itself noisy; the invariant is that 0.95
must lie within the *interval estimate* of the true coverage rate, not
that observed coverage equals 0.95 exactly.
"""
import math

import numpy as np
import pytest

from src.data.synthetic_market import generate_market
from src.engine.valuation import IlliquidValuationEngine


def _wilson_interval(successes: int, n: int, z: float = 2.576) -> tuple[float, float]:
    """99%-confidence Wilson score interval for a binomial proportion."""
    phat = successes / n
    denom = 1 + z ** 2 / n
    centre = phat + z ** 2 / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z ** 2 / (4 * n)) / n)
    return ((centre - margin) / denom, (centre + margin) / denom)


_CALIBRATION_SEEDS = [1, 7, 99]

# Seeds never used while designing the kernel: a genuine held-out check.
_POOLED_SEEDS = list(range(1001, 1013))


def _mean_ci(values, z: float = 2.576) -> tuple[float, float, float]:
    """Mean and 99% normal interval of the mean across independent markets."""
    v = np.asarray(values, dtype=float)
    se = v.std(ddof=1) / math.sqrt(len(v))
    return v.mean(), v.mean() - z * se, v.mean() + z * se


@pytest.fixture(scope="module", params=_CALIBRATION_SEEDS, ids=lambda s: f"seed{s}")
def fitted_market(request):
    """One fit per independent market, shared by every calibration check."""
    comparables, illiquid = generate_market(n_comparables=400, n_illiquid=150, seed=request.param)
    engine = IlliquidValuationEngine(random_state=0).fit(comparables)
    return request.param, engine, illiquid


@pytest.fixture(scope="module")
def pooled_markets():
    """Twelve independent markets, fitted once, for market-level statistics.

    Errors inside one market are correlated (they share the same fitted
    surface), so coverage is averaged per market and the uncertainty of
    that average comes from the spread across markets, not from a binomial
    model that would treat 150 correlated bonds as independent.
    """
    out = []
    for seed in _POOLED_SEEDS:
        comparables, illiquid = generate_market(n_comparables=400, n_illiquid=150, seed=seed)
        out.append((IlliquidValuationEngine(random_state=0).fit(comparables), illiquid))
    return out


def _covered(results, values) -> int:
    return sum(1 for r, v in zip(results, values) if r.ci_low_bps <= v <= r.ci_high_bps)


@pytest.mark.parametrize("level", [0.5, 0.8, 0.95])
def test_fair_value_coverage_matches_nominal_across_markets(pooled_markets, level):
    """Core invariant. For each nominal level, the average coverage of the
    true spread across 12 unseen markets must be statistically consistent
    with the level. This fails both ways: intervals that are too narrow
    (under-coverage) and intervals that are too wide (the pre-fix engine
    covered ~99% of true spreads with a nominal 50% interval).
    """
    per_market = []
    for engine, illiquid in pooled_markets:
        results = engine.predict(illiquid, confidence_level=level)
        per_market.append(_covered(results, illiquid["true_spread_bps"].to_numpy()) / len(results))
    mean, lo, hi = _mean_ci(per_market)
    detail = (f"nominal {level:.0%}: mean coverage {mean:.1%} across {len(per_market)} "
              f"markets, 99% CI [{lo:.1%}, {hi:.1%}]")
    # Under-coverage is the dangerous direction for a pricing interval: it
    # must not be statistically significant.
    assert hi >= level, "under-coverage: " + detail
    # Over-coverage is safe but wasteful; allow a small margin (coverage is
    # capped at 100%, so the mean is naturally pulled up near 95%).
    assert mean <= level + 0.10, "intervals too wide: " + detail


def test_standardized_errors_are_unit_scale(pooled_markets):
    """(estimate - truth) / std should look N(0, 1) when pooled. A std far
    above 1 means overconfident intervals, far below 1 means padded ones.
    """
    z = []
    for engine, illiquid in pooled_markets:
        for r, t in zip(engine.predict(illiquid), illiquid["true_spread_bps"].to_numpy()):
            z.append((r.point_estimate_spread_bps - t) / r.std_bps)
    z = np.asarray(z)
    assert 0.8 < z.std() < 1.25, f"standardized error std {z.std():.2f}"
    assert abs(z.mean()) < 0.25, f"standardized error mean {z.mean():.2f} (bias)"


def test_95_percent_ci_holds_on_each_reference_market(fitted_market):
    seed, engine, illiquid = fitted_market
    results = engine.predict(illiquid, confidence_level=0.95)
    covered = _covered(results, illiquid["true_spread_bps"].to_numpy())
    # Per market, coverage varies because errors are correlated; this is a
    # coarse floor that still catches a broken engine (fixed bands, wrong
    # units, std of zero), not a calibration test.
    assert covered / len(results) >= 0.80, f"seed={seed}: {covered}/{len(results)}"


def test_fair_value_interval_is_not_trivially_wide(fitted_market):
    seed, engine, illiquid = fitted_market
    results = engine.predict(illiquid, confidence_level=0.50)
    coverage = _covered(results, illiquid["true_spread_bps"].to_numpy()) / len(results)
    assert coverage < 0.80, f"seed={seed}: 50% interval covered {coverage:.1%} of true spreads"


def test_observed_quote_interval_is_calibrated_against_noisy_quotes(fitted_market):
    seed, engine, illiquid = fitted_market
    results = engine.predict(illiquid, confidence_level=0.95, interval="observed_quote")
    covered = _covered(results, illiquid["observed_spread_bps"].to_numpy())
    lo, hi = _wilson_interval(covered, len(results))
    assert lo <= 0.95 <= hi, (
        f"seed={seed}: {covered}/{len(results)} quotes covered "
        f"[Wilson 99% CI: {lo:.1%}, {hi:.1%}]"
    )


def test_observed_quote_interval_is_wider_than_fair_value_interval(fitted_market):
    _, engine, illiquid = fitted_market
    fair = engine.predict(illiquid, interval="fair_value")
    quote = engine.predict(illiquid, interval="observed_quote")
    for f, q in zip(fair, quote):
        assert q.std_bps > f.std_bps
        assert q.point_estimate_spread_bps == pytest.approx(f.point_estimate_spread_bps)


def test_tighter_confidence_level_yields_narrower_intervals(fitted_market):
    _, engine, illiquid = fitted_market
    wide = engine.predict(illiquid, confidence_level=0.99)
    narrow = engine.predict(illiquid, confidence_level=0.80)
    for w, n in zip(wide, narrow):
        assert (w.ci_high_bps - w.ci_low_bps) > (n.ci_high_bps - n.ci_low_bps)


def test_predict_time_overrides_match_constructor_settings():
    comparables, illiquid = generate_market(n_comparables=120, n_illiquid=10, seed=3)
    a = IlliquidValuationEngine(confidence_level=0.8, interval="observed_quote", random_state=0)
    b = IlliquidValuationEngine(random_state=0)
    ra = a.fit(comparables).predict(illiquid)
    rb = b.fit(comparables).predict(illiquid, confidence_level=0.8, interval="observed_quote")
    for x, y in zip(ra, rb):
        assert x == y


def test_rejects_invalid_confidence_level():
    with pytest.raises(ValueError):
        IlliquidValuationEngine(confidence_level=1.2)
    with pytest.raises(ValueError):
        IlliquidValuationEngine(confidence_level=0.0)
    with pytest.raises(ValueError):
        IlliquidValuationEngine(interval="bogus")


def test_predict_rejects_invalid_overrides():
    comparables, illiquid = generate_market(n_comparables=100, n_illiquid=5, seed=1)
    engine = IlliquidValuationEngine(random_state=0).fit(comparables)
    with pytest.raises(ValueError):
        engine.predict(illiquid, confidence_level=1.0)
    with pytest.raises(ValueError):
        engine.predict(illiquid, interval="bogus")


def test_predict_before_fit_raises():
    comparables, illiquid = generate_market(n_comparables=50, n_illiquid=5, seed=1)
    engine = IlliquidValuationEngine()
    with pytest.raises(RuntimeError):
        engine.predict(illiquid)
