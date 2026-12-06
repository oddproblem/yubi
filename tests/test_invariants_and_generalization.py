"""
Non-calibration invariants: monotonicity under credit risk, uncertainty
widening under extrapolation, determinism/reproducibility, and dynamic
generalization across independently-sampled markets (the anti-hardcoding
/ anti-overfitting invariant demanded by the brief).
"""
import numpy as np
import pandas as pd
import pytest

from src.data.synthetic_market import generate_market
from src.engine.valuation import IlliquidValuationEngine


def test_worse_credit_rating_increases_point_estimate_spread_holding_else_equal():
    """Monotonicity invariant: downgrading credit rating (higher
    rating_score = worse credit), all else equal, must not *decrease* the
    inferred spread. A model that ignores or inverts credit ordering fails
    a sanity check no desk would ever accept.
    """
    comparables, _ = generate_market(n_comparables=400, n_illiquid=5, seed=11)
    engine = IlliquidValuationEngine(random_state=0).fit(comparables)

    base = pd.DataFrame([{
        "bond_id": "A", "duration": 5.0, "rating_score": 1,
        "sector_idx": 0, "liquidity_score": 0.1,
    }])
    worse = pd.DataFrame([{
        "bond_id": "B", "duration": 5.0, "rating_score": 5,
        "sector_idx": 0, "liquidity_score": 0.1,
    }])

    r_base = engine.predict(base)[0]
    r_worse = engine.predict(worse)[0]
    assert r_worse.point_estimate_spread_bps > r_base.point_estimate_spread_bps


def test_extrapolation_beyond_training_range_is_flagged_and_more_uncertain():
    """Adversarial case: a target whose features fall outside the convex
    hull of the comparable market the engine was trained on. The engine
    must (a) flag it explicitly, and (b) assign it a wider confidence
    interval than a comparable, in-range target -- never silently
    extrapolate with false confidence.
    """
    comparables, _ = generate_market(n_comparables=200, n_illiquid=5, seed=22)
    engine = IlliquidValuationEngine(random_state=0).fit(comparables)

    in_range = pd.DataFrame([{
        "bond_id": "IN", "duration": 7.0, "rating_score": 3,
        "sector_idx": 2, "liquidity_score": 0.1,
    }])
    out_of_range = pd.DataFrame([{
        "bond_id": "OUT", "duration": 45.0,  # far beyond any comparable's duration
        "rating_score": 6, "sector_idx": 2, "liquidity_score": 0.01,
    }])

    r_in = engine.predict(in_range)[0]
    r_out = engine.predict(out_of_range)[0]

    assert r_out.is_extrapolation is True
    assert r_in.is_extrapolation is False
    assert r_out.std_bps > r_in.std_bps


def test_deterministic_given_fixed_random_state():
    """Reproducibility invariant: an auditable pricing engine must not
    silently vary run-to-run given identical inputs and configuration.
    """
    comparables, illiquid = generate_market(n_comparables=150, n_illiquid=10, seed=5)

    e1 = IlliquidValuationEngine(random_state=0).fit(comparables)
    e2 = IlliquidValuationEngine(random_state=0).fit(comparables)

    r1 = e1.predict(illiquid)
    r2 = e2.predict(illiquid)

    for a, b in zip(r1, r2):
        assert a.point_estimate_spread_bps == pytest.approx(b.point_estimate_spread_bps)
        assert a.std_bps == pytest.approx(b.std_bps)


@pytest.mark.parametrize("seed", [101, 202, 303, 404])
def test_generalizes_across_independently_sampled_markets(seed):
    """Anti-hardcoding / anti-overfitting invariant. The engine contains no
    lookup tables and no seed-specific constants; it must perform
    comparably (low out-of-sample error, no crashes) on markets it has
    never seen, generated with seeds chosen only at test time.
    """
    comparables, illiquid = generate_market(n_comparables=350, n_illiquid=80, seed=seed)
    engine = IlliquidValuationEngine(random_state=0).fit(comparables)
    results = engine.predict(illiquid)

    truth = illiquid["true_spread_bps"].to_numpy()
    errors = np.array([
        abs(r.point_estimate_spread_bps - t) for r, t in zip(results, truth)
    ])
    # A naive "predict the training mean" baseline on this generative
    # process has MAE well over 60 bps; the fitted engine must beat it
    # decisively on every independently drawn market.
    assert errors.mean() < 15.0, f"seed={seed}: MAE {errors.mean():.2f} bps too high"
    assert all(r.std_bps > 0 for r in results)


def test_beats_naive_mean_baseline_by_a_wide_margin():
    comparables, illiquid = generate_market(n_comparables=350, n_illiquid=80, seed=77)
    engine = IlliquidValuationEngine(random_state=0).fit(comparables)
    results = engine.predict(illiquid)
    truth = illiquid["true_spread_bps"].to_numpy()

    model_mae = np.mean([abs(r.point_estimate_spread_bps - t) for r, t in zip(results, truth)])
    naive_pred = comparables["observed_spread_bps"].mean()
    naive_mae = np.mean(np.abs(truth - naive_pred))

    assert model_mae < naive_mae * 0.5


def _one_target(**overrides):
    row = {"bond_id": "T", "duration": 6.0, "rating_score": 3,
           "sector_idx": 1, "liquidity_score": 0.3}
    row.update(overrides)
    return pd.DataFrame([row])


@pytest.fixture(scope="module")
def fitted_engine():
    comparables, _ = generate_market(n_comparables=300, n_illiquid=5, seed=31)
    return IlliquidValuationEngine(random_state=0).fit(comparables)


def test_sector_is_categorical_not_ordinal(fitted_engine):
    with pytest.raises(ValueError):
        fitted_engine.predict(_one_target(sector_idx=2.5))


def test_unseen_sector_is_flagged_as_extrapolation(fitted_engine):
    r = fitted_engine.predict(_one_target(sector_idx=17))[0]
    assert r.is_extrapolation is True


def test_target_inside_every_range_but_far_from_any_comparable_is_flagged():
    # Comparables only ever pair short duration with good credit and long
    # duration with bad credit. A short-duration CCC bond is inside both
    # per-feature ranges yet unlike anything the engine has seen.
    comparables, _ = generate_market(n_comparables=600, n_illiquid=5, seed=8)
    diag = comparables[
        ((comparables.duration < 5) & (comparables.rating_score <= 1))
        | ((comparables.duration > 10) & (comparables.rating_score >= 5))
    ]
    engine = IlliquidValuationEngine(random_state=0).fit(diag)
    corner = _one_target(duration=2.0, rating_score=6, sector_idx=int(diag.sector_idx.iloc[0]))
    lo, hi = diag[["duration", "rating_score"]].min(), diag[["duration", "rating_score"]].max()
    assert lo.duration <= 2.0 <= hi.duration and lo.rating_score <= 6 <= hi.rating_score
    assert engine.predict(corner)[0].is_extrapolation is True


def test_missing_bond_id_gets_positional_label(fitted_engine):
    r = fitted_engine.predict(_one_target().drop(columns=["bond_id"]))
    assert r[0].bond_id == "TARGET0"


@pytest.mark.parametrize("bad", [
    _one_target().drop(columns=["rating_score"]),
    _one_target(duration=float("nan")),
    _one_target().iloc[:0],
])
def test_predict_rejects_malformed_targets(fitted_engine, bad):
    with pytest.raises((KeyError, ValueError)):
        fitted_engine.predict(bad)


def test_spread_to_price_moves_inversely_with_spread(fitted_engine):
    p_tight = fitted_engine.spread_to_price(100, base_yield=0.04, duration=5)
    p_wide = fitted_engine.spread_to_price(300, base_yield=0.04, duration=5)
    assert fitted_engine.spread_to_price(0, 0.0, 5) == pytest.approx(100.0)
    assert p_wide < p_tight < 100.0
