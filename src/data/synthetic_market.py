"""
Synthetic comparable-bond market generator.

Generates a population of *liquid, actively-traded* comparable bonds whose
observed yield spreads follow a known-but-hidden latent generative process
(a function of duration, credit rating, sector and a liquidity factor, plus
idiosyncratic noise). The valuation engine never sees this generative
function directly -- it only ever sees noisy observed spreads for a sampled
subset of comparables (exactly like a real desk would), so point estimates
and confidence intervals are learned, never hardcoded or looked up.

A separate `illiquid` population is drawn from the *same* generative
process to serve as ground truth for calibration testing, but the engine
is never fit on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RATING_SCALE = {
    "AAA": 0, "AA": 1, "A": 2, "BBB": 3, "BB": 4, "B": 5, "CCC": 6,
}
SECTORS = ["Financials", "Industrials", "Energy", "Technology", "Utilities", "Consumer"]


def _true_spread_bps(duration: float, rating_score: int, sector_idx: int,
                      liquidity_score: float) -> float:
    """Hidden ground-truth generative function for credit spread (bps).

    Nonlinear in duration and rating on purpose, so a naive linear model
    under-fits and the engine's nonlinearity (GP / kernel model) earns its
    keep. This function is used ONLY to synthesize data -- the valuation
    engine has no access to it.
    """
    sector_bias = np.array([10, 25, 60, -5, 5, 15])[sector_idx]
    return (
        15.0
        + 18.0 * duration
        + 0.6 * duration ** 1.6
        + 55.0 * rating_score
        + 6.0 * rating_score ** 2
        + sector_bias
        - 40.0 * liquidity_score
    )


def generate_bond_population(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Draw `n` bonds (features + a noisy observed spread) from the hidden
    generative process. Shared by both the comparables market and the
    held-out illiquid ground-truth set, with independent noise draws.
    """
    duration = rng.uniform(0.5, 15.0, size=n)
    rating_score = rng.integers(0, 7, size=n)
    sector_idx = rng.integers(0, len(SECTORS), size=n)
    liquidity_score = rng.beta(2, 2, size=n)  # 0 (illiquid) .. 1 (liquid)
    coupon_rate = rng.uniform(0.02, 0.09, size=n)

    true_spread = _true_spread_bps(duration, rating_score, sector_idx, liquidity_score)
    noise = rng.normal(0.0, 8.0, size=n)  # market micro-noise, bps
    observed_spread = true_spread + noise

    return pd.DataFrame({
        "bond_id": [f"BND{i:05d}" for i in range(n)],
        "duration": duration,
        "rating_score": rating_score,
        "rating": [list(RATING_SCALE.keys())[r] for r in rating_score],
        "sector_idx": sector_idx,
        "sector": [SECTORS[s] for s in sector_idx],
        "liquidity_score": liquidity_score,
        "coupon_rate": coupon_rate,
        "true_spread_bps": true_spread,   # kept for test-time validation only
        "observed_spread_bps": observed_spread,
    })


def generate_market(n_comparables: int = 400, n_illiquid: int = 60,
                     seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (comparables, illiquid_targets).

    `comparables`: liquid market with observed spreads -- this is all the
    engine is fit on.
    `illiquid_targets`: held-out bonds with the SAME hidden generative
    process but systematically lower liquidity_score (they are, after all,
    illiquid) and no observed market price -- used only to score the engine.
    """
    rng = np.random.default_rng(seed)
    comparables = generate_bond_population(n_comparables, rng)

    illiquid = generate_bond_population(n_illiquid, rng)
    # Illiquid instruments are illiquid: force low liquidity score and
    # recompute their true/observed spread consistently with that.
    illiquid["liquidity_score"] = rng.uniform(0.0, 0.25, size=n_illiquid)
    illiquid["true_spread_bps"] = _true_spread_bps(
        illiquid["duration"].to_numpy(),
        illiquid["rating_score"].to_numpy(),
        illiquid["sector_idx"].to_numpy(),
        illiquid["liquidity_score"].to_numpy(),
    )
    # observed_spread_bps on the illiquid set represents the *unobservable*
    # fair value -- never shown to the engine, only used by tests/scoring.
    illiquid["observed_spread_bps"] = illiquid["true_spread_bps"] + rng.normal(0.0, 8.0, n_illiquid)

    return comparables.reset_index(drop=True), illiquid.reset_index(drop=True)
