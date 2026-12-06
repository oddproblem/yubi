"""
Illiquid-asset valuation engine.

Core idea: the credit spread of an illiquid bond is not directly observable,
but it is a smooth (if nonlinear) function of observable characteristics
shared with liquid comparables (duration, credit rating, sector,
liquidity). We fit a Gaussian Process Regressor over the comparable market,
then read off, for any illiquid bond, both

  (a) the posterior mean spread  -> point estimate, and
  (b) the posterior standard deviation -> a confidence interval
      mean +/- z * std that is an exact credible interval under the GP's
      Bayesian model.

Two kinds of interval are available, because they answer different
questions:

  interval="fair_value"      (default) uncertainty about the latent fair
                             spread f(x). The fitted observation-noise
                             variance is removed, so the interval targets
                             the true value, not a noisy quote of it.
  interval="observed_quote"  uncertainty about the next observed quote
                             f(x) + noise. Wider by the fitted quote noise.

Calibration of both is verified in tests/test_calibration.py against
held-out ground truth.

Kernel (see _build_kernel):

    k(x, x') = s1 * RBF_ARD(duration, rating, liquidity)
             + s2 * [sector(x) == sector(x')]
             + noise * [x == x']

duration, rating_score and liquidity_score are standardized and share one
smooth surface. sector_idx is categorical: one-hot encoded and modelled as
an independent random offset per sector, so the kernel never treats
sector 1 as "closer" to sector 2 than to sector 5. On 30 synthetic markets
this additive form fits ~12x faster than a single RBF over all columns and
its standardized errors have std 1.03 (1.0 = perfect calibration).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
from sklearn.preprocessing import StandardScaler

from src.engine.kernels import OnColumns

NUMERIC_FEATURES = ["duration", "rating_score", "liquidity_score"]
CATEGORICAL_FEATURE = "sector_idx"
FEATURE_COLUMNS = ["duration", "rating_score", "sector_idx", "liquidity_score"]
INTERVAL_TYPES = ("fair_value", "observed_quote")

# A target is also flagged as an extrapolation when its distance to the
# nearest comparable (in the kernel's own length-scale units) exceeds this
# multiple of the median distance between neighbouring comparables. On the
# synthetic markets no comparable is further than ~3.7x from its nearest
# neighbour, so 5x only fires on genuinely empty regions of feature space.
_NN_DISTANCE_MULTIPLE = 5.0

# Kernel hyperparameter search box. The RBF upper bound is wide on purpose:
# a near-linear effect (liquidity) is represented by a very long length
# scale, and a tight bound makes L-BFGS stall against it.
_LENGTH_SCALE_BOUNDS = (1e-2, 1e5)

# Extra random restarts of the marginal-likelihood optimizer. Measured on 15
# markets: 3 restarts never improved the optimum (max gain 0.0 nats) and cost
# ~5x the fit time, so the default is 0. Raise it for unfamiliar data.
_DEFAULT_RESTARTS = 0

# Smallest comparable set the engine will fit on. Calibration was validated
# from 100 comparables upward (see src/bench.py, coverage by market size);
# below that, kernel hyperparameters are poorly identified and intervals
# under-cover (about 85% at a nominal 95% with 20 comparables).
MIN_COMPARABLES = 100


def _check_level(level: float) -> float:
    """A confidence level must be in (0, 1) and give a finite z-score."""
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not (0.0 < level < 1.0)             or not math.isfinite(norm.ppf(0.5 + level / 2.0)):
        raise ValueError("confidence_level must be in (0, 1) and below 1 by more than float precision")
    return float(level)


@dataclass(frozen=True)
class ValuationResult:
    bond_id: str
    point_estimate_spread_bps: float
    std_bps: float
    ci_low_bps: float
    ci_high_bps: float
    confidence_level: float
    is_extrapolation: bool


class IlliquidValuationEngine:
    """Gaussian-Process-based spread inference engine.

    Deterministic given a fixed random_state: refitting on the same data
    reproduces identical point estimates and intervals (a hard requirement
    for a pricing engine that must be auditable).
    """

    def __init__(self, confidence_level: float = 0.95, random_state: int = 0,
                 interval: str = "fair_value", n_restarts_optimizer: int = _DEFAULT_RESTARTS):
        _check_level(confidence_level)
        if interval not in INTERVAL_TYPES:
            raise ValueError(f"interval must be one of {INTERVAL_TYPES}")
        self.confidence_level = confidence_level
        self.random_state = random_state
        self.interval = interval
        if isinstance(n_restarts_optimizer, bool) or not isinstance(n_restarts_optimizer, int)                 or n_restarts_optimizer < 0:
            raise ValueError("n_restarts_optimizer must be a non-negative integer")
        self.n_restarts_optimizer = n_restarts_optimizer
        self._scaler = StandardScaler()
        self._fitted = False
        self._sectors: Optional[np.ndarray] = None
        self._train_bounds: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # feature encoding
    # ------------------------------------------------------------------
    @staticmethod
    def _validate(frame: pd.DataFrame, what: str) -> None:
        missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
        if missing:
            raise KeyError(f"{what} is missing columns: {missing}")
        if len(frame) == 0:
            raise ValueError(f"{what} is empty")
        if frame[FEATURE_COLUMNS].isna().any().any():
            raise ValueError(f"{what} contains NaN in feature columns")
        sector = frame[CATEGORICAL_FEATURE].to_numpy(dtype=float)
        if not np.all(sector == np.round(sector)):
            raise ValueError("sector_idx must be an integer category")

    def _encode(self, frame: pd.DataFrame) -> np.ndarray:
        numeric = self._scaler.transform(frame[NUMERIC_FEATURES].to_numpy(dtype=float))
        sector = frame[CATEGORICAL_FEATURE].to_numpy(dtype=int)
        one_hot = (sector[:, None] == self._sectors[None, :]).astype(float)
        return np.hstack([numeric, one_hot])

    # ------------------------------------------------------------------
    # fit / predict
    # ------------------------------------------------------------------
    def fit(self, comparables: pd.DataFrame) -> "IlliquidValuationEngine":
        self._validate(comparables, "comparables")
        if len(comparables) < MIN_COMPARABLES:
            raise ValueError(f"need at least {MIN_COMPARABLES} comparables to fit, got {len(comparables)}")
        if "observed_spread_bps" not in comparables.columns:
            raise KeyError("comparables is missing columns: ['observed_spread_bps']")
        y = comparables["observed_spread_bps"].to_numpy(dtype=float)
        if not np.all(np.isfinite(y)):
            raise ValueError("observed_spread_bps contains NaN or infinite values")
        if y.std() == 0.0:
            raise ValueError("observed spreads have zero variance: nothing to learn uncertainty from")

        self._scaler.fit(comparables[NUMERIC_FEATURES].to_numpy(dtype=float))
        self._sectors = np.unique(comparables[CATEGORICAL_FEATURE].to_numpy(dtype=int))
        X = self._encode(comparables)

        # Standardize the target ourselves (instead of normalize_y) so the
        # fitted WhiteKernel noise level is in units we control and can be
        # converted back to bps exactly.
        self._y_mean = float(y.mean())
        self._y_std = float(y.std())
        y_n = (y - self._y_mean) / self._y_std

        kernel = self._build_kernel(len(NUMERIC_FEATURES), len(self._sectors))
        self._gp = GaussianProcessRegressor(
            kernel=kernel, normalize_y=False, n_restarts_optimizer=self.n_restarts_optimizer,
            random_state=self.random_state,
        )
        self._gp.fit(X, y_n)

        params = self._gp.kernel_.get_params()
        self._noise_var_n = float(next(v.noise_level for v in params.values() if isinstance(v, WhiteKernel)))
        self._length_scales = np.asarray(
            next(v.length_scale for v in params.values() if isinstance(v, RBF)), dtype=float)

        self._train_bounds = comparables[NUMERIC_FEATURES].agg(["min", "max"])
        # Nearest-comparable index, one per sector, in the numeric RBF's own
        # length-scale units (inputs the model treats as irrelevant count
        # for little). Sector is handled by grouping, not by distance.
        n_num = len(NUMERIC_FEATURES)
        sectors = comparables[CATEGORICAL_FEATURE].to_numpy(dtype=int)
        Xl = X[:, :n_num] / self._length_scales
        self._trees = {}
        own_nn = []
        for sec in self._sectors:
            pts = Xl[sectors == sec]
            tree = cKDTree(pts)
            self._trees[int(sec)] = tree
            if len(pts) > 1:
                d, _ = tree.query(pts, k=2)  # k=1 is the point itself
                own_nn.append(d[:, 1])
        typical_gap = float(np.median(np.concatenate(own_nn))) if own_nn else 0.0
        self._nn_threshold = _NN_DISTANCE_MULTIPLE * typical_gap

        self._fitted = True
        return self

    @staticmethod
    def _build_kernel(n_numeric: int, n_sectors: int):
        """Additive kernel: smooth surface over the numeric features, plus an
        independent random offset per sector, plus quote noise.

        The sector term is a dot product of one-hot vectors (1 for the same
        sector, 0 otherwise) scaled by a learned variance: a Bayesian
        random-effects model of sector premia, which is exactly how credit
        desks think about them.
        """
        numeric = list(range(n_numeric))
        sector = list(range(n_numeric, n_numeric + n_sectors))
        return (
            ConstantKernel(1.0, (1e-3, 1e3))
            * OnColumns(RBF(length_scale=np.ones(n_numeric),
                            length_scale_bounds=_LENGTH_SCALE_BOUNDS), tuple(numeric))
            + ConstantKernel(0.1, (1e-6, 1e2))
            * OnColumns(DotProduct(sigma_0=0.0, sigma_0_bounds="fixed"), tuple(sector))
            + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1e1))
        )

    @property
    def quote_noise_std_bps(self) -> float:
        """Fitted standard deviation of quote noise, in bps."""
        if not self._fitted:
            raise RuntimeError("engine must be fit() before reading quote noise")
        return float(np.sqrt(self._noise_var_n) * self._y_std)

    def _extrapolation_flags(self, targets: pd.DataFrame, X: np.ndarray) -> np.ndarray:
        values = targets[NUMERIC_FEATURES]
        lo, hi = self._train_bounds.loc["min"], self._train_bounds.loc["max"]
        outside_box = ((values < lo) | (values > hi)).any(axis=1).to_numpy()
        sectors = targets[CATEGORICAL_FEATURE].to_numpy(dtype=int)
        unseen_sector = ~np.isin(sectors, self._sectors)
        Xl = X[:, :len(NUMERIC_FEATURES)] / self._length_scales
        far_from_data = np.zeros(len(targets), dtype=bool)
        for i, sec in enumerate(sectors):
            tree = self._trees.get(int(sec))
            if tree is not None:
                d, _ = tree.query(Xl[i], k=1)
                far_from_data[i] = d > self._nn_threshold
        return outside_box | unseen_sector | far_from_data

    def predict(self, targets: pd.DataFrame, confidence_level: Optional[float] = None,
                interval: Optional[str] = None) -> list[ValuationResult]:
        """Price `targets`. `confidence_level` and `interval` default to the
        values given at construction; pass them to reuse one fitted engine
        for several interval settings without refitting.
        """
        if not self._fitted:
            raise RuntimeError("engine must be fit() before predict()")
        level = _check_level(self.confidence_level if confidence_level is None else confidence_level)
        kind = self.interval if interval is None else interval
        if kind not in INTERVAL_TYPES:
            raise ValueError(f"interval must be one of {INTERVAL_TYPES}")
        self._validate(targets, "targets")
        X = self._encode(targets)
        mean_n, std_n = self._gp.predict(X, return_std=True)

        var_n = std_n ** 2
        if kind == "fair_value":
            # sklearn's predictive variance includes the WhiteKernel term
            # for every test point; remove it to get the latent f(x) variance.
            var_n = np.clip(var_n - self._noise_var_n, 0.0, None)

        mean = self._y_mean + self._y_std * mean_n
        std = np.sqrt(var_n) * self._y_std
        z = norm.ppf(0.5 + level / 2.0)
        flags = self._extrapolation_flags(targets, X)

        ids = (targets["bond_id"].tolist() if "bond_id" in targets.columns
               else [f"TARGET{i}" for i in range(len(targets))])
        return [
            ValuationResult(
                bond_id=ids[i],
                point_estimate_spread_bps=float(mean[i]),
                std_bps=float(std[i]),
                ci_low_bps=float(mean[i] - z * std[i]),
                ci_high_bps=float(mean[i] + z * std[i]),
                confidence_level=level,
                is_extrapolation=bool(flags[i]),
            )
            for i in range(len(targets))
        ]

    def spread_to_price(self, spread_bps: float, base_yield: float, duration: float,
                         face_value: float = 100.0) -> float:
        """Map a credit spread to a clean price via a zero-coupon discount
        at the risk-free-plus-spread yield. A single-factor approximation
        (duration standing in for a full cash-flow schedule) -- sufficient
        for relative-value illiquid pricing. For cash-flow-exact pricing
        from a full term sheet, use engine.daycount.discount_cashflows.
        """
        total_yield = base_yield + spread_bps / 10_000.0
        if not 1.0 + total_yield > 0.0:
            raise ValueError("base_yield + spread must be above -100%")
        if duration < 0:
            raise ValueError("duration must be non-negative")
        return face_value / (1.0 + total_yield) ** duration
