"""
Kernel building blocks that scikit-learn does not ship.

`OnColumns` restricts any scikit-learn kernel to a subset of input columns
(GPflow and GPyTorch call this "active dimensions"). It lets the valuation
engine build an additive kernel

    k(x, x') = RBF(numeric features) + sector random effect + noise

where each part only sees the columns it is meant to model.

Implementation note: it subclasses `Exponentiation` with exponent 1 so that
scikit-learn's hyperparameter plumbing (theta, bounds, cloning, gradient
shape) is inherited unchanged; only the column slicing is added.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.gaussian_process.kernels import Exponentiation, Kernel


class OnColumns(Exponentiation):
    """Apply `kernel` to `columns` of the input only."""

    def __init__(self, kernel: Kernel, columns: Sequence[int], exponent: float = 1.0):
        if exponent != 1.0:
            raise ValueError("OnColumns only supports exponent=1")
        super().__init__(kernel=kernel, exponent=1.0)
        # Stored exactly as given: sklearn's clone() requires constructor
        # parameters to be kept unmodified.
        self.columns = columns

    def get_params(self, deep: bool = True) -> dict:
        params = super().get_params(deep=deep)  # kernel, exponent (+ nested)
        params["columns"] = self.columns
        return params

    def _slice(self, X):
        return None if X is None else np.asarray(X)[:, list(self.columns)]

    def __call__(self, X, Y=None, eval_gradient=False):
        return super().__call__(self._slice(X), self._slice(Y), eval_gradient)

    def diag(self, X):
        return super().diag(self._slice(X))

    def __eq__(self, other) -> bool:
        return (type(self) is type(other) and tuple(self.columns) == tuple(other.columns)
                and self.kernel == other.kernel)

    __hash__ = None  # mutable hyperparameters, like other sklearn kernels

    def __repr__(self) -> str:
        return f"{self.kernel!r}[cols {list(self.columns)}]"
