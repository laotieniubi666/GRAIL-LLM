from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import minimize

from .utils import EPS, sigmoid, softplus


@dataclass
class OrdinalFit:
    shift: float
    scale: float
    thresholds: np.ndarray
    n_stages: int


class OrdinalDecoder:
    """Cumulative-link decoder with ordered thresholds (Eqs. 19-20)."""

    def __init__(self, n_stages: int = 5, l2: float = 1e-4, max_iter: int = 1000) -> None:
        if n_stages < 2:
            raise ValueError("n_stages must be at least 2")
        self.n_stages = n_stages
        self.l2 = l2
        self.max_iter = max_iter
        self.fit_: OrdinalFit | None = None

    def _decode_parameters(self, params: np.ndarray) -> OrdinalFit:
        shift = float(params[0])
        scale = float(softplus(params[1]) + 1e-4)
        first = float(params[2])
        thresholds = [first]
        for raw_increment in params[3:]:
            thresholds.append(thresholds[-1] + float(softplus(raw_increment)) + 1e-4)
        return OrdinalFit(shift, scale, np.asarray(thresholds), self.n_stages)

    @staticmethod
    def _probabilities_from_fit(z: Sequence[float], fit: OrdinalFit) -> np.ndarray:
        latent = fit.scale * np.asarray(z, dtype=float) + fit.shift
        thresholds = np.concatenate(([-np.inf], fit.thresholds, [np.inf]))
        probs = np.zeros((latent.size, fit.n_stages), dtype=float)
        for k in range(fit.n_stages):
            upper = np.ones_like(latent) if np.isposinf(thresholds[k + 1]) else sigmoid(thresholds[k + 1] - latent)
            lower = np.zeros_like(latent) if np.isneginf(thresholds[k]) else sigmoid(thresholds[k] - latent)
            probs[:, k] = np.clip(upper - lower, EPS, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    def _objective(self, params: np.ndarray, z: np.ndarray, y: np.ndarray) -> float:
        fit = self._decode_parameters(params)
        probs = self._probabilities_from_fit(z, fit)
        nll = -np.mean(np.log(probs[np.arange(y.size), y - 1] + EPS))
        return float(nll + self.l2 * np.dot(params, params))

    def fit(self, z: Iterable[float], y: Iterable[int]) -> "OrdinalDecoder":
        z_arr = np.asarray(list(z), dtype=float)
        y_arr = np.asarray(list(y), dtype=int)
        if z_arr.size != y_arr.size or z_arr.size == 0:
            raise ValueError("z and y must have the same nonzero length")
        if np.any((y_arr < 1) | (y_arr > self.n_stages)):
            raise ValueError(f"stages must be in [1, {self.n_stages}]")

        quantiles = np.quantile(z_arr, np.linspace(0.15, 0.85, self.n_stages - 1))
        increments = np.diff(quantiles)
        inverse_softplus = lambda x: np.log(np.expm1(max(float(x), 1e-3)))
        initial = [0.0, inverse_softplus(1.0), float(quantiles[0])]
        initial.extend(inverse_softplus(value) for value in increments)
        result = minimize(
            self._objective,
            np.asarray(initial, dtype=float),
            args=(z_arr, y_arr),
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-12},
        )
        if not np.all(np.isfinite(result.x)):
            raise RuntimeError(f"Ordinal optimization failed: {result.message}")
        self.fit_ = self._decode_parameters(result.x)
        return self

    def predict_proba(self, z: Iterable[float]) -> np.ndarray:
        if self.fit_ is None:
            raise RuntimeError("Call fit() before predict_proba()")
        return self._probabilities_from_fit(list(z), self.fit_)

    def predict(self, z: Iterable[float]) -> np.ndarray:
        return np.argmax(self.predict_proba(z), axis=1) + 1
