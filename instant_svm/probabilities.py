"""Fit a monotone probability map from disjoint, equally weighted calibration tasks."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def _observations(scores, labels):
    """Use 1 for positive, 0/2 for hard/easy negative, and -1 for padding."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    if (
        scores.ndim != 2
        or labels.shape != scores.shape
        or not labels.size
        or not np.isin(labels, [-1, 0, 1, 2]).all()
    ):
        raise ValueError("Expected score and label matrices with matching dimensions")
    valid = labels != -1
    if not valid.any(1).all() or not np.isfinite(scores[valid]).all():
        raise ValueError("Need finite observations in every task")
    weights = valid / valid.sum(1, keepdims=True) / len(labels)
    return scores[valid], (labels[valid] == 1).astype(float), weights[valid]


@dataclass(frozen=True)
class ProbabilityMap:
    """Platt scaling leaves ranking within a task unchanged."""

    slope: float = 1.0
    intercept: float = 0.0

    def __post_init__(self):
        if not np.isfinite((self.slope, self.intercept)).all() or self.slope <= 0:
            raise ValueError("Need a positive finite slope and finite intercept")

    def predict(self, margins):
        return expit(
            np.asarray(margins, dtype=np.float64) * self.slope + self.intercept
        )

    @classmethod
    def fit(cls, scores, labels):
        x, y, w = _observations(scores, labels)
        if y.min() == y.max():
            raise ValueError("Both labels are required for probability fitting")

        def objective(params):
            logits = x * params[0] + params[1]
            residual = (expit(logits) - y) * w
            value = w @ (np.logaddexp(0.0, logits) - y * logits)
            return value, np.array([residual @ x, residual.sum()])

        result = minimize(
            objective,
            [1.0, 0.0],
            method="L-BFGS-B",
            jac=True,
            bounds=[(1e-5, 100.0), (-100.0, 100.0)],
        )
        if not result.success:
            raise ValueError(result.message)
        return cls(*map(float, result.x))

    def metrics(self, scores, labels):
        x, y, w = _observations(scores, labels)
        p = self.predict(x)
        logits = x * self.slope + self.intercept
        bins = np.minimum(9, (p * 10).astype(int))
        return {
            "brier": float(w @ ((p - y) ** 2)),
            "log_loss": float(w @ (np.logaddexp(0.0, logits) - y * logits)),
            "ece10": float(np.abs(np.bincount(bins, weights=w * (p - y))).sum()),
        }
