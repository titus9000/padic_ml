"""Nearest-neighbour classification in an ultrametric space of digit tapes.

In Z_p the k nearest neighbours of a point are not a sphere but a *ball*: the
training tapes sharing the longest possible prefix with the query. Sorting the
training tapes lexicographically turns every ball into a contiguous range, so a
query costs O(N log n) instead of O(n N).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class PadicBallClassifier(ClassifierMixin, BaseEstimator):
    """Predict with the label frequencies of the smallest p-adic ball around
    the query that holds at least `min_points` training tapes.

    Parameters
    ----------
    min_points : int
        The ultrametric analogue of k in k-NN.
    alpha : float
        Additive (Laplace) smoothing of the class frequencies in the ball.
    """

    def __init__(self, min_points: int = 5, alpha: float = 1.0):
        self.min_points = min_points
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        order = sorted(range(len(X)), key=lambda i: tuple(X[i]))
        self._keys = [tuple(int(d) for d in X[i]) for i in order]
        self._y = y_idx[order]
        # prefix sums of one-hot labels -> class counts of any range in O(1)
        onehot = np.eye(len(self.classes_), dtype=np.int64)[self._y]
        self._cum = np.vstack([np.zeros(len(self.classes_), dtype=np.int64), np.cumsum(onehot, axis=0)])
        self.precision_ = X.shape[1]
        return self

    def _ball_range(self, prefix: tuple) -> tuple[int, int]:
        lo = bisect_left(self._keys, prefix)
        # every key starting with `prefix` is < prefix + (inf,)
        hi = bisect_right(self._keys, prefix + (float("inf"),))
        return lo, hi

    def ball_radius_exponent(self, x) -> int:
        """Largest v such that B(x, p^-v) holds >= min_points training tapes."""
        key = tuple(int(d) for d in x)
        lo_v, hi_v = 0, len(key)
        # ball size is non-increasing in v: binary search the largest valid v
        while lo_v < hi_v:
            mid = (lo_v + hi_v + 1) // 2
            lo, hi = self._ball_range(key[:mid])
            if hi - lo >= self.min_points:
                lo_v = mid
            else:
                hi_v = mid - 1
        return lo_v

    def predict_proba(self, X):
        X = np.asarray(X)
        out = np.empty((len(X), len(self.classes_)))
        for i, x in enumerate(X):
            v = self.ball_radius_exponent(x)
            lo, hi = self._ball_range(tuple(int(d) for d in x[:v]))
            counts = self._cum[hi] - self._cum[lo] + self.alpha
            out[i] = counts / counts.sum()
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
