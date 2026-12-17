"""Text -> digit tapes in Z_257, most significant information first."""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .padic import PAD, P_DEFAULT, text_to_tape


class RawByteTape(TransformerMixin, BaseEstimator):
    """The text's UTF-8 bytes, read left to right, as a 257-adic tape.

    The p-adic distance then only sees the common prefix of the two messages:
    it is the naive baseline that the other encodings must beat.
    """

    def __init__(self, precision: int = 64):
        self.precision = precision

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.stack([text_to_tape(t, self.precision) for t in X])


def _trigrams(text: str) -> list[bytes]:
    b = text.lower().encode("utf-8")
    return [b[i : i + 3] for i in range(len(b) - 2)]


class TfidfTrigramTape(TransformerMixin, BaseEstimator):
    """Rank a text's byte trigrams by tf-idf, most important first, and write
    the top `n_trigrams` of them as a tape of 3 * n_trigrams digits.

    This is the "ribbon" of the project: digit block k holds the k-th most
    informative feature, so a long common prefix means "same top features in
    the same order". The idf is learnt on the training fold only.
    """

    def __init__(self, n_trigrams: int = 8):
        self.n_trigrams = n_trigrams

    def fit(self, X, y=None):
        df = Counter()
        for t in X:
            df.update(set(_trigrams(t)))
        n = len(X)
        self.idf_ = {g: np.log((1 + n) / (1 + c)) + 1.0 for g, c in df.items()}
        self.unseen_idf_ = np.log(1 + n) + 1.0
        return self

    def _tape(self, text: str) -> np.ndarray:
        tf = Counter(_trigrams(text))
        # ties broken by the trigram bytes, so the tape is deterministic
        ranked = sorted(tf, key=lambda g: (-tf[g] * self.idf_.get(g, self.unseen_idf_), g))
        tape = np.full(3 * self.n_trigrams, PAD, dtype=np.int64)
        for k, g in enumerate(ranked[: self.n_trigrams]):
            tape[3 * k : 3 * k + 3] = np.frombuffer(g, dtype=np.uint8).astype(np.int64) + 1
        return tape

    def transform(self, X):
        return np.stack([self._tape(t) for t in X])


__all__ = ["RawByteTape", "TfidfTrigramTape", "P_DEFAULT"]
