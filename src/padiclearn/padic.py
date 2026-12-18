"""Truncated p-adic integers and their ultrametric geometry.

An element of Z_p truncated at precision N (an element of Z / p^N Z) is stored
as its *digit tape* (a_0, a_1, ..., a_{N-1}), with z = sum_k a_k p^k.

Convention used throughout the project: a_0 is the most significant piece of
information. Two tapes are close when they share a long common prefix:

    |z - z'|_p = p^(-v(z - z')),   v(z - z') = length of the common prefix.

So the ball B(z, p^-v) is the set of tapes that start with z's first v digits,
and the space of tapes is the p-ary tree of prefixes.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

P_DEFAULT = 257  # smallest prime above 256 = number of byte values

# Digit 0 is reserved for padding ("end of text"); byte b is stored as digit b + 1.
PAD = 0


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True


def next_prime_above(n: int) -> int:
    """Smallest prime strictly greater than n (e.g. 256 -> 257, 128 -> 131)."""
    m = n + 1
    while not is_prime(m):
        m += 1
    return m


def bytes_to_tape(data: bytes, precision: int, p: int = P_DEFAULT) -> np.ndarray:
    """Encode a byte string as a digit tape of length `precision`.

    Byte b becomes digit b + 1, so it needs p >= 257; shorter strings are padded
    with PAD = 0 (which makes them p-adically close to their own prefixes).
    """
    if p < 257:
        raise ValueError("byte encoding needs p >= 257")
    tape = np.zeros(precision, dtype=np.int64)
    raw = np.frombuffer(data[:precision], dtype=np.uint8).astype(np.int64) + 1
    tape[: len(raw)] = raw
    return tape


def text_to_tape(text: str, precision: int, p: int = P_DEFAULT) -> np.ndarray:
    return bytes_to_tape(text.encode("utf-8"), precision, p)


def valuation(a: Sequence[int], b: Sequence[int]) -> int:
    """v(a - b) for digit tapes: the length of their common prefix.

    Returns len(a) when the tapes are equal (at the working precision; the true
    valuation is then >= the precision).
    """
    n = min(len(a), len(b))
    for k in range(n):
        if a[k] != b[k]:
            return k
    return n


def padic_distance(a: Sequence[int], b: Sequence[int], p: int = P_DEFAULT) -> float:
    """|a - b|_p = p^(-v(a - b)); 0 when equal at the working precision."""
    v = valuation(a, b)
    if v == min(len(a), len(b)) and len(a) == len(b):
        return 0.0
    return float(p) ** (-v)


def tape_to_int(tape: Sequence[int], p: int = P_DEFAULT) -> int:
    """Representative in [0, p^N) of the truncated p-adic integer sum a_k p^k."""
    z = 0
    for k, a in enumerate(tape):
        if not 0 <= a < p:
            raise ValueError(f"digit {a} out of range for p={p}")
        z += int(a) * p**k
    return z


def int_to_tape(z: int, precision: int, p: int = P_DEFAULT) -> list[int]:
    if z < 0:
        z %= p**precision  # negative integers have infinite p-adic expansions
    digits = []
    for _ in range(precision):
        digits.append(z % p)
        z //= p
    return digits


def eventual_period(tape: Sequence[int], min_repeats: int = 2) -> tuple[int, int] | None:
    """Detect an eventually periodic digit tape (a p-adic rational, if infinite).

    Returns (preperiod, period) for the shortest period that repeats at least
    `min_repeats` times up to the end of the tape, or None. Over a finite tape
    this is evidence, not proof, that the underlying p-adic number is rational.
    """
    n = len(tape)
    for period in range(1, n // min_repeats + 1):
        # smallest preperiod such that tape[k] == tape[k + period] for k >= pre
        pre = n - period
        while pre > 0 and tape[pre - 1] == tape[pre - 1 + period]:
            pre -= 1
        if (n - pre) >= min_repeats * period:
            return pre, period
    return None
