import numpy as np

from padiclearn import PadicBallClassifier, RawByteTape, TfidfTrigramTape
from padiclearn.padic import (
    eventual_period,
    int_to_tape,
    next_prime_above,
    padic_distance,
    tape_to_int,
    text_to_tape,
    valuation,
)


def test_primes():
    assert next_prime_above(256) == 257
    assert next_prime_above(128) == 131


def test_tape_roundtrip_and_valuation():
    p, n = 257, 6
    z = 123456789
    tape = int_to_tape(z, n, p)
    assert tape_to_int(tape, p) == z
    # v_p(z - z') equals the common prefix length of the tapes
    z2 = z + 5 * p**3
    assert valuation(int_to_tape(z, n, p), int_to_tape(z2, n, p)) == 3


def test_ultrametric_inequality():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b, c = (rng.integers(0, 3, 8) for _ in range(3))
        assert padic_distance(a, c) <= max(padic_distance(a, b), padic_distance(b, c)) + 1e-15


def test_text_tape_padding():
    t = text_to_tape("ab", 4)
    assert list(t) == [ord("a") + 1, ord("b") + 1, 0, 0]


def test_eventual_period():
    assert eventual_period([7, 1, 2, 3, 1, 2, 3, 1, 2, 3]) == (1, 3)
    assert eventual_period([1, 2, 3, 4, 5]) is None


def test_ball_classifier_prefix_rule():
    X = RawByteTape(8).transform(["win cash", "win prize", "win now!", "hello mum", "hello dad", "hey you"])
    y = np.array([1, 1, 1, 0, 0, 0])
    clf = PadicBallClassifier(min_points=2, alpha=0.0).fit(X, y)
    q = RawByteTape(8).transform(["win a car", "hello bob"])
    assert list(clf.predict(q)) == [1, 0]
    # "win a car" shares "win " with 3 points; "hello bob" shares "hello " with 2
    assert clf.ball_radius_exponent(q[0]) == 4
    assert clf.ball_radius_exponent(q[1]) == 6


def test_tfidf_tape_shape():
    enc = TfidfTrigramTape(4).fit(["free money now", "see you at noon"])
    T = enc.transform(["free money", "hi"])
    assert T.shape == (2, 12)
    assert T[1, 3:].sum() == 0  # "hi" has no trigram -> padding only
