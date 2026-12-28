import numpy as np

from ufuk.behaviour import SPOILS, STEPS, features, spoil
from ufuk.train_behaviour import auc, simple, window_score


def straight():
    """10 m/s ile doğuya giden, bir mesajı eksik gemi."""
    t = 120.0 * np.arange(STEPS)
    raw = np.column_stack([t, 10 * t, 0 * t, np.full(STEPS, 10.0), 0 * t])
    raw[20] = np.nan
    return raw


def test_features_of_a_straight_track():
    x, here = features(straight()[None])
    assert here.sum() == STEPS - 1
    assert np.allclose(x[0][here[0], 0], 10 / 5.14444, atol=1e-4)
    assert np.allclose(x[0][here[0], 1:4], 0, atol=1e-6)
    assert np.allclose(x[0][here[0], 4], 10 / 5.14444, atol=1e-4)


def test_every_spoil_changes_the_score():
    rng = np.random.default_rng(0)
    quiet = window_score(simple(*features(straight()[None])), np.ones(5))
    for kind in SPOILS:
        loud = window_score(simple(*features(spoil(straight(), kind, rng)[None])), np.ones(5))
        assert loud > quiet + 0.05, kind


def test_retraced_positions_agree_with_speed():
    spoiled = spoil(straight(), "zikzak", np.random.default_rng(1))
    x, here = features(spoiled[None])
    assert (x[0][here[0], 4] <= x[0][here[0], 0] + 1e-4).all()


def test_auc():
    assert auc(np.array([1, 2, 3]), np.array([4, 5])) == 1
    assert auc(np.array([1, 1]), np.array([1, 1])) == 0.5
