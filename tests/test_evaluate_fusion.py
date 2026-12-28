import numpy as np

from ufuk.evaluate_fusion import calibration_error, match_probability

SPREAD = np.eye(2) * 100.0**2


def test_lonely_close_match_is_almost_certain():
    p = match_probability(
        np.array([50.0, 0.0]), 0, np.array([[0.0, 0.0]]), np.array([SPREAD]), 1e-10
    )
    assert p > 0.99


def test_two_equally_close_ships_share_the_probability():
    ships = np.array([[0.0, 0.0], [100.0, 0.0]])
    p = match_probability(np.array([50.0, 0.0]), 0, ships, np.array([SPREAD, SPREAD]), 1e-10)
    assert abs(p - 0.5) < 0.01


def test_perfectly_honest_probabilities_have_small_error():
    rng = np.random.default_rng(0)
    said = rng.random(20_000)
    error, _ = calibration_error(said, rng.random(20_000) < said)
    assert error < 0.02


def test_overconfident_probabilities_have_large_error():
    error, _ = calibration_error(np.full(100, 0.99), np.arange(100) < 50)
    assert abs(error - 0.49) < 0.01
