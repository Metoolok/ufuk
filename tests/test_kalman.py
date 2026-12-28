import numpy as np

from ufuk.kalman import Kalman


def test_predict_moves_ship_forward():
    kf = Kalman([0, 0, 10, 0])
    kf.predict(60)
    assert np.allclose(kf.x, [600, 0, 10, 0])


def test_silence_grows_uncertainty():
    kf = Kalman([0, 0, 10, 0])
    before = kf.radius95()
    kf.predict(300)
    assert kf.radius95() > before


def test_message_shrinks_uncertainty():
    kf = Kalman([0, 0, 10, 0])
    kf.predict(60)
    before = kf.radius95()
    kf.update([600, 0, 10, 0])
    assert kf.radius95() < before


def test_result_is_between_prediction_and_message():
    kf = Kalman([0, 0, 10, 0])
    kf.predict(60)
    kf.update([700, 0])
    assert 600 < kf.x[0] < 700


def test_two_short_steps_equal_one_long_step():
    one, two = Kalman([0, 0, 10, 5]), Kalman([0, 0, 10, 5])
    one.predict(60)
    two.predict(30)
    two.predict(30)
    assert np.allclose(one.x, two.x) and np.allclose(one.P, two.P)
