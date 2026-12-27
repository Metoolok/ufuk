from datetime import datetime, timedelta

import numpy as np
import pytest
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
)
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.state import GaussianState
from stonesoup.updater.kalman import KalmanUpdater

from ufuk.kalman import Kalman

ORDER = [0, 2, 1, 3]


@pytest.mark.parametrize("q", [0.004, 0.02])
def test_our_filter_matches_stone_soup(q):
    rng = np.random.default_rng(7)
    start = datetime(2025, 2, 10)
    ours = Kalman([0, 0, 6, 2], q=q)

    motion = CombinedLinearGaussianTransitionModel([ConstantVelocity(q), ConstantVelocity(q)])
    sensor = LinearGaussian(ndim_state=4, mapping=ORDER, noise_covar=ours.R)
    predictor, updater = KalmanPredictor(motion), KalmanUpdater(sensor)
    theirs = GaussianState(ours.x[ORDER], ours.P[np.ix_(ORDER, ORDER)], timestamp=start)

    seconds = 0
    for dt in [2, 10, 7, 180, 10, 1800, 5, 10]:
        seconds += dt
        z = np.array([6 * seconds, 2 * seconds, 6, 2]) + rng.normal(0, [10, 10, 0.3, 0.3])

        ours.predict(dt)
        ours.update(z)

        now = start + timedelta(seconds=seconds)
        prediction = predictor.predict(theirs, timestamp=now)
        message = Detection(z, timestamp=now, measurement_model=sensor)
        theirs = updater.update(SingleHypothesis(prediction, message))

        assert np.allclose(ours.x[ORDER], np.ravel(theirs.state_vector), atol=1e-6)
        assert np.allclose(ours.P[np.ix_(ORDER, ORDER)], theirs.covar, rtol=1e-6, atol=1e-6)
        