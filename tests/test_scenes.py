import numpy as np

from ufuk.scenes import SCENES, inside, scene_time


def test_inside_checks_every_side():
    square = [(0, 0), (2, 0), (2, 2), (0, 2)]
    lon, lat = np.array([1, 3, -1, 1, 1]), np.array([1, 1, 1, 3, -1])
    assert inside(lon, lat, square).tolist() == [True, False, False, False, False]


def test_every_scene_contains_its_own_center():
    for corners in SCENES.values():
        lon, lat = np.mean(corners, axis=0)
        assert inside(np.array([lon]), np.array([lat]), corners).all()


def test_scene_time_comes_from_its_name():
    assert f"{scene_time(next(iter(SCENES))):%Y-%m-%d %H:%M:%S}" == "2025-02-10 17:17:41"
