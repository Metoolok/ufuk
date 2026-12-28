import numpy as np
import polars as pl

from ufuk.detect_scene import MARGIN, TILE, nearest, tiles, to_model_image


def test_every_pixel_has_exactly_one_owner():
    owners = np.zeros((1000, 1500), dtype=int)
    for top, left in tiles(*owners.shape):
        owners[top + MARGIN : top + TILE - MARGIN, left + MARGIN : left + TILE - MARGIN] += 1
    assert (owners == 1).all()


def test_sea_becomes_dark_and_ship_bright():
    values = np.full((64, 64), 50.0)
    values[30:34, 30:40] = 900
    image = to_model_image(values)
    assert image[0, 0, 0] < 40 and image[31, 35, 0] == 255


def test_nearest_distance_is_in_meters():
    a = pl.DataFrame({"row": [0.0], "col": [0.0]})
    b = pl.DataFrame({"row": [30.0, 500.0], "col": [40.0, 500.0]})
    assert nearest(a, b).tolist() == [500.0]
    assert nearest(a, b.clear()).tolist() == [np.inf]
