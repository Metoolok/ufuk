import numpy as np
import polars as pl

from ufuk.fusion import Geometry, assign, expected, merge_close
from ufuk.tracker import Track

SMALL = np.eye(2) * 100.0**2


class FlatGeometry(Geometry):
    """Satır kuzeye, sütun doğuya giden, 10 m pikselli düz bir kare."""

    def __init__(self):
        super().__init__(None, 1000, 1000)

    def xy(self, rows, cols):
        return np.column_stack([np.multiply(cols, 10.0), np.multiply(rows, 10.0)])

    def rowcol(self, x, y):
        return y / 10, x / 10


def test_ship_moving_away_appears_behind():
    track = Track(0, [5000.0, 5000.0, 8.0, 0.0])
    position, *_ = expected(track, FlatGeometry(), start=0)
    assert -800 < position[1] - 5000 < -300


def test_ship_moving_along_track_does_not_shift():
    track = Track(0, [5000.0, 5000.0, 0.0, 8.0])
    position, *_ = expected(track, FlatGeometry(), start=0)
    assert abs(position[1] - 5000 - 8 * 12.5) < 5


def test_all_pairs_are_considered_together():
    ships = np.array([[0.0, 0.0], [200.0, 0.0]])
    radar = np.array([[150.0, 0.0], [350.0, 0.0]])
    pairs = assign(ships, np.array([SMALL, SMALL]), radar)
    assert {t: s for t, (s, _) in pairs.items()} == {0: 0, 1: 1}


def test_far_target_stays_unmatched():
    assert assign(np.array([[0.0, 0.0]]), np.array([SMALL]), np.array([[2000.0, 0.0]])) == {}


def test_silent_ship_can_match_further_away():
    spread = np.array([np.eye(2) * 1500.0**2])
    assert 0 in assign(np.array([[0.0, 0.0]]), spread, np.array([[2000.0, 0.0]]))


def test_boxes_on_same_object_are_merged():
    table = pl.DataFrame(
        {"x": [0.0, 100.0, 5000.0], "y": [0.0, 0.0, 0.0], "score": [0.3, 0.9, 0.5]}
    )
    assert sorted(merge_close(table)["score"].to_list()) == [0.5, 0.9]
