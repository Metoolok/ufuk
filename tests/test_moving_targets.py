import polars as pl

from ufuk.moving_targets import join


def test_join_keeps_the_best_box_per_object():
    old = pl.DataFrame({"row": [100.0, 900.0], "col": [100.0, 900.0], "score": [0.4, 0.9]})
    new = pl.DataFrame({"row": [110.0, 500.0], "col": [100.0, 500.0], "score": [0.7, 0.5]})
    assert join([old, new])["score"].to_list() == [0.9, 0.7, 0.5]
