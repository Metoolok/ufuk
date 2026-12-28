from datetime import datetime

import polars as pl

from ufuk.clean import clean

NOON = datetime(2025, 2, 10, 12, 0, 0)
GOOD = {
    "ts": NOON,
    "mmsi": 219_000_001,
    "kind": "Class A",
    "lat": 56.0,
    "lon": 11.0,
    "sog": 10.0,
    "cog": 90.0,
    "heading": 91.0,
}


def run(*changes: dict) -> pl.DataFrame:
    """Her değişiklik için sağlam satırın bir kopyasını bozar, sonra temizler."""
    return clean(pl.DataFrame([GOOD | c for c in changes], infer_schema_length=None))


def test_good_row_survives():
    assert run({}).height == 1


def test_base_station_is_removed():
    assert run({"kind": "Base Station", "mmsi": 2_190_064}).height == 0


def test_position_91_is_removed():
    assert run({"lat": 91.0}).height == 0


def test_repeat_keeps_row_with_speed():
    df = run({"sog": None}, {"sog": 10.0})
    assert df["sog"].to_list() == [10.0]


def test_same_second_different_ships_both_stay():
    assert run({}, {"mmsi": 219_000_002}).height == 2


def test_heading_511_becomes_empty_but_row_stays():
    df = run({"heading": 511.0})
    assert df["heading"].to_list() == [None]


def test_output_is_sorted_by_time():
    later = NOON.replace(minute=5)
    assert run({"ts": later}, {})["ts"].to_list() == [NOON, later]
