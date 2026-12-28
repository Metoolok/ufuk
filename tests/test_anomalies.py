from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ufuk import anomalies
from ufuk.anomalies import find, runs, score
from ufuk.habits import Coast, build

DAY = "2025-02-10"
MIDNIGHT = datetime(2025, 2, 10)


def ship(mmsi, minutes, lat, lon, sog, kind="Cargo", name="A"):
    n = len(minutes)
    fill = lambda v: list(np.broadcast_to(v, n))  # noqa: E731
    return pl.DataFrame(
        {
            "ts": [MIDNIGHT + timedelta(minutes=float(m)) for m in minutes],
            "mmsi": [mmsi] * n,
            "kind": ["Class A"] * n,
            "lat": fill(np.asarray(lat, float)),
            "lon": fill(np.asarray(lon, float)),
            "sog": fill(np.asarray(sog, float)),
            "ship_type": [kind] * n,
            "name": fill(np.asarray(name)),
        }
    ).with_columns(pl.col("name").cast(pl.String), pl.col("ts").cast(pl.Datetime("us")))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Doğuya giden 12 gemilik bir trafik hattı: burası iyi duyulan bir yer."""
    path = tmp_path / "day.parquet"
    monkeypatch.setattr(anomalies, "clean_parquet", lambda day: path)
    monkeypatch.setattr("ufuk.habits.clean_parquet", lambda day: path)
    minutes = np.arange(0, 1200, 2)
    line = [ship(210_000_000 + i, minutes, 56.6, 4 + minutes * 0.003, 6) for i in range(12)]
    pl.concat(line).write_parquet(path)
    habits, coast = build([DAY]), Coast()

    def run(*ships):
        pl.concat([*line, *ships]).write_parquet(path)
        return find(DAY, habits, coast)

    return run


def test_normal_traffic_is_quiet(world):
    assert world().is_empty()


def test_silence_where_ais_is_good(world):
    minutes = np.r_[np.arange(0, 300, 2), np.arange(360, 600, 2)]
    events = world(ship(1, minutes, 56.6, 4 + minutes * 0.003, 6))
    assert events.select("mmsi", "kind", "value").rows() == [(1, "sessizlik", 62.0)]


def test_silence_where_ais_is_bad_is_not_blamed(world):
    minutes = np.r_[np.arange(0, 300, 2), np.arange(360, 600, 2)]
    assert world(ship(1, minutes, 57.4, 4 + minutes * 0.003, 6)).is_empty()


def test_jump_and_return(world):
    lon = np.full(100, 5.0)
    lon[50] = 9.0
    events = world(ship(1, np.arange(100), 56.6, lon, 6))
    assert events["kind"].to_list() == ["hatalı mesaj"]
    assert "2 sıçrama" in events["reason"][0]


def test_long_wrong_position(world):
    lon = np.full(200, 5.0)
    lon[50:90] = 9.0
    events = world(ship(1, np.arange(200), 56.6, lon, 6))
    assert events.select("kind", "value").rows() == [("konum kayması", 30.0)]


def test_short_shift_weighs_less(world):
    lon = np.full(200, 5.0)
    lon[50:90] = 5.2
    (value,) = world(ship(1, np.arange(200), 56.6, lon, 6))["value"]
    assert 6 < value < 9


def test_ship_that_went_into_port_is_not_silent(world, monkeypatch):
    minutes = np.r_[np.arange(0, 300, 2), np.arange(900, 1000, 2)]
    lon = np.where(minutes < 300, 6.0 + minutes * 0.003, 6.94)
    track = ship(1, minutes, 56.6, lon, 6)
    monkeypatch.setattr(Coast, "km", lambda self, lat, lon: np.zeros(len(lat)))
    assert world(track).is_empty()


def test_ship_that_came_back_weighs_less(world):
    minutes = np.r_[np.arange(0, 300, 2), np.arange(900, 1000, 2)]
    lon = np.where(minutes < 300, 6.0 + minutes * 0.003, 6.94)
    (event,) = world(ship(1, minutes, 56.6, lon, 6)).to_dicts()
    assert event["value"] == 24 and "bilinmiyor" in event["reason"]


def test_same_number_in_two_places(world):
    lon = np.where(np.arange(200) % 2, 5.0, 9.0)
    events = world(ship(1, np.arange(200), 56.6, lon, 6))
    assert events["kind"].to_list() == ["çift konum"]


def test_meeting_offshore(world):
    minutes = np.arange(0, 90)
    pair = [
        ship(1, minutes, 56.0, 5.0, 0.3, "Tanker"),
        ship(2, minutes, 56.001, 5.0, 0.3, "Tanker"),
    ]
    events = world(*pair)
    assert set(events["kind"]) == {"buluşma"}
    assert events["other"].to_list() == [2, 1]
    assert world(pair[0], ship(3, minutes, 56.001, 5.0, 0.3, "Tug")).is_empty()


def test_drifting_and_names(world):
    drift = ship(1, np.arange(0, 200), 56.0, 5.0, 0.8, "Tanker")
    names = ship(2, np.arange(0, 100), 56.6, 5.0, 6, name=np.array(["X1"] * 50 + ["X2"] * 50))
    assert set(world(drift, names)["kind"]) == {"oyalanma", "çift isim"}


def test_runs_and_score():
    assert runs(np.array([1, 2, 3, 30, 31]), 5) == [(1, 3), (30, 31)]
    events = pl.DataFrame(
        {
            "mmsi": [1, 1, 2],
            "kind": ["konum kayması"] + ["çift isim"] * 2,
            "value": [500.0, 1, 1],
        }
    )
    assert [round(p) for p in score(events)["puan"]] == [76, 40]
