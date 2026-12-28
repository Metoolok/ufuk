from math import nan

from ufuk.tracker import Tracker


def sail(tracker, mmsi=1, start=0, count=30, x0=0.0):
    """Doğuya 10 m/s giden gemi, her 10 saniyede bir mesaj."""
    for i in range(start, start + count):
        tracker.feed(mmsi, i * 10, x0 + i * 100, 0.0, 10.0, 0.0, "Cargo")


def kinds(tracker):
    return [event[2] for event in tracker.events]


def test_normal_ship_raises_no_event():
    tracker = Tracker()
    sail(tracker)
    assert kinds(tracker) == []


def test_single_bad_message_is_rejected():
    tracker = Tracker()
    sail(tracker, count=30)
    assert not tracker.feed(1, 300, 90_000.0, 0.0, 10.0, 0.0, "Cargo")
    sail(tracker, start=31, count=10)
    assert kinds(tracker) == ["sıçrama"]
    assert abs(tracker.tracks[1].kf.x[0] - 4000) < 50


def test_ship_that_stays_at_new_place_is_followed():
    tracker = Tracker()
    sail(tracker, count=30)
    sail(tracker, start=30, count=10, x0=90_000.0)
    assert kinds(tracker) == ["sıçrama", "sıçrama", "yer değişti"]
    assert tracker.tracks[1].kf.x[0] > 90_000


def test_ships_do_not_mix():
    tracker = Tracker()
    sail(tracker, mmsi=1)
    sail(tracker, mmsi=2, x0=50_000.0)
    assert len(tracker.tracks) == 2 and kinds(tracker) == []


def test_message_without_speed_still_works():
    tracker = Tracker()
    for i in range(30):
        tracker.feed(1, i * 10, i * 100.0, 0.0, nan, nan, "Undefined")
    assert kinds(tracker) == []
    assert abs(tracker.tracks[1].kf.x[2] - 10) < 1


def test_old_message_is_ignored():
    tracker = Tracker()
    sail(tracker, count=30)
    assert not tracker.feed(1, 100, 1000.0, 0.0, 10.0, 0.0, "Cargo")
