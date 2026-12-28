from ufuk.fusion import newcomers, seen_later
from ufuk.radar_layer import reason
from ufuk.scenes import scene_day


def test_day_comes_from_the_scene_name():
    assert scene_day("9C34") == "2025-02-10"
    assert scene_day("6112") == "2025-02-07"


def test_ship_that_speaks_later_is_named():
    messages = [
        (1, 50, 0, 0, 0, 0, ""),  # çekimden önce konuşuyor
        (2, 700, 6000, 100, 10, 0, ""),  # 10 dakika sonra, geriye gidince noktanın yanında
        (3, 700, 90000, 0, 0, 0, ""),
    ]
    first = newcomers(messages, tracks={1: None}, start=100)
    assert set(first) == {2, 3}
    assert seen_later(first, (0, 0)) == (2, 10)
    assert seen_later(first, (30000, 0)) == (None, None)


def test_reasons_do_not_accuse():
    row = {"sonuç": "belirsiz", "duyulan": 2, "duyma": 0.9, "uzaklık_m": 900.0}
    assert "iyi duyulmuyor" in reason(row)
    assert "sönük" in reason(row | {"duyulan": 30})
    assert "iyi duyuluyor" in reason(row | {"sonuç": "karanlık aday"})
