import numpy as np
import pytest

pytest.importorskip("ufuk._tracker", reason="C++ motoru derlenmemiş")

from ufuk._tracker import Tracker as FastTracker  # noqa: E402

from ufuk.compare_speed import columns, differences  # noqa: E402
from ufuk.tracker import Tracker  # noqa: E402


def traffic(seed):
    """Sıçrayan, susan, hızını yayınlamayan ve haritadan çıkan gemilerle karışık trafik."""
    rng = np.random.default_rng(seed)
    messages = []
    for mmsi in range(20):
        t, x, y = 0, rng.normal(0, 1e4), rng.normal(0, 1e4)
        vx, vy = rng.normal(0, 5, 2)
        for _ in range(300):
            step = int(rng.choice([0, 5, 10, 60, 4000], p=[0.05, 0.4, 0.4, 0.14, 0.01]))
            t, x, y = t + step, x + vx * step, y + vy * step
            place = [x + rng.normal(0, 10), y + rng.normal(0, 10)]
            if rng.random() < 0.02:
                place[0] += 50_000
            if rng.random() < 0.01:
                x += 80_000
            if rng.random() < 0.005:
                place[1] = np.inf
            speed = [np.nan, np.nan] if rng.random() < 0.2 else [vx, vy]
            messages.append((mmsi, t, *place, *speed, ["Cargo", "Fishing", None][mmsi % 3]))
    return sorted(messages, key=lambda m: m[1])


@pytest.mark.parametrize("seed", range(5))
def test_same_as_python(seed):
    messages = traffic(seed)
    slow, fast = Tracker(), FastTracker()
    accepted = sum(slow.feed(*message) for message in messages)
    assert fast.feed_many(*columns(messages)) == accepted
    assert {e[2] for e in slow.events} == {
        "harita dışı",
        "sıçrama",
        "yer değişti",
        "uzun sessizlik",
    }
    same, place, spread = differences(slow, fast)
    assert same and place < 1e-3 and spread < 1e-3


def test_wrong_lengths_are_refused():
    data = columns(traffic(0))
    data[3] = data[3][:-1]
    with pytest.raises(ValueError):
        FastTracker().feed_many(*data)
