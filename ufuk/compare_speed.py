"""Aynı günü Python ve C++ takip motoruna verir: sonuç aynı mı, hız kaç kat?"""

import sys
import time

import numpy as np

from ufuk._tracker import Tracker as FastTracker
from ufuk.groups import q_of
from ufuk.track_day import load_messages
from ufuk.tracker import Tracker

KINDS = ["harita dışı", "sıçrama", "yer değişti", "uzun sessizlik"]


def columns(messages):
    """Mesaj listesini C++'ın beklediği sütunlara çevirir."""
    mmsi, t, x, y, vx, vy, kinds = zip(*messages, strict=True)
    q = {kind: q_of(kind) for kind in set(kinds)}
    whole = [np.array(part, dtype=np.int64) for part in (mmsi, t)]
    real = [np.array(part, dtype=float) for part in (x, y, vx, vy, [q[k] for k in kinds])]
    return whole + real


def differences(slow, fast):
    """Olaylar birebir aynı mı, konumlar ve belirsizlikler en fazla ne kadar farklı?"""
    named = [(t, mmsi, KINDS[kind], far) for t, mmsi, kind, far in fast.events]
    same = len(named) == len(slow.events) and all(
        a[:3] == b[:3] and abs(a[3] - b[3]) < 1e-3 for a, b in zip(named, slow.events, strict=True)
    )
    states = fast.states()
    if states.keys() != slow.tracks.keys():
        return same, np.inf, np.inf
    place = spread = 0.0
    for mmsi, track in slow.tracks.items():
        t, x, y, _, _, a, _, _ = states[mmsi]
        if t != track.t:
            return same, np.inf, np.inf
        place = max(place, np.hypot(x - track.kf.x[0], y - track.kf.x[1]))
        spread = max(spread, abs(np.sqrt(a) - np.sqrt(track.kf.P[0, 0])))
    return same, place, spread


def main(day, first_hour=0, last_hour=24):
    messages = list(load_messages(day, first_hour, last_hour))
    print(f"{day}, saat {first_hour}-{last_hour}: {len(messages):,} mesaj")

    slow = Tracker()
    start = time.perf_counter()
    accepted = sum(slow.feed(*message) for message in messages)
    python = time.perf_counter() - start

    data = columns(messages)
    seconds = []
    for _ in range(3):
        fast = FastTracker()
        start = time.perf_counter()
        fast_accepted = fast.feed_many(*data)
        seconds.append(time.perf_counter() - start)
    cpp = min(seconds)

    print(f"  Python : {python:>8.2f} sn, {len(messages) / python:>12,.0f} mesaj/sn")
    print(f"  C++    : {cpp:>8.2f} sn, {len(messages) / cpp:>12,.0f} mesaj/sn")
    print(f"  C++ {python / cpp:,.0f} kat hızlı (mesajları sütunlara çevirme süresi hariç)")

    same, place, spread = differences(slow, fast)
    print(f"\n  Kabul edilen mesaj aynı : {'evet' if accepted == fast_accepted else 'HAYIR'}")
    print(f"  Olaylar aynı            : {'evet' if same else 'HAYIR'} ({len(slow.events):,} olay)")
    print(f"  En büyük konum farkı    : {1000 * place:.4f} mm")
    print(f"  En büyük sigma farkı    : {1000 * spread:.4f} mm")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
