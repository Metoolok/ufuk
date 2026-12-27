"""Kayıtlı AIS verisini canlıymış gibi oynatır ve her an için harita tablosunu çıkarır."""

import math

import numpy as np

from ufuk.geo import KNOT, _map, _to_map
from ufuk.tracker import Tracker

NORMAL, SILENT, JUMPED = 0, 1, 2
SILENT_AFTER = 10 * 60
SILENT_LIMIT = 30 * 60
PARKED_LIMIT = 60 * 60
MOVING = 1.0 * KNOT


class Replay:
    def __init__(self, messages, start, warmup=600):
        self.messages = messages
        self.start = start
        self.warmup = warmup
        self.speed = 10
        self.reset()

    def reset(self):
        self.tracker = Tracker()
        self.jumped = {}
        self.next = 0
        self.now = self.start
        self.advance(self.warmup)

    @property
    def finished(self):
        return self.next >= len(self.messages)

    def advance(self, seconds):
        """Saati ilerletir, o ana kadar gelmiş mesajları takip motoruna verir."""
        self.now += seconds
        seen = len(self.tracker.events)
        while not self.finished and self.messages[self.next][1] <= self.now:
            self.tracker.feed(*self.messages[self.next])
            self.next += 1

        jumps = [e for e in self.tracker.events[seen:] if e[2] in ("sıçrama", "yer değişti")]
        for t, mmsi, _, _ in jumps:
            self.jumped[mmsi] = t
        return jumps

    def ships(self):
        """Her gemi: [mmsi, boylam, enlem, knot, yön, %95 yarıçap, sessizlik, durum]"""
        rows = []
        for mmsi, track in self.tracker.tracks.items():
            silence = self.now - track.t
            x, y, vx, vy = track.kf.x.tolist()
            speed = math.hypot(vx, vy)
            moving = speed > MOVING
            if silence > (SILENT_LIMIT if moving else PARKED_LIMIT):
                continue

            P, q = track.kf.P, track.kf.q
            spread = P[0, 0] + 2 * silence * P[0, 2] + silence**2 * P[2, 2] + q * silence**3 / 3
            radius = math.sqrt(5.991 * spread)

            if self.now - self.jumped.get(mmsi, -math.inf) < SILENT_AFTER:
                status = JUMPED
            elif moving and silence > SILENT_AFTER:
                status = SILENT
            else:
                status = NORMAL
            rows.append((mmsi, x + vx * silence, y + vy * silence, vx, vy, radius, silence, status))

        if not rows:
            return []
        mmsi, x, y, vx, vy, radius, silence, status = zip(*rows, strict=True)
        lon, lat = _to_map.transform(np.array(x), np.array(y), direction="INVERSE")
        tilt = _map.get_factors(lon, lat).meridian_convergence
        knots = np.hypot(vx, vy) / KNOT
        course = (np.degrees(np.arctan2(vx, vy)) + tilt) % 360
        return [
            list(row)
            for row in zip(
                mmsi,
                np.round(lon, 5).tolist(),
                np.round(lat, 5).tolist(),
                np.round(knots, 1).tolist(),
                np.round(course).astype(int).tolist(),
                [round(r) for r in radius],
                silence,
                status,
                strict=True,
            )
        ]
