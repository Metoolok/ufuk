import math

from ufuk.groups import q_of
from ufuk.kalman import Kalman

MAX_SPEED = 30.0  # m/s, yaklaşık 58 knot
MIN_JUMP = 500.0  # metre
CONFIRM = 3
MAX_SILENCE = 3600  # saniye


class Track:
    def __init__(self, t, z):
        self.t, self.x, self.y = t, z[0], z[1]
        self.rejected = 0
        if len(z) == 4:
            self.kf = Kalman(z)
        else:
            self.kf = Kalman([*z, 0, 0])
            self.kf.P[2, 2] = self.kf.P[3, 3] = 100

    def add(self, t, z, q):
        self.kf.q = q
        self.kf.predict(t - self.t)
        self.kf.update(z)
        self.t, self.x, self.y = t, z[0], z[1]
        self.rejected = 0


class Tracker:
    def __init__(self):
        self.tracks = {}
        self.events = []

    def feed(self, mmsi, t, x, y, vx, vy, ship_type):
        """Bir AIS mesajını işler. Mesaj filtreye girdiyse True döner."""
        if not (math.isfinite(x) and math.isfinite(y)):
            self.events.append((t, mmsi, "harita dışı", 0.0))
            return False

        z = [x, y] if math.isnan(vx) else [x, y, vx, vy]
        track = self.tracks.get(mmsi)
        if track is None:
            self.tracks[mmsi] = Track(t, z)
            return True

        dt = t - track.t
        if dt <= 0:
            return False

        distance = math.hypot(x - track.x, y - track.y)
        if distance > MIN_JUMP and distance / dt > MAX_SPEED:
            track.rejected += 1
            if track.rejected < CONFIRM:
                self.events.append((t, mmsi, "sıçrama", distance))
                return False
            self.events.append((t, mmsi, "yer değişti", distance))
            self.tracks[mmsi] = Track(t, z)
            return True

        if dt > MAX_SILENCE:
            self.events.append((t, mmsi, "uzun sessizlik", distance))
            self.tracks[mmsi] = Track(t, z)
            return True

        track.add(t, z, q_of(ship_type))
        return True
