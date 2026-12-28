import sys

import numpy as np
import polars as pl

from ufuk.config import clean_parquet
from ufuk.geo import to_velocity, to_xy
from ufuk.kalman import Kalman

GAPS = [5, 15, 30]
HISTORY = 600
Q_VALUES = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]


def load(day):
    return (
        pl.scan_parquet(clean_parquet(day))
        .filter(
            pl.col("lat").is_between(53, 60),
            pl.col("lon").is_between(3, 18),
            pl.col("sog").is_not_null(),
            pl.col("cog").is_not_null(),
        )
        .select("mmsi", pl.col("ts").dt.epoch("s").alias("t"), "lat", "lon", "sog", "cog")
        .collect()
    )


def pick_window(ship, rng):
    """Seyir hâlindeki bir an seçer: öncesi filtreye, sonrası gerçek cevaba gider."""
    t, lat, lon, sog, cog = ship
    moving = (sog > 3) & (t >= t[0] + HISTORY) & (t <= t[-1] - max(GAPS) * 60)
    choices = np.flatnonzero(moving)
    if len(choices) == 0:
        return None

    cut = rng.choice(choices)
    first = np.searchsorted(t, t[cut] - HISTORY)
    if cut - first < 20:
        return None

    answers = []
    for gap in GAPS:
        target = t[cut] + gap * 60
        i = np.searchsorted(t, target)
        if i == len(t) or t[i] - target > 60:
            return None
        answers.append(i)

    use = np.r_[first : cut + 1, answers]
    x, y = to_xy(lat[use], lon[use])
    vx, vy = to_velocity(lat[use], lon[use], sog[use], cog[use])
    rows = np.column_stack([t[use], x, y, vx, vy])
    return rows[: -len(GAPS)], rows[-len(GAPS) :]


def collect_windows(df, rng):
    windows = []
    for ship in df.partition_by("mmsi", maintain_order=True, include_key=False):
        window = pick_window(ship.to_numpy().T, rng)
        if window is not None:
            windows.append(window)
    return windows


def run(window, q):
    """Her sessizlik süresi için: Kalman hatası, düz gitme hatası, %95 yarıçap."""
    history, answers = window
    kf = Kalman(history[0, 1:], q=q)
    now = history[0, 0]
    for row in history[1:]:
        kf.predict(row[0] - now)
        kf.update(row[1:])
        now = row[0]

    last = history[-1]
    result = []
    for row in answers:
        kf.predict(row[0] - now)
        now = row[0]
        straight = last[1:3] + last[3:5] * (now - last[0])
        result.append(
            [np.hypot(*(kf.x[:2] - row[1:3])), np.hypot(*(straight - row[1:3])), kf.radius95()]
        )
    return result


def score(windows, q):
    return np.array([run(w, q) for w in windows])


def main(day):
    rng = np.random.default_rng(42)
    windows = collect_windows(load(day), rng)
    rng.shuffle(windows)
    half = len(windows) // 2
    tune, test = windows[:half], windows[half:]
    print(f"Ayar gemisi: {len(tune)}, test gemisi: {len(test)}\n")

    print("Daire içinde kalma oranı (hedef %95)")
    print("     q  " + "".join(f"{g:>8} dk" for g in GAPS))
    coverage = {}
    for q in Q_VALUES:
        r = score(tune, q)
        coverage[q] = 100 * (r[:, :, 0] < r[:, :, 2]).mean(axis=0)
        print(f"{q:>8}" + "".join(f"{c:>10.1f}%" for c in coverage[q]))

    best = min(Q_VALUES, key=lambda q: abs(coverage[q] - 95).mean())
    r = score(test, best)
    print(f"\nSeçilen q = {best}. Hiç görülmemiş test gemilerinde:")
    print("sessizlik   Kalman   düz gitme   %95 yarıçap   daire içinde")
    for i, gap in enumerate(GAPS):
        kalman, straight, radius = np.median(r[:, i], axis=0)
        inside = 100 * (r[:, i, 0] < r[:, i, 2]).mean()
        print(f"{gap:>5} dk {kalman:>8.0f} m {straight:>9.0f} m {radius:>11.0f} m {inside:>12.1f}%")


if __name__ == "__main__":
    main(sys.argv[1])
