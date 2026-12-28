"""AIS'i açık gemilerin sinyalini bilerek siler, füzyonun ne yaptığını ölçer."""

import sys
from datetime import UTC

import numpy as np
import polars as pl
import rasterio
from rasterio.transform import GCPTransformer

from ufuk.config import SCENE_DIR
from ufuk.fusion import (
    LOOKBACK,
    SCENE_SECONDS,
    Geometry,
    assign,
    expected,
    hearing,
    load_targets,
)
from ufuk.look_scene import find_scene
from ufuk.moving_targets import BRIGHT
from ufuk.scenes import scene_day, scene_time
from ufuk.track_day import load_messages
from ufuk.tracker import Tracker

CUTS = [5, 15, 30, 45]  # dakika
TRIALS = 300
SHARE = 0.3  # her denemede gemilerin bu kadarı susturulur
SEA_AREA = 250e3 * 165e3  # karenin yaklaşık alanı (m2)


def track(messages, until):
    tracker = Tracker()
    for message in messages:
        if message[1] <= until:
            tracker.feed(*message)
    return tracker.tracks


def match_probability(point, ship, positions, spreads, unknown):
    """Bu leke gerçekten bu gemi mi? Diğer gemileri ve kimliği bilinmeyenleri de hesaba katar."""
    gap = point - positions
    d2 = np.einsum("ni,nij,nj->n", gap, np.linalg.inv(spreads), gap)
    density = np.exp(-d2 / 2) / (2 * np.pi * np.sqrt(np.linalg.det(spreads)))
    return density[ship] / (density.sum() + unknown)


def calibration_error(probability, correct, bins=5):
    """ECE: söylenen olasılık ile gerçekleşen oran arasındaki ortalama fark."""
    probability, correct = np.asarray(probability), np.asarray(correct, dtype=float)
    order = np.array_split(np.argsort(probability), bins)
    rows = [(probability[i].mean(), correct[i].mean(), len(i)) for i in order if len(i)]
    return sum(abs(p - c) * n for p, c, n in rows) / len(probability), rows


def share(names, *wanted):
    return 100 * np.isin(names, wanted).mean() if len(names) else float("nan")


def main(code, day=None):
    day = day or scene_day(code)
    rng = np.random.default_rng(42)
    name, path = find_scene(code)
    start = scene_time(name).replace(tzinfo=UTC).timestamp()
    end = start + SCENE_SECONDS
    targets = load_targets(code)
    points = targets.select("x", "y").to_numpy()
    ships_near, heard = hearing(day, targets)
    good = (np.array(ships_near) >= 5) & (np.array(heard) >= 0.8)

    with rasterio.open(path) as radar, GCPTransformer(radar.gcps[0], tps=True) as transform:
        geometry = Geometry(transform, radar.height, radar.width)
        corners = geometry.xy([0, 0, radar.height, radar.height], [0, radar.width] * 2)
        west, south = corners.min(axis=0) - 20_000
        east, north = corners.max(axis=0) + 20_000
        hour = scene_time(name).hour
        messages = [
            m
            for m in load_messages(day, hour - 1, hour + 1)
            if west < m[2] < east and south < m[3] < north and end - LOOKBACK <= m[1] <= end
        ]
        tracks = track(messages, end)
        guesses = {m: expected(t, geometry, start) for m, t in tracks.items()}
        guesses = {
            m: g for m, g in guesses.items() if 0 <= g[2] < radar.height and 0 <= g[3] < radar.width
        }
        mmsis = list(guesses)
        positions = np.array([guesses[m][0] for m in mmsis])
        spreads = np.array([guesses[m][1] for m in mmsis])

        pairs = assign(positions, spreads, points)
        truth = {t: s for t, (s, _) in pairs.items() if start - tracks[mmsis[s]].t < 120}
        unknown = max(targets.height - len(pairs), 1) / SEA_AREA

        cut = {}
        known = {mmsis[s] for s in truth.values()}
        own = [m for m in messages if m[0] in known]
        for minutes in CUTS:
            old = track(own, start - minutes * 60)
            for t, s in truth.items():
                if mmsis[s] in old:
                    position, spread, *_ = expected(old[mmsis[s]], geometry, start)
                    cut[minutes, t] = position, spread

    print(f"Cevabı bilinen gemi: {len(truth)} (son 2 dakikada mesaj atmış ve eşleşmiş)")
    spots = np.array(list(truth))
    print(f"Bunların {good[spots].sum()} tanesi AIS'in iyi duyulduğu yerde\n")

    def verdict(t, result, right):
        if t in result:
            return "doğru gemi" if result[t][0] == right else "yanlış gemi"
        return "karanlık aday" if good[t] and targets["now"][t] >= BRIGHT else "belirsiz"

    removed, kept, removed_good = [], [], []
    for _ in range(TRIALS):
        gone = [t for t in truth if rng.random() < SHARE]
        stay = np.ones(len(mmsis), dtype=bool)
        stay[[truth[t] for t in gone]] = False
        index = np.flatnonzero(stay)
        result = {
            t: (index[s], d) for t, (s, d) in assign(positions[stay], spreads[stay], points).items()
        }
        for t, s in truth.items():
            answer = verdict(t, result, s)
            (removed if t in gone else kept).append(answer)
            if t in gone and good[t]:
                removed_good.append(answer)

    dark_right = np.isin(removed, "karanlık aday").sum()
    dark_wrong = np.isin(kept, "karanlık aday").sum()
    print(f"A) AIS'i tamamen silinen gemiler ({TRIALS} deneme, her seferinde yaklaşık %30'u)")
    print(f"   karanlık aday dedi      : %{share(removed, 'karanlık aday'):.1f}")
    print(f"   belirsiz dedi           : %{share(removed, 'belirsiz'):.1f}")
    print(f"   yanlış gemiyle eşledi   : %{share(removed, 'yanlış gemi', 'doğru gemi'):.1f}")
    print(f"   Recall, kapsama iyiyken : %{share(removed_good, 'karanlık aday'):.1f}")
    print(f"   Precision               : %{100 * dark_right / max(dark_right + dark_wrong, 1):.1f}")
    print(f"   Silinmeyenler doğru     : %{share(kept, 'doğru gemi'):.1f}\n")

    print("B) Sinyali çekimden önce kesilen gemiler (teker teker)")
    print("   kesinti   doğru gemi   yanlış gemi   karanlık aday   belirsiz")
    probability, correct, mixed = [], [], set()
    for minutes in CUTS:
        answers = []
        for t, s in truth.items():
            if (minutes, t) not in cut:
                continue
            p, c = positions.copy(), spreads.copy()
            p[s], c[s] = cut[minutes, t]
            result = assign(p, c, points)
            answers.append(verdict(t, result, s))
            if answers[-1] == "yanlış gemi":
                mixed.add((mmsis[s], mmsis[result[t][0]]))
            for target, (ship, _) in result.items():
                if ship == s or target == t:
                    probability.append(match_probability(points[target], ship, p, c, unknown))
                    correct.append(target == t and ship == s)
        cells = [share(answers, a) for a in ("doğru gemi", "yanlış gemi")]
        cells += [share(answers, a) for a in ("karanlık aday", "belirsiz")]
        print(
            f"   {minutes:>4} dk {cells[0]:>11.1f}% {cells[1]:>12.1f}%"
            f" {cells[2]:>14.1f}% {cells[3]:>9.1f}%   ({len(answers)} gemi)"
        )

    print(f"   karışan gemiler (doğrusu, sistemin dediği): {sorted(mixed)}")

    error, rows = calibration_error(probability, correct)
    print(f"\nC) Olasılık kalibrasyonu, ECE = {error:.3f} ({len(correct)} eşleşme)")
    for said, happened, count in rows:
        print(f"   ortalama %{100 * said:5.1f} dedi, %{100 * happened:5.1f} doğru çıktı ({count})")

    pl.DataFrame({"olasilik": probability, "dogru": correct}).write_parquet(
        SCENE_DIR / f"{code}-kalibrasyon.parquet"
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
