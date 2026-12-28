"""Bir günün olağan dışı olaylarını kurallarla bulur. Her olayın gerekçesi yanında yazar."""

import sys
import time

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from ufuk.config import CLEAN_DIR, clean_parquet
from ufuk.geo import to_xy
from ufuk.groups import SERVICE, group_of
from ufuk.habits import CELL, HABITS, IN_REGION, Coast

SILENCE = 20 * 60  # saniye
JUMP_KM, JUMP_KNOTS = 5, 60
FULL_JUMP_KM = 50  # daha kısa kaymalar orantılı olarak az puan alır
MEETING_METERS, MEETING_MINUTES = 300, 30
DRIFT_HOURS = 2
SLOW = 2.0  # knot
OFFSHORE = 10  # kıyıdan km
STEP = 5  # buluşmaya kaç dakikada bir bakılır

# Olay türü: (en fazla etkisi, bu değerde tam etki). Elle seçildi, öğrenilmedi.
WEIGHTS = {
    "sessizlik": (0.5, 120),  # dakika
    "çift konum": (0.7, 60),  # dakika
    "konum kayması": (0.6, 30),  # dakika
    "hatalı mesaj": (0.1, 1),
    "buluşma": (0.5, 120),  # dakika
    "oyalanma": (0.3, 480),  # dakika
    "çift isim": (0.4, 1),
}
COLUMNS = ["mmsi", "other", "kind", "start", "end", "lat", "lon", "value", "reason"]


def table(rows):
    kinds = [pl.Int64, pl.Int64, pl.String, pl.Datetime("us"), pl.Datetime("us")]
    kinds += [pl.Float64, pl.Float64, pl.Float64, pl.String]
    return pl.DataFrame(rows, schema=dict(zip(COLUMNS, kinds, strict=True)), orient="row")


def with_habits(df, habits):
    cells = df.with_columns(*CELL).join(habits, on=["cy", "cx"], how="left", maintain_order="left")
    return cells.with_columns(pl.col("hearing", "passing", "stopping").fill_null(0))


def steps(ships):
    """Ardışık mesajlar: önceki konum, geçen süre, gidilen yol, gereken hız."""
    x, y = to_xy(ships["lat"].to_numpy(), ships["lon"].to_numpy())
    before = [pl.col(c).shift().over("mmsi").alias(f"{c}0") for c in ("ts", "lat", "lon", "sog")]
    ships = ships.with_columns(pl.Series("x", x), pl.Series("y", y)).with_columns(*before)
    dx, dy = (pl.col(c).diff().over("mmsi") for c in ("x", "y"))
    return ships.with_columns(
        ((dx**2 + dy**2).sqrt() / 1000).alias("km"),
        (pl.col("ts") - pl.col("ts0")).dt.total_seconds().alias("gap"),
    ).with_columns((pl.col("km") / 1.852 / (pl.col("gap") / 3600)).alias("knots"))


def silences(moves, habits, coast):
    """Seyir hâlindeyken, iyi duyulan iki yer arasında susan gemi.

    Kıyıya yakınken susup neredeyse hiç yol almayan gemi limana girmiş sayılır.
    """
    gaps = moves.filter(
        pl.col("kind") == "Class A", pl.col("gap") >= SILENCE, pl.col("sog0") > 3, pl.col("km") > 2
    )
    shore = np.minimum(coast.km(gaps["lat0"], gaps["lon0"]), coast.km(gaps["lat"], gaps["lon"]))
    gaps = gaps.filter((pl.col("knots") >= SLOW) | pl.Series(shore > OFFSHORE))
    good = (pl.col("hearing") >= 0.95) & (pl.col("passing") >= 10)
    here = with_habits(gaps, habits).select(good).to_series()
    start = gaps.select(pl.col("lat0").alias("lat"), pl.col("lon0").alias("lon"))
    there = with_habits(start, habits).select(good).to_series()
    rows = []
    fields = ("mmsi", "ts0", "ts", "lat0", "lon0", "gap", "km", "knots", "sog0")
    for m, a, b, la, lo, gap, km, knots, before in (
        gaps.filter(here & there).select(fields).iter_rows()
    ):
        minutes = gap / 60
        text = f"{minutes:.0f} dk sustu, {km:.0f} km ötede yeniden duyuldu"
        # Yoluna devam ettiyse iki nokta arası hızı eskisine yakındır. Çok düşükse arada başka
        # yere gidip dönmüştür: liman ya da bizim duyamadığımız bir yer olabilir, az puan alır.
        straight = min(knots / before / 0.5, 1)
        if straight < 1:
            text += ", arada nereye gittiği bilinmiyor"
        value = min(minutes, WEIGHTS["sessizlik"][1]) * max(straight, 0.2)
        rows.append((m, None, "sessizlik", a, b, la, lo, value, text))
    return table(rows)


def places(track):
    """Mesajları, geminin gerçekten gidebileceği kollara ayırır. Her mesaja kol numarası verir.

    Birden fazla kola uyan mesaj, en son konuşan kola yazılır.
    """
    ends, arms = [], np.zeros(len(track), dtype=int)
    for i, (t, x, y) in enumerate(track):
        km = [np.hypot(x - x0, y - y0) / 1000 for _, x0, y0 in ends]
        reachable = [
            (ends[arm][0], arm)
            for arm, d in enumerate(km)
            if d <= JUMP_KM or d / 1.852 <= JUMP_KNOTS * (t - ends[arm][0]) / 3600
        ]
        arm = max(reachable)[1] if reachable else len(ends)
        ends[arm : arm + 1] = [(t, x, y)]
        arms[i] = arm
    return arms


def jumps(moves):
    """İmkânsız sıçramaları üçe ayırır: tek tük hatalı mesaj, konum kayması, aynı anda iki yer."""
    leap = (pl.col("km") > JUMP_KM) & (pl.col("knots") > JUMP_KNOTS)
    leapers = moves.filter(leap)["mmsi"].unique()
    rows = []
    for (mmsi,), ship in moves.filter(pl.col("mmsi").is_in(leapers.implode())).group_by("mmsi"):
        clock = ship["ts"].dt.epoch("s").to_numpy()
        arms = places(np.column_stack([clock, ship["x"].to_numpy(), ship["y"].to_numpy()]))
        sizes = np.bincount(arms)
        home = arms == sizes.argmax()
        km = ship.filter(leap)["km"].max()
        count = ship.filter(leap).height
        away = [np.flatnonzero(arms == a) for a in range(len(sizes)) if a != sizes.argmax()]
        spans = [(clock[part[-1]] - clock[part[0]]) / 60 if len(part) >= 10 else 0 for part in away]
        best = int(np.argmax(spans)) if spans else 0
        if not spans or spans[best] < 5:
            first = ship.filter(leap).row(0, named=True)
            text = f"{count} sıçrama, en uzağı {km:,.0f} km, tek tük hatalı mesaj gibi"
            rows.append(
                (mmsi, None, "hatalı mesaj", first["ts"], first["ts"])
                + (first["lat"], first["lon"], 1.0, text)
            )
            continue
        part, minutes = away[best], float(spans[best])
        begin, end = ship["ts"][int(part[0])], ship["ts"][int(part[-1])]
        between = home & (clock > clock[part[0]]) & (clock < clock[part[-1]])
        both = between.sum() >= 10
        kind = "çift konum" if both else "konum kayması"
        edge = np.flatnonzero(home & (clock <= clock[part[0]]))
        near = edge[-1] if len(edge) else np.flatnonzero(home)[0]
        spots = ship.select("x", "y").to_numpy()
        shift = np.hypot(*(spots[part[0]] - spots[near])) / 1000
        text = f"konumu bir anda {shift:,.0f} km kaydı, {minutes:.0f} dk öyle sürdü"
        if both:
            text = f"aynı numara {minutes:.0f} dk boyunca {shift:,.0f} km arayla iki yerdeydi"
        value = min(minutes, WEIGHTS[kind][1]) * min(shift / FULL_JUMP_KM, 1)
        spot = (ship["lat"][int(part[0])], ship["lon"][int(part[0])])
        rows.append((mmsi, None, kind, begin, end, *spot, float(value), text))
    return table(rows)


def slow_and_offshore(minutes, habits, coast):
    slow = minutes.filter(pl.col("sog") < SLOW)
    slow = with_habits(slow, habits).filter(pl.col("stopping") < 3)
    return slow.filter(pl.Series(coast.km(slow["lat"], slow["lon"]) > OFFSHORE))


def runs(minutes, longest_break):
    """Dakika listesini kesintisiz parçalara böler: (başlangıç, bitiş)."""
    minutes = np.sort(minutes)
    cuts = np.flatnonzero(np.diff(minutes) > longest_break) + 1
    return [(part[0], part[-1]) for part in np.split(minutes, cuts)]


def meetings(slow, types, midnight):
    """Açık denizde, demirleme yeri olmayan bir noktada yan yana duran iki gemi."""
    near = {}
    for (minute,), group in slow.filter(pl.col("minute") % STEP == 0).group_by("minute"):
        points = np.column_stack(to_xy(group["lat"].to_numpy(), group["lon"].to_numpy()))
        mmsi, lat, lon = (group[c].to_list() for c in ("mmsi", "lat", "lon"))
        for i, j in cKDTree(points).query_pairs(MEETING_METERS):
            pair = tuple(sorted((mmsi[i], mmsi[j])))
            near.setdefault(pair, []).append((minute, lat[i], lon[i]))

    rows = []
    for (a, b), moments in near.items():
        pair = {types.get(a), types.get(b)}
        if pair & SERVICE or "yük" not in {group_of(kind) for kind in pair}:
            continue
        for first, last in runs([m for m, *_ in moments], 2 * STEP):
            if last - first < MEETING_MINUTES:
                continue
            lat, lon = next((la, lo) for m, la, lo in moments if m == first)
            begin, end = (midnight + np.timedelta64(int(m), "m") for m in (first, last))
            for ship, other in ((a, b), (b, a)):
                reason = f"{last - first} dk boyunca {other} ile yan yana durdu"
                span = (begin.item(), end.item())
                rows.append((ship, other, "buluşma", *span, lat, lon, float(last - first), reason))
    return table(rows)


def drifting(slow, types, midnight):
    """Demirleme yeri olmayan açık denizde saatlerce oyalanan yük gemisi ya da tanker."""
    rows = []
    for (mmsi,), group in slow.group_by("mmsi"):
        if group_of(types.get(mmsi)) != "yük":
            continue
        for first, last in runs(group["minute"].to_numpy(), 15):
            if last - first < DRIFT_HOURS * 60:
                continue
            lat, lon = group.filter(pl.col("minute") == first).select("lat", "lon").row(0)
            begin, end = (midnight + np.timedelta64(int(m), "m") for m in (first, last))
            reason = f"açık denizde {(last - first) / 60:.1f} saat oyalandı"
            span = (begin.item(), end.item())
            rows.append((mmsi, None, "oyalanma", *span, lat, lon, float(last - first), reason))
    return table(rows)


def double_names(ships):
    """Aynı gün iki farklı isim yayınlayan MMSI."""
    names = (
        ships.filter(pl.col("name").str.strip_chars().str.len_chars() > 1)
        .group_by("mmsi", pl.col("name").str.strip_chars())
        .agg(pl.len().alias("n"), pl.col("ts").min(), pl.col("lat", "lon").first())
        .filter(pl.col("n") >= 20)
        .sort("ts")
        .group_by("mmsi", maintain_order=True)
        .agg("name", pl.col("ts").last(), pl.col("lat", "lon").last())
        .filter(pl.col("name").list.len() > 1)
    )
    return table(
        [
            (m, None, "çift isim", ts, ts, la, lo, 1.0, "yayınladığı isimler: " + ", ".join(n))
            for m, n, ts, la, lo in names.iter_rows()
        ]
    )


def find(day, habits, coast):
    midnight = np.datetime64(day, "us")
    ships = pl.read_parquet(clean_parquet(day)).filter(IN_REGION).sort("mmsi", "ts")
    known = ships.filter(pl.col("ship_type") != "Undefined").group_by("mmsi")
    types = dict(known.agg(pl.col("ship_type").mode().first()).iter_rows())
    minutes = (
        ships.filter(pl.col("sog").is_not_null())
        .with_columns(
            (pl.col("ts").dt.hour().cast(pl.Int32) * 60 + pl.col("ts").dt.minute()).alias("minute")
        )
        .unique(["mmsi", "minute"], keep="first", maintain_order=True)
        .select("mmsi", "minute", "lat", "lon", "sog")
    )
    moves = steps(ships)
    slow = slow_and_offshore(minutes, habits, coast)
    return pl.concat(
        [
            silences(moves, habits, coast),
            jumps(moves),
            meetings(slow, types, midnight),
            drifting(slow, types, midnight),
            double_names(ships),
        ]
    ).sort("mmsi", "start")


def score(events):
    """Kural puanı (0-100). Olaylar birbirini güçlendirir ama toplam 100'ü geçmez."""
    risk = {}
    for mmsi, kind, value in events.select("mmsi", "kind", "value").iter_rows():
        weight, full = WEIGHTS[kind]
        part = weight * min(value / full, 1)
        worst = risk.setdefault(mmsi, {})
        worst[kind] = max(worst.get(kind, 0), part)
    rows = [(m, 100 * (1 - np.prod([1 - p for p in w.values()]))) for m, w in risk.items()]
    return pl.DataFrame(rows, schema=["mmsi", "puan"], orient="row").sort("puan", descending=True)


def main(day):
    start = time.perf_counter()
    events = find(day, pl.read_parquet(HABITS), Coast())
    out = CLEAN_DIR.parent / f"olaylar-{day}.parquet"
    events.write_parquet(out)

    print(f"{day}: {events.height} olay, {events['mmsi'].n_unique()} gemi")
    print(f"Süre: {time.perf_counter() - start:.0f} sn\n")
    for kind in WEIGHTS:
        part = events.filter(pl.col("kind") == kind)
        print(f"  {kind:<12} {part.height:>5} olay, {part['mmsi'].n_unique():>4} gemi")

    names = (
        pl.scan_parquet(clean_parquet(day))
        .group_by("mmsi")
        .agg(pl.col("name").drop_nulls().mode().first(), pl.col("ship_type").mode().first())
        .collect()
    )
    top = score(events).head(20).join(names, on="mmsi", how="left", maintain_order="left")
    print("\nKural puanı en yüksek 20 gemi")
    for mmsi, points, name, kind in top.iter_rows():
        print(f"  {points:>3.0f}  {mmsi}  {name or '-'} ({kind})")
        mine = events.filter(pl.col("mmsi") == mmsi).sort("value", descending=True)
        for clock, reason in mine.head(3).select("start", "reason").iter_rows():
            print(f"         {clock:%H:%M}  {reason}")
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
