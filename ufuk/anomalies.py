"""Bir günün olağan dışı olaylarını kurallarla bulur. Her olayın gerekçesi yanında yazar."""

import sys
import time

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from ufuk.config import CLEAN_DIR, clean_parquet
from ufuk.geo import to_xy
from ufuk.groups import group_of
from ufuk.habits import CELL, HABITS, IN_REGION, Coast

SILENCE = 20 * 60  # saniye
JUMP_KM, JUMP_KNOTS = 5, 60
MEETING_METERS, MEETING_MINUTES = 300, 30
DRIFT_HOURS = 2
SLOW = 2.0  # knot
OFFSHORE = 10  # kıyıdan km
STEP = 5  # buluşmaya kaç dakikada bir bakılır

# İşi gereği başka gemilere yanaşanlar.
SERVICE = {"Tug", "Towing", "Towing long/wide", "Pilot", "SAR", "Port tender", "Dredging"}
SERVICE |= {"Law enforcement", "Military", "Anti-pollution", "Diving", "Medical"}

# Olay türü: (en fazla etkisi, bu değerde tam etki). Elle seçildi, öğrenilmedi.
WEIGHTS = {
    "sessizlik": (0.5, 120),  # dakika
    "sıçrama": (0.6, 50),  # km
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


def silences(moves, habits):
    """Seyir hâlindeyken, iyi duyulan iki yer arasında susan gemi."""
    gaps = moves.filter(
        pl.col("kind") == "Class A", pl.col("gap") >= SILENCE, pl.col("sog0") > 3, pl.col("km") > 2
    )
    good = (pl.col("hearing") >= 0.95) & (pl.col("passing") >= 10)
    here = with_habits(gaps, habits).select(good).to_series()
    start = gaps.select(pl.col("lat0").alias("lat"), pl.col("lon0").alias("lon"))
    there = with_habits(start, habits).select(good).to_series()
    return table(
        [
            (
                m,
                None,
                "sessizlik",
                a,
                b,
                la,
                lo,
                g / 60,
                f"{g / 60:.0f} dk sustu, {k:.0f} km gitti",
            )
            for m, a, b, la, lo, g, k in gaps.filter(here & there)
            .select("mmsi", "ts0", "ts", "lat0", "lon0", "gap", "km")
            .iter_rows()
        ]
    )


def jumps(moves):
    """İmkânsız hızla yer değiştiren gemi. Gün boyu kaç kez olduğu birlikte yazılır."""
    found = (
        moves.filter(pl.col("km") > JUMP_KM, pl.col("knots") > JUMP_KNOTS)
        .sort("km", descending=True)
        .group_by("mmsi", maintain_order=True)
        .agg(pl.col("ts0", "ts", "lat0", "lon0", "km").first(), pl.len().alias("count"))
    )
    return table(
        [
            (m, None, "sıçrama", a, b, la, lo, km, f"{n} kez sıçradı, en uzağı {km:,.0f} km")
            for m, a, b, la, lo, km, n in found.iter_rows()
        ]
    )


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
            silences(moves, habits),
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
        print(f"  {kind:<10} {part.height:>5} olay, {part['mmsi'].n_unique():>4} gemi")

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
