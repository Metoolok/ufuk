"""Radar tespitlerini AIS izleriyle eşleştirir: eşleşti / belirsiz / karanlık aday."""

import copy
import sys
from datetime import UTC, timedelta

import numpy as np
import polars as pl
import rasterio
from rasterio.transform import GCPTransformer
from rasterio.windows import Window
from scipy.optimize import linear_sum_assignment

from ufuk.config import SCENE_DIR, clean_parquet, reference_tiff
from ufuk.geo import _to_map, to_xy
from ufuk.look_scene import find_scene
from ufuk.moving_targets import AROUND, BRIGHT
from ufuk.scenes import scene_day, scene_time
from ufuk.track_day import load_messages
from ufuk.tracker import Tracker

SCENE_SECONDS = 25
LOOKBACK = 3600  # AIS'e kaç saniye geriden bakıyoruz
LATER = 3600  # kimlik için çekimden sonra kaç saniyeye bakıyoruz
SAME = 300  # bu kadar yakın iki tespit aynı cisimdir (metre)
RADAR_STD = 100.0  # radar konumunun hata payı (metre)
GATE = 9.21  # iki boyutta %99'luk sınır (ki-kare)
EARTH, ORBIT, SPEED = 6371e3, 693e3, 7500.0


# --- Radar tarafı -----------------------------------------------------------------------


def not_fixed(targets, code):
    """Kutunun tamamına bakar: 12 gün önce içinde parlak cisim varsa tespiti atar."""
    keep = []
    with (
        rasterio.open(reference_tiff(code)) as radar,
        GCPTransformer(radar.gcps[0], tps=True) as transform,
    ):
        rows, cols = transform.rowcol(targets["lon"].to_list(), targets["lat"].to_list())
        for row, col, size in zip(rows, cols, targets["size"], strict=True):
            corner = Window(int(col) - AROUND // 2, int(row) - AROUND // 2, AROUND, AROUND)
            values = radar.read(1, window=corner, boundless=True, fill_value=0).astype(float)
            half = min(int(size / 20) + 5, AROUND // 2)
            box = values[AROUND // 2 - half : AROUND // 2 + half, AROUND // 2 - half :][
                :, : 2 * half
            ]
            keep.append(bool(box.max() < BRIGHT * np.median(values[values > 0])))
    return targets.filter(pl.Series(keep))


def merge_close(targets):
    """Aynı cisme çizilmiş kutulardan en güvenilir olanı bırakır."""
    targets = targets.sort("score", descending=True)
    points = targets.select("x", "y").to_numpy()
    kept = []
    for i, point in enumerate(points):
        if all(np.hypot(*(point - points[j])) > SAME for j in kept):
            kept.append(i)
    return targets[kept]


def load_targets(code):
    targets = not_fixed(pl.read_parquet(SCENE_DIR / f"{code}-tespit.parquet"), code)
    x, y = to_xy(targets["lat"].to_numpy(), targets["lon"].to_numpy())
    return merge_close(targets.with_columns(pl.Series("x", x), pl.Series("y", y)))


# --- Uydu geometrisi --------------------------------------------------------------------


class Geometry:
    """Karenin harita üzerindeki yönleri ve Doppler katsayısı."""

    def __init__(self, transform, height, width):
        self.transform, self.height, self.width = transform, height, width

    def xy(self, rows, cols):
        lon, lat = self.transform.xy(list(rows), list(cols))
        return np.column_stack(to_xy(np.asarray(lat), np.asarray(lon)))

    def rowcol(self, x, y):
        lon, lat = _to_map.transform(x, y, direction="INVERSE")
        rows, cols = self.transform.rowcol([lon], [lat])
        return rows[0], cols[0]

    def axes(self, row, col):
        """Uçuş yönü ve uydudan uzaklaşma yönü (birim vektörler)."""
        start, along, away = self.xy([row, row + 100, row], [col, col, col + 100])
        return [v / np.linalg.norm(v) for v in (along - start, away - start)]

    def doppler_seconds(self, col):
        """1 m/s uzaklaşma hızı, gemiyi görüntüde kaç metre geriye kaydırır?"""
        incidence = np.radians(30 + 16 * np.clip(col / self.width, 0, 1))
        look = np.arcsin(EARTH / (EARTH + ORBIT) * np.sin(incidence))
        distance = EARTH * np.sin(incidence - look) / np.sin(look)
        return distance * np.sin(incidence) / SPEED


# --- AIS tarafı -------------------------------------------------------------------------


def track_ships(day, moment, area):
    """Çekim anına kadarki mesajlarla takip motorunu çalıştırır."""
    west, south, east, north = area
    tracker = Tracker()
    for message in load_messages(day, moment.hour - 1, moment.hour + 1):
        _, t, x, y, *_ = message
        inside = west < x < east and south < y < north
        if inside and moment.timestamp() - LOOKBACK <= t <= moment.timestamp():
            tracker.feed(*message)
    return tracker.tracks


def expected(track, geometry, start, sign=1.0):
    """Gemi radarda nerede görünmeli? Konum ve belirsizlik döner."""
    kf = copy.deepcopy(track.kf)
    now = start + SCENE_SECONDS / 2
    kf.predict(max(now - track.t, 0))
    row, col = geometry.rowcol(kf.x[0], kf.x[1])

    seconds = start + SCENE_SECONDS * np.clip(row / geometry.height, 0, 1) - now
    along, away = geometry.axes(row, col)
    k = sign * geometry.doppler_seconds(col)
    position = kf.x[:2] + kf.x[2:] * seconds - k * (kf.x[2:] @ away) * along
    spread = kf.P[:2, :2] + k**2 * kf.P[2, 2] * np.outer(along, along)
    return position, spread + RADAR_STD**2 * np.eye(2), row, col


# --- Eşleştirme -------------------------------------------------------------------------


def assign(positions, spreads, points):
    """Bütün çiftleri birlikte değerlendirir. {tespit: (gemi, Mahalanobis karesi)} döner."""
    if len(positions) == 0 or len(points) == 0:
        return {}
    gap = points[None] - np.asarray(positions)[:, None]
    inverse = np.linalg.inv(spreads)
    d2 = np.einsum("nmi,nij,nmj->nm", gap, inverse, gap)
    cost = d2 + np.log(np.linalg.det(spreads))[:, None]

    allowed = d2 <= GATE
    cost = np.where(allowed, cost, 1e6)
    ships, targets = linear_sum_assignment(cost)
    return {
        int(t): (int(s), float(d2[s, t]))
        for s, t in zip(ships, targets, strict=True)
        if allowed[s, t]
    }


def hearing(day, targets, radius=15_000):
    """Tespitin çevresinde gün boyu kaç gemi duyuldu ve ne kadar kesintisiz duyuldu?"""
    ais = (
        pl.scan_parquet(clean_parquet(day))
        .filter(pl.col("kind") == "Class A", pl.col("sog") > 3)
        .select("mmsi", "ts", "lat", "lon")
        .sort("mmsi", "ts")
        .with_columns(pl.col("ts").diff().over("mmsi").dt.total_seconds().alias("gap"))
        .filter(pl.col("lat").is_between(53, 60), pl.col("lon").is_between(3, 18))
        .collect()
    )
    x, y = to_xy(ais["lat"].to_numpy(), ais["lon"].to_numpy())
    gap, mmsi = ais["gap"].fill_null(0).to_numpy(), ais["mmsi"].to_numpy()

    ships, heard = [], []
    for tx, ty in targets.select("x", "y").iter_rows():
        near = np.hypot(x - tx, y - ty) < radius
        gaps = np.minimum(gap[near], 3600)
        ships.append(len(np.unique(mmsi[near])))
        heard.append(np.minimum(gaps, 600).sum() / gaps.sum() if gaps.sum() > 0 else 0.0)
    return ships, heard


def newcomers(messages, tracks, start):
    """Çekimde izi olmayıp sonraki 1 saatte ilk mesajını atan gemiler."""
    first = {}
    for mmsi, t, x, y, vx, vy, *_ in messages:
        if start < t <= start + LATER and mmsi not in tracks and mmsi not in first:
            first[mmsi] = (t - start, x, y, vx, vy)
    return first


def seen_later(first, point):
    """Cisim, sonradan AIS'e çıkan gemilerden biri olabilir mi? (mmsi, dakika)"""
    best = (1.0, None, None)
    for mmsi, (gap, x, y, vx, vy) in first.items():
        distance = np.hypot(x - vx * gap - point[0], y - vy * gap - point[1])
        best = min(best, (distance / (500 + 0.5 * gap), mmsi, round(gap / 60)), key=lambda b: b[0])
    return best[1:]


def main(code, day=None):
    day = day or scene_day(code)
    name, path = find_scene(code)
    moment = scene_time(name).replace(tzinfo=UTC)
    start = moment.timestamp()
    targets = load_targets(code)
    points = targets.select("x", "y").to_numpy()

    info = dict(
        pl.scan_parquet(clean_parquet(day))
        .group_by("mmsi")
        .agg(pl.struct(pl.col("name").drop_nulls().mode().first(), pl.col("length").max()))
        .collect()
        .iter_rows()
    )

    with rasterio.open(path) as radar, GCPTransformer(radar.gcps[0], tps=True) as transform:
        geometry = Geometry(transform, radar.height, radar.width)
        corners = geometry.xy([0, 0, radar.height, radar.height], [0, radar.width] * 2)
        area = (*(corners.min(axis=0) - 20_000), *(corners.max(axis=0) + 20_000))
        tracks = track_ships(day, moment + timedelta(seconds=SCENE_SECONDS), area)

        print("Doppler düzeltmesi        eşleşen   ortanca uzaklık")
        for label, sign in [("yok", 0.0), ("ters yönde", -1.0), ("doğru yönde", 1.0)]:
            guesses = {m: expected(t, geometry, start, sign) for m, t in tracks.items()}
            guesses = {
                m: g
                for m, g in guesses.items()
                if 0 <= g[2] < radar.height and 0 <= g[3] < radar.width
            }
            mmsis = list(guesses)
            positions = [guesses[m][0] for m in mmsis]
            pairs = assign(positions, [guesses[m][1] for m in mmsis], points)
            gaps = [np.hypot(*(points[t] - positions[s])) for t, (s, _) in pairs.items()]
            print(f"  {label:<22} {len(pairs):>6} {np.median(gaps):>13.0f} m")

    ships, heard = hearing(day, targets)
    after = newcomers(load_messages(day, moment.hour, min(moment.hour + 2, 24)), tracks, start)
    rows = []
    for t in range(targets.height):
        if t in pairs:
            s, d2 = pairs[t]
            ship = info[mmsis[s]]
            silent = round(start - tracks[mmsis[s]].t)
            gap = float(np.hypot(*(points[t] - positions[s])))
            rows.append(("eşleşti", mmsis[s], ship["name"], ship["length"], silent, gap, d2, None))
        else:
            gap = float(np.hypot(*(points[t] - np.array(positions)).T).min())
            good = ships[t] >= 5 and heard[t] >= 0.8 and targets["now"][t] >= BRIGHT
            mmsi, minutes = seen_later(after, points[t])
            name_later, length = info[mmsi].values() if mmsi else (None, None)
            verdict = "karanlık aday" if good else "belirsiz"
            rows.append((verdict, mmsi, name_later, length, None, gap, None, minutes))

    columns = ["sonuç", "mmsi", "gemi", "ais_boy", "sessiz_sn", "uzaklık_m", "d2", "sonra_dk"]
    result = targets.with_columns(
        *pl.DataFrame(rows, schema=columns, orient="row", infer_schema_length=None),
        pl.Series("duyulan", ships),
        pl.Series("duyma", heard),
    )
    result.write_parquet(SCENE_DIR / f"{code}-fuzyon.parquet")

    print(f"\nTespit: {targets.height}, karedeki AIS izi: {len(mmsis)}")
    print(result["sonuç"].value_counts(sort=True))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=150, tbl_hide_dataframe_shape=True):
        print(
            result.filter(pl.col("sonuç") != "eşleşti")
            .sort("sonuç", "score", descending=True)
            .select(
                "sonuç",
                pl.col("lat").round(3),
                pl.col("lon").round(3),
                pl.col("size").round(0).alias("boy_m"),
                pl.col("score").round(2).alias("güven"),
                (pl.col("uzaklık_m") / 1000).round(1).alias("en_yakın_iz_km"),
                "duyulan",
                pl.col("duyma").round(2),
                pl.col("gemi").alias("sonradan_gemi"),
                "sonra_dk",
            )
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
