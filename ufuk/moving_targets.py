"""VH görüntüsünde iki modelle gemi arar, 12 gün önce de aynı yerde duran cisimleri eler."""

import sys

import numpy as np
import polars as pl
import rasterio
from rasterio.transform import GCPTransformer
from rasterio.windows import Window
from ultralytics import YOLO

from ufuk.config import MODELS, SCENE_DIR, reference_tiff
from ufuk.detect_scene import NEAR, PIXEL, detect, draw, land_mask, nearest, on_land
from ufuk.look_scene import find_scene, ships_in_scene
from ufuk.scenes import scene_day

AROUND = 256  # deniz parlaklığını ölçtüğümüz kare (piksel)
CENTER = 31  # cismin arandığı kare, 310 m
BRIGHT = 5.0  # denizin kaç katı parlaklık "cisim var" sayılır
SAME = 300  # bu kadar yakın iki tespit aynı cisimdir (metre)


def brightness(radar, row, col):
    """Noktanın çevresindeki en parlak piksel, denizin ortanca parlaklığının kaç katı?"""
    window = Window(int(col) - AROUND // 2, int(row) - AROUND // 2, AROUND, AROUND)
    values = radar.read(1, window=window, boundless=True, fill_value=0).astype(float)
    if (values > 0).mean() < 0.5:
        return float("nan")
    edge = (AROUND - CENTER) // 2
    middle = values[edge : edge + CENTER, edge : edge + CENTER]
    return float(middle.max() / np.median(values[values > 0]))


def reference_brightness(targets, code):
    with (
        rasterio.open(reference_tiff(code)) as radar,
        GCPTransformer(radar.gcps[0], tps=True) as transform,
    ):
        rows, cols = transform.rowcol(targets["lon"].to_list(), targets["lat"].to_list())
        return [brightness(radar, r, c) for r, c in zip(rows, cols, strict=True)]


def join(tables):
    """Modellerin tespitlerini birleştirir. Aynı cisimde en yüksek puanlı kutu kalır."""
    table = pl.concat(tables).sort("score", descending=True)
    points = PIXEL * table.select("row", "col").to_numpy()
    kept = []
    for i, point in enumerate(points):
        if all(np.hypot(*(point - points[j])) > SAME for j in kept):
            kept.append(i)
    return table[kept]


def measure(targets, radar, transform, code):
    """Her tespite konumunu, bugünkü ve 12 gün önceki parlaklığını ekler."""
    rows, cols = targets["row"].to_list(), targets["col"].to_list()
    lon, lat = transform.xy(rows, cols)
    now = [brightness(radar, r, c) for r, c in zip(rows, cols, strict=True)]
    targets = targets.with_columns(
        pl.Series("lon", lon), pl.Series("lat", lat), pl.Series("now", now)
    )
    return targets.with_columns(pl.Series("before", reference_brightness(targets, code)))


def ais_ships(day, name, radar, transform, land):
    ships = ships_in_scene(day, name)
    rows, cols = transform.rowcol(ships["lon"].to_list(), ships["lat"].to_list())
    ships = ships.with_columns(pl.Series("row", rows), pl.Series("col", cols)).filter(
        pl.col("row").is_between(0, radar.height - 1),
        pl.col("col").is_between(0, radar.width - 1),
    )
    return ships.filter(~on_land(ships, land))


def main(code, limit=0.3, day=None):
    day = day or scene_day(code)
    name, vv_path = find_scene(code)
    vh_path = next(vv_path.parent.glob("*-vh-*.tiff"))

    with rasterio.open(vh_path) as radar, GCPTransformer(radar.gcps[0], tps=True) as transform:
        land = land_mask(transform, radar.height, radar.width)
        found = [detect(radar, YOLO(path), land, float(limit)) for path in MODELS]
        targets = measure(pl.concat(found), radar, transform, code)

        fixed = join([targets.filter(pl.col("before") >= BRIGHT)])
        moving = join([targets.filter(pl.col("before") < BRIGHT)])
        print(f"Bütün tespitler : {fixed.height + moving.height}")
        print(f"Sabit cisim     : {fixed.height}")
        print(f"Kalan           : {moving.height}")

        ships = ais_ships(day, name, radar, transform, land)
        ships = ships.with_columns(pl.Series("radar_m", nearest(ships, moving)))
        moving = moving.with_columns(pl.Series("ais_m", nearest(moving, ships)))
        draw(radar, code, ships, moving)

    moving.write_parquet(SCENE_DIR / f"{code}-tespit.parquet")
    for label, group in [
        ("50 m ve üstü", ships.filter(pl.col("length") >= 50)),
        ("50 m altı", ships.filter(pl.col("length") < 50)),
    ]:
        seen = group.filter(pl.col("radar_m") <= NEAR).height
        print(f"  AIS gemisi, {label:<13}: {seen}/{group.height} radarda bulundu")
    print(f"AIS'siz tespit  : {moving.filter(pl.col('ais_m') > NEAR).height}")
    missed = ships.filter(pl.col("length") >= 50, pl.col("radar_m") > NEAR)
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True):
        print(missed.select("name", "length", "sog", pl.col("radar_m").round(0)))


if __name__ == "__main__":
    main(*sys.argv[1:])
