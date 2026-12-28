"""Eski model, yeni model ve ikisinin birleşimini aynı karelerde karşılaştırır."""

import sys

import polars as pl
import rasterio
from rasterio.transform import GCPTransformer
from ultralytics import YOLO

from ufuk.config import MODELS
from ufuk.detect_scene import NEAR, detect, land_mask, nearest
from ufuk.look_scene import find_scene
from ufuk.moving_targets import BRIGHT, ais_ships, join, measure
from ufuk.scenes import scene_day


def report(label, targets, ships):
    moving = join([targets.filter(pl.col("before") < BRIGHT)])
    ships = ships.with_columns(pl.Series("radar_m", nearest(ships, moving)))
    seen = pl.col("radar_m") <= NEAR
    large = ships.filter(pl.col("length") >= 50)
    small = ships.filter(pl.col("length") < 50)
    alone = int((nearest(moving, ships) > NEAR).sum())
    print(
        f"{label:<22} {moving.height:>6} {large.filter(seen).height:>5}/{large.height:<3} "
        f"{small.filter(seen).height:>5}/{small.height:<3} {alone:>7}"
    )


def main(*codes, limit=0.3):
    for code in codes:
        day = scene_day(code)
        name, vv_path = find_scene(code)
        vh_path = next(vv_path.parent.glob("*-vh-*.tiff"))
        with rasterio.open(vh_path) as radar, GCPTransformer(radar.gcps[0], tps=True) as transform:
            land = land_mask(transform, radar.height, radar.width)
            ships = ais_ships(day, name, radar, transform, land)
            old, new = (detect(radar, YOLO(path), land, limit) for path in MODELS)
            print(f"\n{code:<22} {'kalan':>6} {'büyük':>9} {'küçük':>9} {'aissiz':>7}")
            for label, tables in [("eski", [old]), ("yeni", [new]), ("ikisi", [old, new])]:
                targets = measure(pl.concat(tables), radar, transform, code)
                report(label, targets, ships)
                report(f"{label}, sönükler hariç", targets.filter(pl.col("now") >= BRIGHT), ships)


if __name__ == "__main__":
    main(*sys.argv[1:])
