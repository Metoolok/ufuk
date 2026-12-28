"""Denizin normalini öğrenir: AIS nerede iyi duyulur, gemiler nerede durur, kıyı ne kadar uzak?"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt

from ufuk.config import CLEAN_DIR, clean_parquet

LAND = Path(__file__).parent.parent / "web" / "public" / "land.json"
WEST, SOUTH, EAST, NORTH = 3.0, 53.0, 18.0, 60.0
CELL_LAT, CELL_LON = 0.05, 0.1  # yaklaşık 5,5 x 6 km
STOPPED = 0.5  # knot
HABITS = CLEAN_DIR.parent / "habits.parquet"

IN_REGION = pl.col("lat").is_between(SOUTH, NORTH) & pl.col("lon").is_between(WEST, EAST)
CELL = [
    ((pl.col("lat") - SOUTH) / CELL_LAT).floor().cast(pl.Int32).alias("cy"),
    ((pl.col("lon") - WEST) / CELL_LON).floor().cast(pl.Int32).alias("cx"),
]


def learn(day):
    """Bir günün her karesi için duyma süreleri ve gemi listeleri."""
    ships = pl.scan_parquet(clean_parquet(day)).filter(IN_REGION, pl.col("kind") == "Class A")
    return (
        ships.sort("mmsi", "ts")
        .with_columns(pl.col("ts").diff().over("mmsi").dt.total_seconds().alias("gap"))
        .with_columns(*CELL, (pl.col("sog") > 3).alias("moving"))
        .group_by("cy", "cx")
        .agg(
            pl.col("gap").filter(pl.col("moving")).clip(0, 600).sum().alias("heard"),
            pl.col("gap").filter(pl.col("moving")).clip(0, 3600).sum().alias("total"),
            pl.col("mmsi").filter(pl.col("moving")).unique().alias("passing"),
            pl.col("mmsi").filter(pl.col("sog") < STOPPED).unique().alias("stopping"),
        )
        .collect()
    )


def build(days):
    """Günleri birleştirir: duyma oranı, geçen gemi sayısı, duran gemi sayısı."""
    return (
        pl.concat([learn(day) for day in days])
        .group_by("cy", "cx")
        .agg(
            pl.col("heard").sum(),
            pl.col("total").sum(),
            pl.col("passing").explode().drop_nulls().n_unique(),
            pl.col("stopping").explode().drop_nulls().n_unique(),
        )
        .with_columns((pl.col("heard") / pl.col("total")).fill_nan(0).alias("hearing"))
        .select("cy", "cx", "hearing", "passing", "stopping")
    )


class Coast:
    """Kıyıya uzaklık (km). Bir kez hesaplanır, sonra tablodan okunur."""

    def __init__(self, step=0.01):
        shapes = []
        for feature in json.loads(LAND.read_text("utf-8"))["features"]:
            kind, parts = feature["geometry"]["type"], feature["geometry"]["coordinates"]
            polygons = [parts] if kind == "Polygon" else parts
            shapes += [{"type": "Polygon", "coordinates": p} for p in polygons if p]
        shape = (round((NORTH - SOUTH) / step), round((EAST - WEST) / step))
        land = rasterize(shapes, out_shape=shape, transform=from_origin(WEST, NORTH, step, step))
        cell = (step * 111.3, step * 111.3 * np.cos(np.radians((SOUTH + NORTH) / 2)))
        self.step, self.table = step, distance_transform_edt(land == 0, sampling=cell)

    def km(self, lat, lon):
        rows = ((NORTH - np.asarray(lat)) / self.step).astype(int)
        cols = ((np.asarray(lon) - WEST) / self.step).astype(int)
        height, width = self.table.shape
        return self.table[np.clip(rows, 0, height - 1), np.clip(cols, 0, width - 1)]


def main(*days):
    habits = build(days)
    habits.write_parquet(HABITS)
    good = habits.filter(pl.col("hearing") >= 0.95, pl.col("passing") >= 10)
    print(f"Öğrenilen gün            : {len(days)}")
    print(f"Gemi görülen kare        : {habits.height:,}")
    print(f"AIS'in iyi duyulduğu kare: {good.height:,}")
    print(f"Demirleme/liman karesi   : {habits.filter(pl.col('stopping') >= 3).height:,}")
    print(f"Kaydedildi: {HABITS}")


if __name__ == "__main__":
    main(*sys.argv[1:])
