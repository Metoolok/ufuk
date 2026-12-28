import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import GCPTransformer, from_origin
from rasterio.windows import Window
from scipy.ndimage import binary_dilation
from ultralytics import YOLO

from ufuk.config import RUNS_DIR, SCENE_DIR
from ufuk.look_scene import SHRINK, find_scene, ships_in_scene, to_gray
from ufuk.scenes import scene_day

LAND = Path(__file__).parent.parent / "web" / "public" / "land.json"
TILE = 512
MARGIN = 32
CELL = 32
COAST = 1500  # metre
PIXEL = 10  # metre
NEAR = 1000  # metre


def tiles(height, width):
    """Üst üste binen parçalar. Her pikselin tam bir sahibi olur: parçanın orta kısmı."""
    step = TILE - 2 * MARGIN
    for row in range(0, height, step):
        for col in range(0, width, step):
            yield row - MARGIN, col - MARGIN


def to_model_image(values):
    """Denizi koyu, gemiyi parlak yapar: eğitim resimlerindeki görünüme yaklaştırır."""
    sea = np.median(values[values > 0])
    gray = (255 * np.clip(values / (8 * sea), 0, 1)).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def land_mask(transform, height, width):
    """Kara ve kıyıya yakın hücreler True. Bir hücre 32 x 32 pikseldir."""
    rows, cols = np.mgrid[CELL // 2 : height : CELL, CELL // 2 : width : CELL]
    lon, lat = map(np.asarray, transform.xy(rows.ravel().tolist(), cols.ravel().tolist()))
    west, north, step = lon.min() - 0.1, lat.max() + 0.1, 0.001
    shape = (int((north - lat.min() + 0.1) / step), int((lon.max() + 0.1 - west) / step))

    shapes = []
    for feature in json.loads(LAND.read_text("utf-8"))["features"]:
        kind, parts = feature["geometry"]["type"], feature["geometry"]["coordinates"]
        polygons = [parts] if kind == "Polygon" else parts
        shapes += [{"type": "Polygon", "coordinates": p} for p in polygons if p]
    grid = rasterize(shapes, out_shape=shape, transform=from_origin(west, north, step, step))
    land = grid[((north - lat) / step).astype(int), ((lon - west) / step).astype(int)] > 0
    return binary_dilation(land.reshape(rows.shape), iterations=round(COAST / PIXEL / CELL))


def detect(radar, model, land, limit):
    found, batch, corners = [], [], []

    def flush():
        for (top, left), result in zip(
            corners, model.predict(batch, imgsz=640, conf=limit, verbose=False), strict=True
        ):
            for (x1, y1, x2, y2), score in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), strict=True
            ):
                x, y = (x1 + x2) / 2, (y1 + y2) / 2
                if MARGIN <= x < TILE - MARGIN and MARGIN <= y < TILE - MARGIN:
                    size = PIXEL * float(np.hypot(x2 - x1, y2 - y1))
                    found.append((top + y, left + x, size, score))
        batch.clear()
        corners.clear()

    for top, left in tiles(radar.height, radar.width):
        cells = land[
            max(top, 0) // CELL : (top + TILE) // CELL, max(left, 0) // CELL : (left + TILE) // CELL
        ]
        if cells.all():
            continue
        window = Window(left, top, TILE, TILE)
        values = radar.read(1, window=window, boundless=True, fill_value=0).astype(float)
        if (values > 0).mean() < 0.05:
            continue
        batch.append(to_model_image(values))
        corners.append((top, left))
        if len(batch) == 16:
            flush()
    if batch:
        flush()

    table = pl.DataFrame(found, schema=["row", "col", "size", "score"], orient="row")
    return table.filter(~on_land(table, land))


def on_land(table, land):
    rows = np.minimum(table["row"].to_numpy().astype(int) // CELL, land.shape[0] - 1)
    cols = np.minimum(table["col"].to_numpy().astype(int) // CELL, land.shape[1] - 1)
    return pl.Series(land[rows, cols])


def nearest(points, others):
    """Her noktanın diğer kümeye en kısa uzaklığı (metre)."""
    a = points.select("row", "col").to_numpy()
    b = others.select("row", "col").to_numpy()
    if len(b) == 0:
        return np.full(len(a), np.inf)
    return PIXEL * np.sqrt(((a[:, None] - b[None]) ** 2).sum(axis=2)).min(axis=1)


def draw(radar, code, ships, targets):
    shape = (radar.height // SHRINK, radar.width // SHRINK)
    whole = to_gray(radar.read(1, out_shape=shape, resampling=Resampling.average))
    pen = ImageDraw.Draw(whole)
    for table, color, r in [(targets, "#ff2fa0", 5), (ships, "#ff9d00", 9)]:
        for row, col in table.select("row", "col").iter_rows():
            x, y = col / SHRINK, row / SHRINK
            pen.ellipse([x - r, y - r, x + r, y + r], outline=color, width=2)
    whole.save(SCENE_DIR / f"{code}-tespit.png")

    alone = targets.filter(pl.col("ais_m") > NEAR).sort("size", descending=True).head(16)
    sheet = Image.new("RGB", (1200, 1200))
    for i, target in enumerate(alone.iter_rows(named=True)):
        window = Window(int(target["col"]) - 64, int(target["row"]) - 64, 128, 128)
        values = radar.read(1, window=window, boundless=True, fill_value=0).astype(float)
        crop = Image.fromarray(to_model_image(values)).resize((300, 300))
        label = f"{target['size']:.0f} m  {target['score']:.2f}"
        ImageDraw.Draw(crop).text((8, 6), label, "#ff9d00", font_size=20)
        sheet.paste(crop, (i % 4 * 300, i // 4 * 300))
    sheet.save(SCENE_DIR / f"{code}-aissiz.png")


def main(code, limit=0.44, day=None):
    day = day or scene_day(code)
    limit = float(limit)
    name, path = find_scene(code)
    model = YOLO(RUNS_DIR / "yolo26s-640" / "weights" / "best.pt")

    with rasterio.open(path) as radar, GCPTransformer(radar.gcps[0], tps=True) as transform:
        land = land_mask(transform, radar.height, radar.width)
        start = time.perf_counter()
        targets = detect(radar, model, land, limit)
        print(f"Tarama süresi: {time.perf_counter() - start:.0f} sn")

        ships = ships_in_scene(day, name)
        rows, cols = transform.rowcol(ships["lon"].to_list(), ships["lat"].to_list())
        ships = ships.with_columns(pl.Series("row", rows), pl.Series("col", cols)).filter(
            pl.col("row").is_between(0, radar.height - 1),
            pl.col("col").is_between(0, radar.width - 1),
        )
        ships = ships.filter(~on_land(ships, land))
        ships = ships.with_columns(pl.Series("radar_m", nearest(ships, targets)))

        lon, lat = transform.xy(targets["row"].to_list(), targets["col"].to_list())
        targets = targets.with_columns(
            pl.Series("lon", lon),
            pl.Series("lat", lat),
            pl.Series("ais_m", nearest(targets, ships)),
        )
        draw(radar, code, ships, targets)

    targets.write_parquet(SCENE_DIR / f"{code}-tespit.parquet")
    print(f"Denizde radar tespiti: {targets.height}, AIS gemisi: {ships.height}")
    for label, group in [
        ("50 m ve üstü", ships.filter(pl.col("length") >= 50)),
        ("50 m altı", ships.filter(pl.col("length") < 50)),
        ("boyu bilinmeyen", ships.filter(pl.col("length").is_null())),
    ]:
        seen = group.filter(pl.col("radar_m") <= NEAR).height
        print(f"  AIS gemisi, {label:<16}: {seen}/{group.height} radarda bulundu")
    print(f"Yakınında AIS gemisi olmayan tespit: {targets.filter(pl.col('ais_m') > NEAR).height}")
    missed = ships.filter(pl.col("length") >= 50, pl.col("radar_m") > NEAR)
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True):
        print(missed.select("name", "length", "sog", pl.col("radar_m").round(0)))


if __name__ == "__main__":
    main(*sys.argv[1:])
