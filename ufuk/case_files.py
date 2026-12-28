"""Vaka dosyası: kaçan büyük gemileri ve karanlık adayları tek tek inceler."""

import sys
from datetime import UTC, timedelta

import numpy as np
import polars as pl
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import GCPTransformer
from rasterio.windows import Window
from ultralytics import YOLO

from ufuk.config import MODELS, SCENE_DIR, clean_parquet, reference_tiff
from ufuk.detect_scene import NEAR, PIXEL, TILE, land_mask, on_land, to_model_image
from ufuk.fusion import SCENE_SECONDS, Geometry, expected, track_ships
from ufuk.geo import to_velocity, to_xy
from ufuk.look_scene import find_scene
from ufuk.moving_targets import brightness
from ufuk.scenes import scene_day, scene_time

VIEW = 256  # resimdeki kare, 2,5 km


def crop(radar, row, col, size):
    window = Window(int(col) - size // 2, int(row) - size // 2, size, size)
    values = radar.read(1, window=window, boundless=True, fill_value=0).astype(float)
    return to_model_image(values) if (values > 0).any() else np.zeros((size, size, 3), np.uint8)


def best_score(model, radar, row, col):
    """Beklenen yerin 500 m çevresinde modelin verdiği en yüksek puan (sınır uygulamadan)."""
    boxes = model.predict(crop(radar, row, col, TILE), imgsz=640, conf=0.01, verbose=False)[0].boxes
    if len(boxes) == 0:
        return 0.0
    x, y = boxes.xywh[:, 0].cpu().numpy(), boxes.xywh[:, 1].cpu().numpy()
    near = PIXEL * np.hypot(x - TILE / 2, y - TILE / 2) < 500
    return float(boxes.conf.cpu().numpy()[near].max()) if near.any() else 0.0


def nearest_ships(day, moment, x, y, count=3):
    """Çekimden önceki ve SONRAKİ 2 saate bakar: bu cisim aslında hangi gemi olabilir?"""
    ships = (
        pl.scan_parquet(clean_parquet(day))
        .with_columns((pl.lit(moment.replace(tzinfo=None)) - pl.col("ts")).alias("gap"))
        .filter(pl.col("gap").abs() <= pl.duration(hours=2), pl.col("sog").is_not_null())
        .sort(pl.col("gap").abs())
        .unique("mmsi", keep="first", maintain_order=True)
        .with_columns(pl.col("cog").fill_null(0))
        .collect()
    )
    lat, lon = ships["lat"].to_numpy(), ships["lon"].to_numpy()
    seconds = ships["gap"].dt.total_seconds().to_numpy()
    sx, sy = to_xy(lat, lon)
    vx, vy = to_velocity(lat, lon, ships["sog"].to_numpy(), ships["cog"].to_numpy())
    distance = np.hypot(sx + vx * seconds - x, sy + vy * seconds - y) / 1000
    return (
        ships.with_columns(pl.Series("km", distance.round(1)), pl.Series("dk", seconds / 60))
        .sort("km")
        .head(count)
        .select("mmsi", "name", "length", "sog", "km", pl.col("dk").round(0))
    )


def main(code, day=None):
    day = day or scene_day(code)
    name, vv_path = find_scene(code)
    vh_path = next(vv_path.parent.glob("*-vh-*.tiff"))
    moment = scene_time(name).replace(tzinfo=UTC)
    start = moment.timestamp()
    models = [YOLO(path) for path in MODELS]
    targets = pl.read_parquet(SCENE_DIR / f"{code}-fuzyon.parquet")
    points = targets.select("x", "y").to_numpy()
    info = (
        pl.scan_parquet(clean_parquet(day))
        .group_by("mmsi")
        .agg(pl.col("name").drop_nulls().mode().first(), pl.col("length").max())
        .collect()
    )
    info = {m: (n, length) for m, n, length in info.iter_rows()}

    with (
        rasterio.open(vv_path) as vv,
        rasterio.open(vh_path) as vh,
        rasterio.open(reference_tiff(code)) as before,
        GCPTransformer(vh.gcps[0], tps=True) as transform,
        GCPTransformer(before.gcps[0], tps=True) as old_transform,
    ):
        geometry = Geometry(transform, vh.height, vh.width)
        corners = geometry.xy([0, 0, vh.height, vh.height], [0, vh.width] * 2)
        area = (*(corners.min(axis=0) - 20_000), *(corners.max(axis=0) + 20_000))
        tracks = track_ships(day, moment + timedelta(seconds=SCENE_SECONDS), area)
        land = land_mask(transform, vh.height, vh.width)

        cases = []
        for mmsi, track in tracks.items():
            label, length = info[mmsi]
            position, _, row, col = expected(track, geometry, start)
            row, col = geometry.rowcol(*position)
            if (length or 0) < 50 or start - track.t > 600:
                continue
            if not (0 <= row < vh.height and 0 <= col < vh.width):
                continue
            if on_land(pl.DataFrame({"row": [row], "col": [col]}), land)[0]:
                continue
            if np.hypot(*(points - position).T).min() > NEAR:
                cases.append((f"KACAN {label} {length:.0f} m", row, col))
        dark = targets.filter(pl.col("sonuç") == "karanlık aday")
        cases += [("KARANLIK ADAY", r, c) for r, c in dark.select("row", "col").iter_rows()]

        print("vaka                              VH parlaklık  12 gün önce  model puanı")
        sheet = Image.new("RGB", (800, 400 * max(len(cases), 1)))
        for i, (label, row, col) in enumerate(cases):
            (lon,), (lat,) = transform.xy([row], [col])
            (old_row,), (old_col,) = old_transform.rowcol([lon], [lat])
            now, then = brightness(vh, row, col), brightness(before, old_row, old_col)
            score = max(best_score(m, vh, row, col) for m in models)
            print(f"{label:<34} {now:>10.1f} {then:>12.1f} {score:>12.2f}")
            for j, (band, radar) in enumerate([("VV", vv), ("VH", vh)]):
                view = Image.fromarray(crop(radar, row, col, VIEW)).resize((400, 400))
                pen = ImageDraw.Draw(view)
                pen.ellipse([160, 160, 240, 240], outline="#ff9d00", width=2)
                pen.text((10, 8), f"{band}  {label}", "#ff9d00", font_size=17)
                sheet.paste(view, (j * 400, i * 400))
        sheet.save(SCENE_DIR / f"{code}-vakalar.png")

    for lat, lon, x, y in dark.select("lat", "lon", "x", "y").iter_rows():
        print(f"\nKaranlık aday {lat:.3f}, {lon:.3f}: çekim anında en yakın olabilecek gemiler")
        with pl.Config(tbl_hide_dataframe_shape=True, tbl_cols=-1):
            print(nearest_ships(day, moment, x, y))
    print(f"\nResim: {SCENE_DIR / f'{code}-vakalar.png'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
