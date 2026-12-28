import sys
from datetime import timedelta

import numpy as np
import polars as pl
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.transform import GCPTransformer
from rasterio.windows import Window

from ufuk.config import SCENE_DIR
from ufuk.geo import _to_map, to_velocity, to_xy
from ufuk.scenes import SCENES, inside, scene_day, scene_time, ships_at

SHRINK = 16
CROP = 256


def find_scene(code):
    """Kısa koddan (ör. 9C34) karenin adını ve VV görüntüsünü bulur."""
    name = next(n for n in SCENES if code in n)
    return name, next(SCENE_DIR.glob(f"{name}*/measurement/*-vv-*.tiff"))


def ships_in_scene(day, name):
    """Gemileri son hızlarıyla çekim anının ortasına taşır, kare dışındakileri atar."""
    moment = scene_time(name) + timedelta(seconds=12)
    ships = ships_at(day, moment).with_columns(pl.col("sog", "cog").fill_null(0))
    lat, lon = ships["lat"].to_numpy(), ships["lon"].to_numpy()
    seconds = (moment - ships["ts"]).dt.total_seconds().to_numpy()
    x, y = to_xy(lat, lon)
    vx, vy = to_velocity(lat, lon, ships["sog"].to_numpy(), ships["cog"].to_numpy())
    lon, lat = _to_map.transform(x + vx * seconds, y + vy * seconds, direction="INVERSE")
    ships = ships.with_columns(pl.Series("lon", lon), pl.Series("lat", lat))
    return ships.filter(inside(lon, lat, SCENES[name]))


def to_gray(values):
    """Parlaklığı göze uygun hâle getirir: karekök alır, en parlak %1'i beyaz yapar."""
    values = np.sqrt(values.astype(float))
    top = np.percentile(values[values > 0], 99) if (values > 0).any() else 1
    return Image.fromarray((255 * np.clip(values / top, 0, 1)).astype(np.uint8)).convert("RGB")


def main(code, day=None):
    day = day or scene_day(code)
    name, path = find_scene(code)
    ships = ships_in_scene(day, name)

    with rasterio.open(path) as radar:
        gcps, _ = radar.gcps
        print(f"Boyut: {radar.width:,} x {radar.height:,} piksel, kontrol noktası: {len(gcps)}")
        with GCPTransformer(gcps, tps=True) as transform:
            rows, cols = transform.rowcol(ships["lon"].to_list(), ships["lat"].to_list())
        ships = ships.with_columns(pl.Series("row", rows), pl.Series("col", cols))
        ships = ships.filter(
            pl.col("row").is_between(CROP, radar.height - CROP),
            pl.col("col").is_between(CROP, radar.width - CROP),
        )
        print(f"Görüntünün içine düşen AIS gemisi: {ships.height}")

        shape = (radar.height // SHRINK, radar.width // SHRINK)
        whole = to_gray(radar.read(1, out_shape=shape, resampling=Resampling.average))
        draw = ImageDraw.Draw(whole)
        for row, col in ships.select("row", "col").iter_rows():
            x, y = col / SHRINK, row / SHRINK
            draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline="#ff9d00", width=2)
        whole.save(SCENE_DIR / f"{code}-genel.png")

        big = ships.filter(pl.col("sog") > 1).sort("length", descending=True, nulls_last=True)
        sheet = Image.new("RGB", (1200, 1200))
        for i, ship in enumerate(big.head(9).iter_rows(named=True)):
            window = Window(int(ship["col"]) - CROP // 2, int(ship["row"]) - CROP // 2, CROP, CROP)
            crop = to_gray(radar.read(1, window=window)).resize((400, 400))
            draw = ImageDraw.Draw(crop)
            draw.ellipse([160, 160, 240, 240], outline="#ff9d00", width=2)
            label = f"{ship['name']}  {ship['length'] or 0:.0f} m  {ship['sog']} kn"
            draw.text((10, 8), label, "#ff9d00", font_size=20)
            sheet.paste(crop, (i % 3 * 400, i // 3 * 400))
        sheet.save(SCENE_DIR / f"{code}-gemiler.png")
    print(f"Resimler: {SCENE_DIR}")


if __name__ == "__main__":
    main(*sys.argv[1:])
