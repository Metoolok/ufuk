"""VV, VH ve ikisinin birleşimini, farklı güven sınırlarıyla karşılaştırır."""

import sys

import numpy as np
import polars as pl
import rasterio
from rasterio.transform import GCPTransformer
from ultralytics import YOLO

from ufuk.config import RUNS_DIR
from ufuk.detect_scene import NEAR, detect, land_mask, nearest, on_land
from ufuk.look_scene import find_scene, ships_in_scene
from ufuk.scenes import scene_day

LIMITS = [0.1, 0.2, 0.3, 0.44]


class Both:
    """İki görüntüyü tek görüntü gibi okutur: her pikselde denize göre daha parlak olanı seçer."""

    def __init__(self, vv, vh):
        self.parts = (vv, vh)
        self.height, self.width = vv.height, vv.width

    def read(self, band, **options):
        images = [part.read(band, **options).astype(float) for part in self.parts]
        images = [i / np.median(i[i > 0]) if (i > 0).any() else i for i in images]
        return np.maximum(*images)


def main(code, day=None):
    day = day or scene_day(code)
    name, vv_path = find_scene(code)
    vh_path = next(vv_path.parent.glob("*-vh-*.tiff"))
    model = YOLO(RUNS_DIR / "yolo26s-640" / "weights" / "best.pt")

    with (
        rasterio.open(vv_path) as vv,
        rasterio.open(vh_path) as vh,
        GCPTransformer(vv.gcps[0], tps=True) as transform,
    ):
        land = land_mask(transform, vv.height, vv.width)
        ships = ships_in_scene(day, name)
        rows, cols = transform.rowcol(ships["lon"].to_list(), ships["lat"].to_list())
        ships = ships.with_columns(pl.Series("row", rows), pl.Series("col", cols)).filter(
            pl.col("row").is_between(0, vv.height - 1), pl.col("col").is_between(0, vv.width - 1)
        )
        ships = ships.filter(~on_land(ships, land))
        big, small = ships.filter(pl.col("length") >= 50), ships.filter(pl.col("length") < 50)

        print("görüntü  sınır   50 m üstü   50 m altı   tespit   AIS'siz")
        for label, radar in [("VV", vv), ("VH", vh), ("VV+VH", Both(vv, vh))]:
            everything = detect(radar, model, land, min(LIMITS))
            for limit in LIMITS:
                targets = everything.filter(pl.col("score") >= limit)
                seen_big = (nearest(big, targets) <= NEAR).sum()
                seen_small = (nearest(small, targets) <= NEAR).sum()
                alone = (nearest(targets, ships) > NEAR).sum()
                print(
                    f"{label:<7} {limit:>6} {seen_big:>7}/{big.height:<3}"
                    f" {seen_small:>7}/{small.height:<3} {targets.height:>7} {alone:>9}"
                )


if __name__ == "__main__":
    main(*sys.argv[1:])
