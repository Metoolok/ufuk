"""AIS istasyonları nereyi iyi duyuyor? AIS'siz tespitleri buna göre sorgular."""

import sys

import polars as pl

from ufuk.config import SCENE_DIR, clean_parquet
from ufuk.detect_scene import NEAR
from ufuk.scenes import scene_day


def cell(lon, lat):
    """Yaklaşık 11 x 12 km'lik karenin numarası."""
    cx = (lon / 0.2).floor().cast(pl.Int32)
    cy = (lat / 0.1).floor().cast(pl.Int32)
    return cx.alias("cx"), cy.alias("cy")


def coverage(day):
    """Her karede gün boyu duyulan seyir hâlindeki Class A gemi sayısı ve mesaj aralığı."""
    return (
        pl.scan_parquet(clean_parquet(day))
        .filter(pl.col("kind") == "Class A", pl.col("sog") > 3)
        .sort("mmsi", "ts")
        .with_columns(pl.col("ts").diff().over("mmsi").dt.total_seconds().alias("gap"))
        .with_columns(*cell(pl.col("lon"), pl.col("lat")))
        .group_by("cx", "cy")
        .agg(
            pl.col("mmsi").n_unique().alias("gemi"),
            pl.col("gap").median().alias("aralik_sn"),
            pl.col("gap").quantile(0.95).alias("aralik95_sn"),
        )
        .collect()
    )


def main(code, day=None):
    day = day or scene_day(code)
    targets = pl.read_parquet(SCENE_DIR / f"{code}-tespit.parquet")
    alone = targets.filter(pl.col("ais_m") > NEAR).with_columns(*cell(pl.col("lon"), pl.col("lat")))
    table = (
        alone.join(coverage(day), on=["cx", "cy"], how="left")
        .sort("size", descending=True)
        .select(
            pl.col("lat").round(3),
            pl.col("lon").round(3),
            pl.col("size").round(0).alias("boy_m"),
            pl.col("score").round(2).alias("guven"),
            (pl.col("ais_m") / 1000).round(1).alias("en_yakin_ais_km"),
            pl.col("gemi").fill_null(0),
            "aralik_sn",
            "aralik95_sn",
        )
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=140, tbl_hide_dataframe_shape=True):
        print(table)


if __name__ == "__main__":
    main(*sys.argv[1:])
