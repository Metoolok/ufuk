import sys

import polars as pl

from ufuk.config import clean_parquet
from ufuk.geo import to_xy


def show(day, mmsi, clock, minutes=3):
    center = pl.lit(f"{day} {clock}").str.to_datetime("%Y-%m-%d %H:%M")
    ship = pl.scan_parquet(clean_parquet(day)).filter(pl.col("mmsi") == mmsi).collect()
    x, y = to_xy(ship["lat"].to_numpy(), ship["lon"].to_numpy())

    dx, dy = pl.col("x").diff(), pl.col("y").diff()
    hours = pl.col("ts").diff().dt.total_seconds() / 3600
    table = (
        ship.with_columns(pl.Series("x", x), pl.Series("y", y))
        .with_columns(((dx**2 + dy**2).sqrt() / 1000).round(2).alias("km"))
        .with_columns((pl.col("km") / 1.852 / hours).round(0).alias("gereken_knot"))
        .filter((pl.col("ts") - center).abs() <= pl.duration(minutes=minutes))
        .select(pl.col("ts").dt.time(), "lat", "lon", "sog", "km", "gereken_knot", "name")
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_hide_dataframe_shape=True):
        print(ship["kind"][0], "|", ship["ship_type"].mode().to_list(), "|", ship.height, "mesaj")
        print(table)


if __name__ == "__main__":
    show(sys.argv[1], int(sys.argv[2]), sys.argv[3])
