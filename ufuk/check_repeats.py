import sys

import polars as pl

from ufuk.clean import drop_bad_positions, keep_ships, read_raw
from ufuk.config import raw_csv

METERS_PER_DEGREE = 111_320


def main(day: str) -> None:
    df = drop_bad_positions(keep_ships(read_raw(raw_csv(day))))

    lat_gap = (pl.col("lat").max() - pl.col("lat").min()) * METERS_PER_DEGREE
    lon_gap = (pl.col("lon").max() - pl.col("lon").min()) * METERS_PER_DEGREE
    shrink = pl.col("lat").mean().radians().cos()

    groups = (
        df.group_by("mmsi", "ts")
        .agg(pl.len().alias("n"), (lat_gap**2 + (lon_gap * shrink) ** 2).sqrt().alias("gap_m"))
        .filter(pl.col("n") > 1)
    )

    total = groups.height
    print(f"Tekrarlı (gemi, saniye) sayısı: {total:,}")
    for label, rule in {
        "aynı nokta (1 m altı)": pl.col("gap_m") < 1,
        "1 - 100 m": pl.col("gap_m").is_between(1, 100, closed="left"),
        "100 m - 1 km": pl.col("gap_m").is_between(100, 1000, closed="left"),
        "1 km ve üstü": pl.col("gap_m") >= 1000,
    }.items():
        count = groups.filter(rule).height
        print(f"  {label:<22} {count:>10,}  %{100 * count / total:.2f}")

    far = groups.filter(pl.col("gap_m") >= 1000)
    print(f"\n1 km üstü fark görülen gemi sayısı: {far['mmsi'].n_unique():,}")
    print(far.group_by("mmsi").agg(pl.len().alias("kez"), pl.col("gap_m").max()).top_k(5, by="kez"))


if __name__ == "__main__":
    main(sys.argv[1])
