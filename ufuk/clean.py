import sys
import time

import polars as pl

from ufuk.config import clean_parquet, raw_csv

COLUMNS = {
    "# Timestamp": "ts",
    "MMSI": "mmsi",
    "Type of mobile": "kind",
    "Latitude": "lat",
    "Longitude": "lon",
    "SOG": "sog",
    "COG": "cog",
    "Heading": "heading",
    "Name": "name",
    "Ship type": "ship_type",
    "Length": "length",
}
NUMBERS = ["Latitude", "Longitude", "SOG", "COG", "Heading", "Length"]


def read_raw(path) -> pl.DataFrame:
    types = {"MMSI": pl.Int64} | {c: pl.Float64 for c in NUMBERS}
    return (
        pl.scan_csv(path, schema_overrides=types)
        .select(COLUMNS.keys())
        .rename(COLUMNS)
        .with_columns(pl.col("ts").str.to_datetime("%d/%m/%Y %H:%M:%S"))
        .collect(engine="streaming")
    )


def keep_ships(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(
        pl.col("kind").is_in(["Class A", "Class B"]),
        pl.col("mmsi").is_between(200_000_000, 799_999_999),
    )


def drop_bad_positions(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(
        pl.col("lat").is_between(-90, 90),
        pl.col("lon").is_between(-180, 180),
    )


def drop_repeats(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort("mmsi", "ts", pl.col("sog").is_null(), maintain_order=True).unique(
        ["mmsi", "ts"], keep="first", maintain_order=True
    )


def blank_unknowns(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col("sog") < 102.3).then("sog").alias("sog"),
        pl.when(pl.col("cog") < 360).then("cog").alias("cog"),
        pl.when(pl.col("heading") < 360).then("heading").alias("heading"),
    )


STEPS = [keep_ships, drop_bad_positions, blank_unknowns, drop_repeats]


def clean(df: pl.DataFrame, verbose: bool = False) -> pl.DataFrame:
    for step in STEPS:
        before = df.height
        df = step(df)
        if verbose:
            print(f"{step.__name__:<20} silinen: {before - df.height:>10,}")
    return df


def main(day: str) -> None:
    start = time.perf_counter()
    df = clean(read_raw(raw_csv(day)), verbose=True)

    out = clean_parquet(day)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)

    in_region = pl.col("lat").is_between(53, 60) & pl.col("lon").is_between(3, 18)
    csv_mb = raw_csv(day).stat().st_size / 1e6
    parquet_mb = out.stat().st_size / 1e6

    print(f"\nKalan satır     : {df.height:,}")
    print(f"Gemi sayısı     : {df['mmsi'].n_unique():,}")
    print(f"Bölge dışı konum: {df.filter(~in_region).height:,}")
    print(f"CSV → Parquet   : {csv_mb:,.0f} MB → {parquet_mb:,.0f} MB")
    print(f"Süre            : {time.perf_counter() - start:.0f} sn")


if __name__ == "__main__":
    main(sys.argv[1])
