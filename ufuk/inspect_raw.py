import sys

import polars as pl

from ufuk.config import raw_csv

TYPES = {
    "MMSI": pl.Int64,
    "Latitude": pl.Float64,
    "Longitude": pl.Float64,
    "SOG": pl.Float64,
}


def main(day: str) -> None:
    path = raw_csv(day)

    with open(path, encoding="utf-8", errors="replace") as f:
        for _ in range(3):
            print(f.readline().strip())

    df = (
        pl.scan_csv(path, schema_overrides=TYPES)
        .rename({"# Timestamp": "ts", "Type of mobile": "kind"})
        .select("ts", "kind", "MMSI", "Latitude", "Longitude", "SOG")
        .collect(engine="streaming")
    )

    bad_position = (pl.col("Latitude").abs() > 90) | (pl.col("Longitude").abs() > 180)

    print(f"\nSatır sayısı     : {df.height:,}")
    print(f"Farklı MMSI      : {df['MMSI'].n_unique():,}")
    print(f"İmkânsız konum   : {df.filter(bad_position).height:,}")
    print(f"Hızı boş satır   : {df['SOG'].null_count():,}")
    print(f"Tekrar eden satır: {df.height - df.n_unique(['ts', 'MMSI']):,}")
    print(f"Bellekteki boyut : {df.estimated_size('gb'):.2f} GB")
    print(df["kind"].value_counts(sort=True))


if __name__ == "__main__":
    main(sys.argv[1])
