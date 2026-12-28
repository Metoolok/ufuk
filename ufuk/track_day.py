import sys
import time
from collections import Counter
from datetime import UTC, datetime

import polars as pl

from ufuk.config import clean_parquet
from ufuk.geo import to_velocity, to_xy
from ufuk.tracker import Tracker


def load_messages(day, first_hour, last_hour):
    df = (
        pl.scan_parquet(clean_parquet(day))
        .filter(pl.col("ts").dt.hour().is_between(first_hour, last_hour, closed="left"))
        .select(
            "mmsi", pl.col("ts").dt.epoch("s").alias("t"), "lat", "lon", "sog", "cog", "ship_type"
        )
        .sort("t")
        .collect()
    )
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    x, y = to_xy(lat, lon)
    vx, vy = to_velocity(lat, lon, df["sog"].to_numpy(), df["cog"].to_numpy())
    return zip(
        df["mmsi"].to_list(),
        df["t"].to_list(),
        x.tolist(),
        y.tolist(),
        vx.tolist(),
        vy.tolist(),
        df["ship_type"].to_list(),
        strict=True,
    )


def main(day, first_hour=12, last_hour=14):
    messages = list(load_messages(day, first_hour, last_hour))
    tracker = Tracker()

    start = time.perf_counter()
    accepted = sum(tracker.feed(*message) for message in messages)
    seconds = time.perf_counter() - start

    print(f"Mesaj          : {len(messages):,}")
    print(f"Takip edilen   : {len(tracker.tracks):,} gemi")
    print(f"Filtreye giren : %{100 * accepted / len(messages):.3f}")
    print(f"Hız            : {len(messages) / seconds:,.0f} mesaj/sn")

    print("\nOlaylar")
    for kind, count in Counter(e[2] for e in tracker.events).most_common():
        ships = len({e[1] for e in tracker.events if e[2] == kind})
        print(f"  {kind:<15} {count:>6} kez, {ships:>4} gemi")

    print("\nEn çok sıçrayan 5 gemi")
    jumps = [e for e in tracker.events if e[2] in ("sıçrama", "yer değişti")]
    for mmsi, count in Counter(e[1] for e in jumps).most_common(5):
        t, _, _, distance = max((e for e in jumps if e[1] == mmsi), key=lambda e: e[3])
        clock = datetime.fromtimestamp(t, UTC).strftime("%H:%M:%S")
        print(f"  {mmsi}  {count:>5} kez, en büyüğü {distance / 1000:,.1f} km ({clock})")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
