"""Eğitilmiş modelle bir günü puanlar: hareketi en az tahmin edilebilen gemiler."""

import sys

import numpy as np
import polars as pl
import torch

from ufuk.behaviour import BIN, FEATURES, windows
from ufuk.config import CLEAN_DIR, clean_parquet
from ufuk.train_behaviour import FILE, Behaviour, residuals, tensors, window_score


def score_day(day):
    """Her gemi için en şüpheli 2 saatlik parça, en şaşırtan an ve en şaşırtan özellik."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(FILE, map_location=device, weights_only=True)
    model = Behaviour().to(device)
    model.load_state_dict(saved["model"])
    scale, normal = np.array(saved["scale"]), np.array(saved["normal"])

    raw, info = windows(day)
    left = residuals(model, *tensors(raw, info), device)
    scores = window_score(left, scale)
    steps = np.nan_to_num(left / scale)
    worst = steps.sum(axis=2).argmax(axis=1)
    rows = np.arange(len(raw))
    spot = raw[rows, worst]
    lat, lon = where(day, info[:, 0], info[:, 1] // BIN + worst)
    return (
        pl.DataFrame(
            {
                "mmsi": info[:, 0],
                "start": np.datetime64(day, "us") + info[:, 1] * np.timedelta64(1, "s"),
                "ts": np.datetime64("1970-01-01", "us")
                + spot[:, 0].astype(np.int64) * np.timedelta64(1, "s"),
                "lat": lat,
                "lon": lon,
                "score": scores,
                "rarity": np.interp(scores, normal, np.linspace(0, 1, len(normal))),
                "why": [FEATURES[i] for i in steps[rows, worst].argmax(axis=1)],
            }
        )
        .sort("score", descending=True)
        .unique("mmsi", keep="first", maintain_order=True)
    )


def where(day, mmsi, bins):
    """Verilen gemilerin, verilen 2 dakikalık dilimdeki konumu."""
    asked = pl.DataFrame({"mmsi": mmsi, "bin": bins})
    seconds = pl.col("ts").dt.epoch("s") % 86400
    places = (
        pl.scan_parquet(clean_parquet(day))
        .with_columns((seconds // BIN).alias("bin"))
        .unique(["mmsi", "bin"], keep="first", maintain_order=True)
        .select("mmsi", "bin", "lat", "lon")
        .collect()
    )
    types = {"mmsi": places.schema["mmsi"], "bin": places.schema["bin"]}
    found = asked.cast(types).join(places, on=["mmsi", "bin"], how="left", maintain_order="left")
    return found["lat"].to_numpy(), found["lon"].to_numpy()


def main(day):
    ships = score_day(day)
    out = CLEAN_DIR.parent / f"davranis-{day}.parquet"
    ships.write_parquet(out)
    print(f"{day}: {ships.height} gemi puanlandı")
    print(f"Normal parçaların %99'undan tuhaf: {ships.filter(pl.col('rarity') >= 0.99).height}")
    names = (
        pl.scan_parquet(clean_parquet(day))
        .group_by("mmsi")
        .agg(pl.col("name").drop_nulls().mode().first(), pl.col("ship_type").mode().first())
        .collect()
    )
    ships = ships.with_columns(pl.col("mmsi").cast(names.schema["mmsi"]))
    top = ships.head(20).join(names, on="mmsi", how="left", maintain_order="left")
    print("\nHareketi en tuhaf 20 gemi")
    for row in top.iter_rows(named=True):
        place = f"{row['lat']:.3f}, {row['lon']:.3f}"
        print(f"  {row['score']:>6.1f}  {row['mmsi']}  {row['name'] or '-'} ({row['ship_type']})")
        print(f"          {row['ts']:%H:%M}  {place}  en çok şaşırtan: {row['why']}")
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
