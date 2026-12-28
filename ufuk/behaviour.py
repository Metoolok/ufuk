"""Gemi hareketini 2 saatlik parçalara böler, model için özelliklere çevirir."""

import numpy as np
import polars as pl

from ufuk.config import clean_parquet
from ufuk.geo import KNOT, to_velocity, to_xy
from ufuk.groups import SERVICE
from ufuk.habits import IN_REGION

BIN = 120  # saniye
STEPS = 60  # bir parça 2 saat
STRIDE = 30  # parçalar yarı yarıya üst üste biner
PRESENT = 0.7  # adımların en az bu kadarı dolu olmalı
GROUPS = ["yük", "balıkçı", "yolcu", "hızlı yolcu", "hizmet", "gezinti", "diğer"]
KIND_GROUP = {
    "Cargo": "yük",
    "Tanker": "yük",
    "Fishing": "balıkçı",
    "Passenger": "yolcu",
    "HSC": "hızlı yolcu",
    "Sailing": "gezinti",
    "Pleasure": "gezinti",
} | {kind: "hizmet" for kind in SERVICE}
FEATURES = ["hız", "hızlanma", "dönüş (sin)", "dönüş (cos)", "gerçek hız"]


def windows(day):
    """Ham parçalar: x, y (metre), vx, vy (m/s) ve hangi adımların dolu olduğu."""
    ships = (
        pl.scan_parquet(clean_parquet(day))
        .filter(IN_REGION, pl.col("sog").is_not_null(), pl.col("cog").is_not_null())
        .with_columns((pl.col("ts").dt.epoch("s") % 86400 // BIN).alias("bin"))
        .unique(["mmsi", "bin"], keep="first", maintain_order=True)
        .select(
            "mmsi",
            "bin",
            pl.col("ts").dt.epoch("s").alias("t"),
            "lat",
            "lon",
            "sog",
            "cog",
            "ship_type",
        )
        .collect()
    )
    lat, lon = ships["lat"].to_numpy(), ships["lon"].to_numpy()
    x, y = to_xy(lat, lon)
    vx, vy = to_velocity(lat, lon, ships["sog"].to_numpy(), ships["cog"].to_numpy())
    ships = ships.with_columns(
        *(pl.Series(n, v) for n, v in [("x", x), ("y", y), ("vx", vx), ("vy", vy)])
    )

    raw, info = [], []
    for (mmsi,), part in ships.group_by("mmsi", maintain_order=True):
        full = np.full((86400 // BIN, 5), np.nan)
        full[part["bin"].to_numpy()] = part.select("t", "x", "y", "vx", "vy").to_numpy()
        kinds = part["ship_type"].drop_nulls().mode()
        group = GROUPS.index(KIND_GROUP.get(kinds[0] if len(kinds) else None, "diğer"))
        for start in range(0, len(full) - STEPS + 1, STRIDE):
            piece = full[start : start + STEPS]
            here = ~np.isnan(piece[:, 0])
            if here.mean() < PRESENT or not here[0]:
                continue
            if (np.hypot(piece[here, 3], piece[here, 4]) > KNOT).mean() < 0.3:
                continue  # limanda yatan gemiden davranış öğrenilmez
            raw.append(piece)
            info.append((mmsi, start * BIN, group))
    return np.array(raw).reshape(-1, STEPS, 5), np.array(info, dtype=np.int64).reshape(-1, 3)


def features(raw):
    """Konumdan bağımsız özellikler: hız, hızlanma, dönüş ve gidilen yoldan hesaplanan hız."""
    here = ~np.isnan(raw[:, :, 0])
    index = np.where(here, np.arange(STEPS), 0)
    index = np.maximum.accumulate(index, axis=1)
    filled = np.take_along_axis(raw, index[:, :, None], axis=1)
    before = np.concatenate([filled[:, :1], filled[:, :-1]], axis=1)

    gap = np.maximum(filled[:, :, 0] - before[:, :, 0], 1)
    speed = np.hypot(filled[:, :, 3], filled[:, :, 4])
    speed0 = np.hypot(before[:, :, 3], before[:, :, 4])
    moved = np.hypot(filled[:, :, 1] - before[:, :, 1], filled[:, :, 2] - before[:, :, 2]) / gap
    turn = np.arctan2(filled[:, :, 3], filled[:, :, 4]) - np.arctan2(
        before[:, :, 3], before[:, :, 4]
    )
    turn = np.where(np.minimum(speed, speed0) > KNOT, turn, 0)
    moved[:, 0] = speed[:, 0]

    unit = 10 * KNOT
    out = np.stack(
        [speed / unit, (speed - speed0) / (unit / 2), np.sin(turn), np.cos(turn) - 1, moved / unit],
        axis=2,
    )
    out = np.clip(out, -4, 4).astype(np.float32)
    out[~here] = 0
    return out, here


# --- Bilerek bozulan rotalar ------------------------------------------------------------


def retrace(raw, first, speed, course):
    """first adımından sonra konumu yeni hız ve yöne göre baştan hesaplar."""
    out = raw.copy()
    vx, vy = speed * np.sin(course), speed * np.cos(course)
    seen = np.flatnonzero(~np.isnan(raw[:, 0]))
    for a, b in zip(seen[:-1], seen[1:], strict=True):
        if b < first:
            continue
        gap = raw[b, 0] - raw[a, 0]
        out[b, 1] = out[a, 1] + (vx[a] + vx[b]) / 2 * gap
        out[b, 2] = out[a, 2] + (vy[a] + vy[b]) / 2 * gap
        out[b, 3], out[b, 4] = vx[b], vy[b]
    return out


def spoil(raw, kind, rng):
    """Normal bir parçaya sahte davranış ekler."""
    speed, course = np.hypot(raw[:, 3], raw[:, 4]), np.arctan2(raw[:, 3], raw[:, 4])
    length = int(rng.integers(12, 25))
    first = int(rng.integers(8, STEPS - length - 4))
    span = np.arange(first, first + length)
    if kind == "zikzak":
        course[span] += np.radians(rng.uniform(35, 60)) * np.where((span // 3) % 2, 1, -1)
    elif kind == "ani duruş":
        speed[span] = rng.uniform(0.1, 0.8) * KNOT
    elif kind == "daire":
        course[span] += 2 * np.pi * np.arange(length) / rng.uniform(8, 14)
    else:  # hız yalanı: bildirilen hız değişir, gidilen yol değişmez
        out = raw.copy()
        out[span, 3:] *= rng.uniform(1.4, 1.8)
        return out
    return retrace(raw, first, speed, course)


SPOILS = ["zikzak", "ani duruş", "daire", "hız yalanı"]
