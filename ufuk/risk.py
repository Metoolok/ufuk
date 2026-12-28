"""Kuralları ve davranış modelini tek puanda birleştirir (0-100). Her puanın gerekçesi vardır."""

import json
import sys

import numpy as np
import polars as pl
import torch
import xgboost as xgb

from ufuk.anomalies import WEIGHTS, find
from ufuk.behaviour import BIN, STEPS, windows
from ufuk.config import clean_parquet, risk_file
from ufuk.habits import HABITS, Coast
from ufuk.records import risk_points
from ufuk.train_risk import (
    COLUMNS,
    LIMITS,
    RISK_FILE,
    load_behaviour,
    matrix,
    raw_score,
    summary,
)

MODEL_WEIGHT = 0.4  # model tek başına en fazla 40 puan verebilir
REVIEW, WATCH = 60, 30


def level(points):
    return "incele" if points >= REVIEW else "izle" if points >= WATCH else "düşük"


def rule_reasons(events):
    """Kural olayları: {mmsi: [gerekçe, ...]}"""
    found = {}
    for row in events.iter_rows(named=True):
        weight, full = WEIGHTS[row["kind"]]
        found.setdefault(row["mmsi"], []).append(
            {
                "kind": row["kind"],
                "t": int(epoch(row["end"])),
                "text": row["reason"],
                "weight": round(weight * min(row["value"] / full, 1), 3),
            }
        )
    return found


def epoch(moment):
    return (np.datetime64(moment, "s") - np.datetime64(0, "s")).astype(int)


def model_reasons(day):
    """Davranış modelinin nadir bulduğu parçalar. Gerekçe, SHAP'ın en çok katkı verdiği özellik."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    booster = xgb.Booster(model_file=RISK_FILE)
    raw, info = windows(day)
    x = summary(raw, info, *load_behaviour(device), device)
    scores = raw_score(booster, x)
    low, high = np.load(LIMITS)[info[:, 2]].T
    strange = np.flatnonzero(scores > low)
    found = {}
    if len(strange) == 0:
        return found
    parts = booster.predict(matrix(x[strange]), pred_contribs=True)[:, :-1]
    texts = list(COLUMNS.values())
    for i, part in zip(strange, parts, strict=True):
        share = min((scores[i] - low[i]) / max(high[i] - low[i], 1e-6), 1)
        why = [texts[j] for j in np.argsort(-part)[:2] if part[j] > 0]
        found.setdefault(int(info[i, 0]), []).append(
            {
                "kind": "davranış",
                "t": int(epoch(day) + info[i, 1] + STEPS * BIN),
                "text": "son 2 saat: " + ", ".join(why),
                "weight": round(MODEL_WEIGHT * (0.5 + 0.5 * share), 3),
            }
        )
    return found


def assess(day):
    rules = rule_reasons(find(day, pl.read_parquet(HABITS), Coast()))
    model = model_reasons(day)
    names = (
        pl.scan_parquet(clean_parquet(day))
        .group_by("mmsi")
        .agg(pl.col("name").drop_nulls().mode().first(), pl.col("ship_type").mode().first())
        .collect()
    )
    about = {m: (name, kind) for m, name, kind in names.iter_rows()}
    rows = []
    for mmsi in rules.keys() | model.keys():
        reasons = sorted(rules.get(mmsi, []) + model.get(mmsi, []), key=lambda r: r["t"])
        rows.append(
            (mmsi, *about[mmsi], risk_points(reasons), json.dumps(reasons, ensure_ascii=False))
        )
    schema = {"mmsi": pl.Int64, "name": pl.String, "type": pl.String}
    schema |= {"points": pl.Int64, "reasons": pl.String}
    return pl.DataFrame(rows, schema=schema, orient="row").sort(
        ["points", "mmsi"], descending=[True, False]
    )


def main(day):
    ships = assess(day)
    ships.write_parquet(risk_file(day))
    print(f"{day}: {ships.height} gemide en az bir gerekçe var")
    print(f"  incele ({REVIEW}+)  : {ships.filter(pl.col('points') >= REVIEW).height}")
    watch = ships.filter(pl.col("points").is_between(WATCH, REVIEW, closed="left"))
    print(f"  izle ({WATCH}-{REVIEW - 1})  : {watch.height}")
    print("\nPuanı en yüksek 20 gemi")
    for mmsi, name, kind, points, reasons in ships.head(20).iter_rows():
        print(f"  {points:>3}  {mmsi}  {name or '-'} ({kind})")
        shown = {}
        for reason in sorted(json.loads(reasons), key=lambda r: -r["weight"]):
            shown.setdefault(reason["kind"], reason)
        for reason in shown.values():
            clock = np.datetime64(reason["t"], "s").item()
            print(f"         {clock:%H:%M}  {reason['kind']}: {reason['text']}")
    print(f"\nKaydedildi: {risk_file(day)}")


if __name__ == "__main__":
    main(sys.argv[1])
