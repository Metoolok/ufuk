"""XGBoost: Transformer'ın hatalarına ve hareketin özetine bakıp parçanın tuhaflığını öğrenir."""

import sys

import numpy as np
import torch
import xgboost as xgb

from ufuk.behaviour import GROUPS, SPOILS, features, spoil, windows
from ufuk.config import RUNS_DIR
from ufuk.geo import KNOT
from ufuk.train_behaviour import FILE, WORST, Behaviour, auc, caught, residuals, tensors

RISK_FILE = RUNS_DIR / "risk.json"
LIMITS = RUNS_DIR / "risk-sinir.npy"
PARAMS = {
    "objective": "binary:logistic",
    "max_depth": 4,
    "eta": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "seed": 0,
}
ROUNDS = 200

# Özelliğin adı, insana gösterilecek karşılığı.
COLUMNS = {
    "hata_hız": "hızı beklenenden farklı",
    "hata_hızlanma": "ani hızlanma ya da yavaşlama",
    "hata_dönüş": "beklenmedik dönüşler",
    "hata_yön": "beklenmedik yön değişimi",
    "hata_yol": "gittiği yol beklenenden farklı",
    "yalan": "bildirdiği hız gittiği yolla tutmuyor",
    "tur": "uzun süre aynı yöne dönüyor",
    "toplam_dönüş": "sürekli yön değiştiriyor",
    "duruş": "yolun ortasında duruyor",
    "hız": "bu hız olağan değil",
    "grup": "bu gemi türü için olağan değil",
}


def load_behaviour(device):
    saved = torch.load(FILE, map_location=device, weights_only=True)
    model = Behaviour().to(device)
    model.load_state_dict(saved["model"])
    return model, np.array(saved["scale"])


def summary(raw, info, model, scale, device):
    """Her parça için COLUMNS sırasında bir satır."""
    x, here = features(raw)
    left = residuals(model, *tensors(raw, info), device) / scale
    worst = np.sort(np.log1p(np.nan_to_num(left)), axis=1)[:, -WORST:].mean(axis=1)

    turn = np.arctan2(x[:, :, 2], x[:, :, 3] + 1) * here
    total = np.concatenate([np.zeros((len(x), 1)), np.cumsum(turn, axis=1)], axis=1)
    circling = np.abs(total[:, 15:] - total[:, :-15]).max(axis=1)  # 30 dakikadaki net dönüş

    knots = np.where(here, x[:, :, 0] * 10, np.nan)
    gap = np.where(here, np.abs(x[:, :, 0] - x[:, :, 4]) * 10, 0)
    lie = np.sort(gap, axis=1)[:, -WORST:].mean(axis=1)
    speed = np.nanmedian(knots, axis=1)
    stopped = np.nanmean(knots < 1, axis=1)
    return np.column_stack(
        [worst, lie, circling, np.abs(turn).sum(axis=1), stopped, speed, info[:, 2]]
    ).astype(np.float32)


def matrix(x, y=None):
    return xgb.DMatrix(x, label=y, feature_names=list(COLUMNS))


def examples(day, model, scale, device, count, seed):
    """Normal parçalar ve her türden sahte parçalar. Aynı gemi iki tarafta birden olmaz."""
    rng = np.random.default_rng(seed)
    raw, info = windows(day)
    speed = np.nanmedian(np.hypot(raw[:, :, 3], raw[:, :, 4]), axis=1)
    ships = rng.permutation(np.unique(info[:, 0]))
    clean = np.isin(info[:, 0], ships[: len(ships) // 2])
    normal = rng.permutation(np.flatnonzero(clean))[:count]
    donors = rng.permutation(np.flatnonzero(~clean & (speed > 5 * KNOT)))[: count // 2]
    sets = {"normal": summary(raw[normal], info[normal], model, scale, device)}
    for kind in SPOILS:
        fake = np.stack([spoil(raw[i], kind, rng) for i in donors])
        sets[kind] = summary(fake, info[donors], model, scale, device)
    # Bozulmamış hâlleri de normal sayılır; yoksa model "hızlı giden sahtedir" diye öğrenir.
    sets["normal"] = np.concatenate(
        [sets["normal"], summary(raw[donors], info[donors], model, scale, device)]
    )
    return sets


def fit(sets, without=None):
    kinds = [k for k in sets if k != without]
    x = np.concatenate([sets[k] for k in kinds])
    y = np.concatenate([np.full(len(sets[k]), k != "normal", np.float32) for k in kinds])
    params = PARAMS | {"scale_pos_weight": float((y == 0).sum() / (y == 1).sum())}
    return xgb.train(params, matrix(x, y), ROUNDS)


def raw_score(booster, x):
    return booster.predict(matrix(x), output_margin=True)


def main(train_day, test_day, count=8000):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, scale = load_behaviour(device)
    learn = examples(train_day, model, scale, device, count, seed=1)
    test = examples(test_day, model, scale, device, count, seed=2)
    print("Eğitim:", ", ".join(f"{k} {len(v):,}" for k, v in learn.items()))

    booster = fit(learn)
    alone = {k: v[:, :5].sum(axis=1) for k, v in test.items()}
    scores = {k: raw_score(booster, v) for k, v in test.items()}
    print(f"\n{'':<12} {'yalnız Transformer':>20} {'+ XGBoost':>20} {'türü hiç görmeden':>20}")
    print(f"{'davranış':<12}" + f" {'AUC':>9} {'yakalama':>10}" * 3)
    for kind in SPOILS:
        blind = fit(learn, without=kind)
        pairs = [
            (alone["normal"], alone[kind]),
            (scores["normal"], scores[kind]),
            (raw_score(blind, test["normal"]), raw_score(blind, test[kind])),
        ]
        cells = ""
        for normal, fake in pairs:
            groups = test["normal"][:, -1].astype(int), test[kind][:, -1].astype(int)
            found = 100 * caught(normal, groups[0], fake, groups[1])
            cells += f" {auc(normal, fake):>9.3f} {found:>9.1f}%"
        print(f"{kind:<12}{cells}")
    print("Yakalama: her gemi türünde %1 yanlış alarm varken bulunan sahte oranı")

    parts = booster.predict(matrix(test["normal"]), pred_contribs=True)[:, :-1]
    weights = np.abs(parts).mean(axis=0)
    print("\nKararda en çok ağırlığı olan özellikler (SHAP)")
    for i in np.argsort(-weights)[:6]:
        print(f"  {weights[i]:.2f}  {list(COLUMNS)[i]}")

    # Normal günün puan dağılımı: gerçek gemilerin ne kadar nadir olduğunu buna göre söyleriz.
    raw, info = windows(train_day)
    normal = raw_score(booster, summary(raw, info, model, scale, device))
    limits = np.tile(np.quantile(normal, [0.99, 0.999]), (len(GROUPS), 1))
    for group in range(len(GROUPS)):
        mine = normal[info[:, 2] == group]
        if len(mine) >= 100:
            limits[group] = np.quantile(mine, [0.99, 0.999])
    np.save(LIMITS, limits)
    booster.save_model(RISK_FILE)
    print(f"\nKaydedildi: {RISK_FILE}")


if __name__ == "__main__":
    main(*sys.argv[1:])
