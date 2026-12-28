"""Normal gemi davranışını öğrenen Transformer: adımları gizler, modelden tahmin etmesini ister.

Model her tahminle birlikte ne kadar emin olduğunu da söyler. Böylece sürekli manevra yapan
kılavuz botu ile düz giden yük gemisi aynı ölçüyle yargılanmaz.
"""

import sys
import time

import numpy as np
import torch
from torch import nn

from ufuk.behaviour import FEATURES, GROUPS, SPOILS, STEPS, features, spoil, windows
from ufuk.config import RUNS_DIR
from ufuk.geo import KNOT
from ufuk.train_sentinel import keep_awake

FOLDS = 5  # her adım, 5 turdan birinde gizlenir
LEAST = 0.02  # tahmin edilen belirsizlik bunun altına inemez
WORST = 6  # parçanın puanı, en kötü 6 adımın ortalaması
FILE = RUNS_DIR / "davranis.pt"


class Behaviour(nn.Module):
    def __init__(self, width=128, heads=4, layers=4):
        super().__init__()
        self.input = nn.Linear(len(FEATURES) + 1, width)
        self.place = nn.Parameter(0.02 * torch.randn(STEPS, width))
        self.group = nn.Embedding(len(GROUPS), width)
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, dropout=0.1, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.output = nn.Linear(width, 2 * len(FEATURES))

    def forward(self, x, here, hidden, group):
        seen = here & ~hidden
        x = torch.cat([x * seen[..., None], seen[..., None].float()], dim=2)
        x = self.input(x) + self.place + self.group(group)[:, None]
        guess, spread = self.output(self.encoder(x, src_key_padding_mask=~here)).chunk(2, dim=2)
        return guess, nn.functional.softplus(spread) + LEAST


def neighbours_too(hidden):
    """Özellikler komşu adımdan hesaplandığı için gizlenen adımın sağı da gizlenir."""
    return hidden | torch.roll(hidden, 1, dims=1)


def surprise(guess, spread, x):
    """Laplace dağılımına göre şaşkınlık. Emin olup yanılmak pahalıdır."""
    return (guess - x).abs() / spread + torch.log(spread)


def train(model, x, here, group, val, device, epochs, seed=0):
    torch.manual_seed(seed)
    best = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    batch = 256
    total = epochs * (len(x) // batch + 1)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, 2e-3, total_steps=total)
    for epoch in range(1, epochs + 1):
        model.train()
        start, losses = time.perf_counter(), []
        for part in torch.randperm(len(x)).split(batch):
            a, h, g = (t[part].to(device) for t in (x, here, group))
            hidden = neighbours_too(torch.rand(h.shape, device=device) < 0.15)
            loss = surprise(*model(a, h, hidden, g), a)[hidden & h].mean()
            best.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            best.step()
            plan.step()
            losses.append(loss.item())
        check = float(np.nanmean(residuals(model, *val, device, surprise)))
        seconds = time.perf_counter() - start
        line = f"eğitim {np.mean(losses):.4f}  doğrulama {check:.4f}  {seconds:.0f} sn"
        print(f"tur {epoch:>2}/{epochs}  {line}")


@torch.no_grad()
def residuals(model, x, here, group, device, measure=None):
    """Her adımı, kendisini görmeden tahmin ettirir. Hata, modelin kendi belirsizliğine bölünür."""
    measure = measure or (lambda guess, spread, x: (guess - x).abs() / spread)
    model.eval()
    out = []
    for part in torch.arange(len(x)).split(512):
        a, h, g = (t[part].to(device) for t in (x, here, group))
        result = torch.full_like(a, float("nan"))
        for fold in range(FOLDS):
            target = (torch.arange(STEPS, device=device) % FOLDS == fold).expand_as(h)
            guess, spread = model(a, h, neighbours_too(target), g)
            keep = target & h
            result[keep] = measure(guess, spread, a)[keep]
        out.append(result.cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, STEPS, len(FEATURES)))


def simple(x, here):
    """Karşılaştırma için basit yöntem: her adımı iki komşusunun ortalamasıyla tahmin eder."""
    middle = (x[:, :-2] + x[:, 2:]) / 2
    result = np.full(x.shape, np.nan)
    result[:, 1:-1] = np.abs(x[:, 1:-1] - middle)
    ok = here.copy()
    ok[:, 1:-1] &= here[:, :-2] & here[:, 2:]
    result[~ok] = np.nan
    return result


def window_score(result, scale):
    """En kötü adımların ortalaması. Özellikler normaldeki hatalarına bölünüp toplanır."""
    # Logaritma, tek bir bozuk mesajın uzun süren tuhaf bir hareketi bastırmasını önler.
    steps = np.log1p(np.nan_to_num((result / scale).sum(axis=2), nan=0.0))
    return np.sort(steps, axis=1)[:, -WORST:].mean(axis=1)


def auc(normal, strange):
    """Rastgele bir sahte parça, rastgele bir normal parçadan yüksek puan alır mı?"""
    values = np.concatenate([normal, strange])
    order = np.empty(len(values))
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    order = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    ranks = order[len(normal) :].sum() - len(strange) * (len(strange) + 1) / 2
    return ranks / (len(normal) * len(strange))


def caught(normal, normal_group, fake, fake_group, quantile=0.99):
    """Her gemi grubunun kendi %1 alarm sınırıyla yakalanan sahte oranı."""
    limits = np.full(len(GROUPS), np.quantile(normal, quantile))
    for group in range(len(GROUPS)):
        mine = normal[normal_group == group]
        if len(mine) >= 100:
            limits[group] = np.quantile(mine, quantile)
    return (fake > limits[fake_group]).mean()


def tensors(raw, info):
    x, here = features(raw)
    return torch.from_numpy(x), torch.from_numpy(here), torch.from_numpy(info[:, 2])


def evaluate(model, raw, info, scales, device, count=2000):
    """Hiç görülmemiş günde, seyirdeki parçalara sahte davranış ekler, ayırt ediyor mu bakar."""
    rng = np.random.default_rng(7)
    speed = np.nanmedian(np.hypot(raw[:, :, 3], raw[:, :, 4]), axis=1)
    cruising = rng.permutation(np.flatnonzero(speed > 5 * KNOT))
    half = min(count, len(cruising) // 2)
    normal, donors = cruising[:half], cruising[half : 2 * half]

    def both(part, who):
        x, here, group = tensors(part, info[who])
        learned = window_score(residuals(model, x, here, group, device), scales[0])
        return learned, window_score(simple(x.numpy(), here.numpy()), scales[1])

    base = both(raw[normal], normal)
    groups = info[normal, 2], info[donors, 2]
    print(f"\nTest: {half} normal, her türden {half} sahte parça")
    print(f"{'':<12} {'Transformer':>22} {'basit yöntem':>22}")
    print(f"{'davranış':<12} {'AUC':>10} {'yakalama':>11} {'AUC':>10} {'yakalama':>11}")
    for kind in SPOILS:
        fake = both(np.stack([spoil(raw[i], kind, rng) for i in donors]), donors)
        cells = [
            f"{auc(b, f):>10.3f} {100 * caught(b, groups[0], f, groups[1]):>10.1f}%"
            for b, f in zip(base, fake, strict=True)
        ]
        print(f"{kind:<12} {cells[0]} {cells[1]}")
    print("Yakalama: her gemi türünde %1 yanlış alarm varken bulunan sahte oranı")


def main(train_days, val_day, test_day, epochs=40):
    keep_awake()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = [windows(day) for day in train_days]
    raw, info = (np.concatenate(p) for p in zip(*parts, strict=True))
    val, test = windows(val_day), windows(test_day)
    print(
        f"Eğitim: {len(raw):,} parça, doğrulama: {len(val[0]):,}, test: {len(test[0]):,} ({device})"
    )

    model = Behaviour().to(device)
    val_set = tensors(*val)
    train(model, *tensors(raw, info), val_set, device, epochs)

    left = residuals(model, *val_set, device)
    learned = np.nanmean(left, axis=(0, 1)) + 1e-3
    normal = np.quantile(window_score(left, learned), np.linspace(0, 1, 1001))
    plain = np.nanmean(simple(val_set[0].numpy(), val_set[1].numpy()), axis=(0, 1)) + 1e-3
    FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "scale": learned.tolist(), "normal": normal.tolist()}, FILE
    )
    evaluate(model, *test, (learned, plain), device)
    print(f"\nKaydedildi: {FILE}")


if __name__ == "__main__":
    *days, val_day, test_day = sys.argv[1:]
    main(days, val_day, test_day)
