import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

from ufuk.config import RUNS_DIR, SSDD_YAML
from ufuk.look_ssdd import read_boxes

SMALL = 32


def overlap(box, others):
    """Bir kutunun diğer kutularla IoU değeri: kesişim / birleşim."""
    left_top = np.maximum(box[:2], others[:, :2])
    right_bottom = np.minimum(box[2:], others[:, 2:])
    shared = np.clip(right_bottom - left_top, 0, None).prod(axis=1)
    areas = (others[:, 2:] - others[:, :2]).prod(axis=1)
    return shared / ((box[2:] - box[:2]).prod() + areas - shared)


def match(boxes, scores, truth):
    """Her tahmin doğru mu, her gerçek gemi hangi puanla bulundu? Bulunmayan gemi 0 alır."""
    correct = np.zeros(len(boxes), dtype=bool)
    found = np.zeros(len(truth))
    for i in np.argsort(-scores):
        if len(truth) == 0:
            break
        iou = np.where(found > 0, 0, overlap(boxes[i], truth))
        best = iou.argmax()
        if iou[best] >= 0.5:
            correct[i] = True
            found[best] = scores[i]
    return correct, found


def predict(model, split, size):
    paths = [Path(p) for p in (SSDD_YAML.parent / f"{split}.txt").read_text("utf-8").splitlines()]
    results = []
    for path in paths:
        r = model.predict(str(path), imgsz=size, conf=0.01, verbose=False)[0]
        height, width = r.orig_shape
        center = read_boxes(path, width, height)
        truth = np.hstack([center[:, :2] - center[:, 2:] / 2, center[:, :2] + center[:, 2:] / 2])
        boxes, scores = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        results.append((path, boxes, scores, truth, *match(boxes, scores, truth)))
    return results


def rates(results, limit):
    scores = np.concatenate([r[2] for r in results])
    correct = np.concatenate([r[4] for r in results])
    found = np.concatenate([r[5] for r in results])
    kept = scores >= limit
    return correct[kept].mean() if kept.any() else 0.0, (found >= limit).mean()


def choose_limit(results):
    """Kesinlik ile yakalama oranını birlikte en iyi yapan güven sınırı (en yüksek F1)."""

    def f1(limit):
        precision, recall = rates(results, limit)
        return 2 * precision * recall / (precision + recall + 1e-9)

    return max(np.arange(0.05, 0.95, 0.01), key=f1)


def draw_mistakes(results, limit, out, count=9, size=400):
    def mistakes(r):
        return (r[5] < limit).sum() + ((r[2] >= limit) & ~r[4]).sum()

    sheet = Image.new("RGB", (3 * size, count // 3 * size))
    for i, r in enumerate(sorted(results, key=mistakes, reverse=True)[:count]):
        path, boxes, scores, truth, correct, found = r
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        for box, score in zip(truth, found, strict=True):
            draw.rectangle(
                box.tolist(), outline="#35d07f" if score >= limit else "#ff9d00", width=2
            )
        for box in boxes[(scores >= limit) & ~correct]:
            draw.rectangle(box.tolist(), outline="#ff3b4e", width=2)
        sheet.paste(image.resize((size, size)), (i % 3 * size, i // 3 * size))
    sheet.save(out)


def main(size=640):
    folder = RUNS_DIR / f"yolo26s-{size}"
    model = YOLO(folder / "weights" / "best.pt")

    limit = choose_limit(predict(model, "valid", size))
    results = predict(model, "test", size)
    precision, recall = rates(results, limit)

    found = np.concatenate([r[5] for r in results]) >= limit
    truth = np.concatenate([r[3] for r in results])
    small = np.sqrt((truth[:, 2:] - truth[:, :2]).prod(axis=1)) < SMALL
    alarms = sum(((r[2] >= limit) & ~r[4]).sum() for r in results)

    print(f"Güven sınırı (doğrulamada seçildi): {limit:.2f}")
    print(f"Precision (dediği doğru mu)       : %{100 * precision:.1f}")
    print(f"Recall (gemilerin kaçını buldu)   : %{100 * recall:.1f}")
    print(f"  küçük gemiler (32 px altı)      : %{100 * found[small].mean():.1f} ({small.sum()})")
    print(
        f"  büyük gemiler                   : %{100 * found[~small].mean():.1f} ({(~small).sum()})"
    )
    print(f"Kaçan gemi: {(~found).sum()}, yanlış alarm: {alarms}")

    val = model.val(
        data=str(SSDD_YAML), split="test", imgsz=size, project=str(folder), name="test",
        exist_ok=True, plots=False, verbose=False,
    )  # fmt: skip
    print(f"mAP50: {val.box.map50:.3f}, mAP50-95: {val.box.map:.3f}")

    out = folder / "hatalar.png"
    draw_mistakes(results, limit, out)
    print(f"Hatalar: {out}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
