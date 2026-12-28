"""Gerçek Sentinel-1 verisini (OSSDD) parça parça indirir ve modeli onunla eğitir."""

import ctypes
import re
import subprocess
import sys
import tarfile
import time
import zlib
from functools import partial
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from rasterio.io import MemoryFile
from ultralytics import YOLO
from ultralytics.data import build_dataloader
from ultralytics.models.yolo.detect import train as detect_train

from ufuk.config import RUNS_DIR, SSDD_DIR
from ufuk.detect_scene import TILE, to_model_image
from ufuk.evaluate_detector import SMALL, choose_limit, draw_mistakes, match, rates

HUB = "https://huggingface.co"
REPO = "datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset"
OSSDD_DIR = SSDD_DIR.parent.parent / "ossdd"
PIECES = {"train": 15, "val": 2, "test": 4}  # her biri yaklaşık 0,5 GB
OLD = RUNS_DIR / "yolo26s-640" / "weights" / "best.pt"
NEW = RUNS_DIR / "yolo26s-sentinel"


def keep_awake():
    """Betik çalışırken Windows uykuya geçmesin."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def try_again(job, *args, times=10, wait=60):
    """İnternet koparsa bekleyip yeniden dener."""
    for attempt in range(1, times + 1):
        try:
            return job(*args)
        except (requests.RequestException, subprocess.CalledProcessError, OSError) as error:
            print(f"Olmadı ({attempt}/{times}): {error}")
            if attempt == times:
                raise
            time.sleep(wait)


# --- Veri -------------------------------------------------------------------------------


def choose_pieces(split, count):
    """Parçaları baştan sona eşit aralıklarla seçer."""
    answer = requests.get(f"{HUB}/api/{REPO}/tree/main/webdataset/{split}", timeout=60)
    answer.raise_for_status()
    files = sorted((f["path"], f["size"]) for f in answer.json() if f["path"].endswith(".tar"))
    picks = np.linspace(0, len(files) - 1, min(count, len(files))).round().astype(int)
    return [files[i] for i in picks]


def fetch(path, size):
    target = OSSDD_DIR / Path(path).name
    if not target.exists() or target.stat().st_size < size:
        url = f"{HUB}/{REPO}/resolve/main/{path}"
        command = ["curl", "-f", "-L", "-s", "-S", "-C", "-", "-o", str(target), url]
        subprocess.run(command, check=True)
    if target.stat().st_size != size:
        target.unlink()
        raise OSError(f"{target.name} bozuk indi")
    return target


def read_aabb(text):
    """İlk satır gemi sayısı, sonrakiler: sıra, x1, y1, x2, y2, merkez."""
    rows = [re.findall(r"-?\d+\.?\d*", line) for line in text.strip().splitlines()[1:]]
    return np.array([row[1:5] for row in rows if len(row) >= 5], dtype=float).reshape(-1, 4)


def crop_boxes(boxes, left, top):
    """Kutuları kesilen kareye taşır. Yarısından azı içeride kalanı atar."""
    moved = boxes - [left, top, left, top]
    inside = np.clip(moved, 0, TILE)
    area = (moved[:, 2:] - moved[:, :2]).prod(axis=1)
    kept = (inside[:, 2:] - inside[:, :2]).prod(axis=1)
    return inside[kept >= 0.5 * np.maximum(area, 1)]


def save_chip(split, key, band, data, boxes):
    """Taramada kullandığımız biçimin aynısı: 512 piksel, aynı parlaklık ayarı."""
    with MemoryFile(data) as memory, memory.open() as radar:
        values = radar.read(1).astype(float)
    dice = np.random.default_rng(zlib.crc32(f"{key}-{band}".encode()))
    top, left = (int(dice.integers(0, max(side - TILE, 0) + 1)) for side in values.shape)
    values = values[top : top + TILE, left : left + TILE]
    if values.shape != (TILE, TILE) or (values > 0).mean() < 0.05:
        return
    boxes = crop_boxes(boxes, left, top)
    centers, sizes = (boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]
    lines = ["0 " + " ".join(f"{v:.6f}" for v in row) for row in np.hstack([centers, sizes]) / TILE]
    image = OSSDD_DIR / "images" / split / f"{key}-{band}.png"
    label = OSSDD_DIR / "labels" / split / f"{key}-{band}.txt"
    Image.fromarray(to_model_image(values)[:, :, 0]).save(image)
    label.write_text("\n".join(lines), encoding="utf-8")


def convert(piece, split):
    waiting = {}
    with tarfile.open(piece) as archive:
        for member in archive:
            name = Path(member.name).name
            key, _, kind = name.partition(".")
            if kind not in ("vv.tif", "vh.tif", "aabb.txt"):
                continue
            chip = waiting.setdefault(key, {})
            chip[kind] = archive.extractfile(member).read()
            if len(chip) == 3:
                boxes = read_aabb(chip["aabb.txt"].decode("utf-8"))
                for band in ("vv", "vh"):
                    save_chip(split, key, band, chip[f"{band}.tif"], boxes)
                del waiting[key]


def prepare_data():
    done = OSSDD_DIR / "bitti"
    done.mkdir(parents=True, exist_ok=True)
    for split, count in PIECES.items():
        for folder in ("images", "labels"):
            (OSSDD_DIR / folder / split).mkdir(parents=True, exist_ok=True)
        for path, size in try_again(choose_pieces, split, count):
            mark = done / f"{Path(path).name}.txt"
            if mark.exists():
                continue
            start = time.perf_counter()
            piece = try_again(fetch, path, size)
            convert(piece, split)
            piece.unlink()
            mark.write_text("tamam", encoding="utf-8")
            print(f"{piece.name}: {time.perf_counter() - start:.0f} sn")

    lines = [f"path: {OSSDD_DIR.as_posix()}"]
    lines += [f"{split}: images/{split}" for split in PIECES]
    (OSSDD_DIR / "ossdd.yaml").write_text("\n".join([*lines, "names: {0: ship}"]), "utf-8")

    names = {}
    for split in PIECES:
        labels = list((OSSDD_DIR / "labels" / split).glob("*.txt"))
        ships = [len(p.read_text("utf-8").splitlines()) for p in labels]
        names[split] = {p.stem.rsplit("-", 1)[0] for p in labels}
        print(f"{split:<6} {len(ships):>5} görüntü {sum(ships):>6} gemi {ships.count(0):>5} boş")
        print(f"       örnek ad: {min(names[split])}")
    shared = (names["train"] & names["test"]) | (names["val"] & names["test"])
    print(f"Test ile ortak görüntü adı: {len(shared)}")


# --- Eğitim ve kıyas --------------------------------------------------------------------


def train(epochs=60, size=640):
    # Windows'ta "resource already mapped" hatasını önler.
    detect_train.build_dataloader = partial(build_dataloader, pin_memory=False)
    finished, last = NEW / "bitti.txt", NEW / "weights" / "last.pt"
    if finished.exists():
        print("Eğitim zaten bitmiş.")
        return
    if last.exists():
        YOLO(last).train(resume=True)
    else:
        YOLO(OLD).train(
            data=str(OSSDD_DIR / "ossdd.yaml"),
            project=str(NEW.parent),
            name=NEW.name,
            exist_ok=True,
            imgsz=size,
            epochs=epochs,
            patience=15,
            batch=16,
            workers=4,
            seed=0,
            hsv_h=0.0,
            hsv_s=0.0,
            flipud=0.5,
        )
    finished.write_text("tamam", encoding="utf-8")


def read_truth(image):
    """YOLO etiketini köşe koordinatlarına çevirir: x1, y1, x2, y2 (piksel)."""
    label = image.parents[2] / "labels" / image.parent.name / f"{image.stem}.txt"
    rows = [line.split()[1:5] for line in label.read_text("utf-8").splitlines()]
    center = TILE * np.array(rows, dtype=float).reshape(-1, 4)
    return np.hstack([center[:, :2] - center[:, 2:] / 2, center[:, :2] + center[:, 2:] / 2])


def predict(model, split, size=640):
    results = []
    for path in sorted((OSSDD_DIR / "images" / split).glob("*.png")):
        r = model.predict(str(path), imgsz=size, conf=0.01, verbose=False)[0]
        truth = read_truth(path)
        boxes, scores = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        results.append((path, boxes, scores, truth, *match(boxes, scores, truth)))
    return results


def compare():
    """Eski ve yeni modeli, ikisinin de görmediği Sentinel-1 test görüntülerinde ölçer."""
    print(f"\n{'model':<6} {'bant':<5} {'sınır':>6} {'kesinlik':>9} {'yakalama':>9} {'küçük':>7}")
    for label, weights in [("eski", OLD), ("yeni", NEW / "weights" / "best.pt")]:
        model = YOLO(weights)
        limit = choose_limit(predict(model, "val"))
        everything = predict(model, "test")
        for band in ("vv", "vh"):
            results = [r for r in everything if r[0].stem.endswith(band)]
            precision, recall = rates(results, limit)
            truth = np.concatenate([r[3] for r in results])
            found = np.concatenate([r[5] for r in results]) >= limit
            small = np.sqrt((truth[:, 2:] - truth[:, :2]).prod(axis=1)) < SMALL
            print(
                f"{label:<6} {band:<5} {limit:>6.2f} {100 * precision:>8.1f}% "
                f"{100 * recall:>8.1f}% {100 * found[small].mean():>6.1f}%"
            )
    draw_mistakes(everything, limit, NEW / "hatalar.png")
    print(f"Yeni modelin hataları: {NEW / 'hatalar.png'}")


def main():
    keep_awake()
    prepare_data()
    train()
    compare()


if __name__ == "__main__":
    main()
