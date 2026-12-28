"""Gemi bulan modeli ONNX ve TensorRT'ye çevirir, hızını ve doğruluğunu karşılaştırır."""

import os
import sys

os.environ["YOLO_AUTOINSTALL"] = "False"  # ortamdaki paketlere kendiliğinden dokunmasın

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from ufuk.config import MODELS, RUNS_DIR, SSDD_YAML  # noqa: E402

SIZE = 640
WARMUP = 20


def exported(weights, form, device):
    """Çevrilmiş dosya varsa onu kullanır, yoksa üretir."""
    path = weights.with_suffix({"onnx": ".onnx", "engine": ".engine"}[form])
    if not path.exists() or path.stat().st_mtime < weights.stat().st_mtime:
        YOLO(weights).export(format=form, imgsz=SIZE, device=device, simplify=True)
    return path


def speed(model, images, device, quantize):
    """Tek görüntünün modelden geçme süresi (ms). İlk turlar ısınma sayılır, ölçülmez."""
    order = [images[i % len(images)] for i in range(WARMUP + 200)]
    times = [
        model.predict(path, imgsz=SIZE, device=device, quantize=quantize, verbose=False)[0]
        .speed["inference"]
        for path in order
    ]  # fmt: skip
    return float(np.median(times[WARMUP:]))


def accuracy(model, device, quantize):
    result = model.val(
        data=str(SSDD_YAML), split="test", imgsz=SIZE, batch=1, device=device, quantize=quantize,
        project=str(RUNS_DIR / "hiz"), name="val", exist_ok=True, plots=False, verbose=False,
    )  # fmt: skip
    return result.box.map50, result.box.map


def main(only=""):
    weights = Path(MODELS[0])
    images = (SSDD_YAML.parent / "test.txt").read_text("utf-8").splitlines()
    ways = [
        ("PyTorch, işlemci", None, "cpu", None),
        ("ONNX, işlemci", "onnx", "cpu", None),
    ]
    if torch.cuda.is_available():
        ways += [
            ("PyTorch, ekran kartı", None, 0, None),
            ("PyTorch FP16, ekran kartı", None, 0, 16),
            ("TensorRT, ekran kartı", "engine", 0, None),
        ]
    rows = []
    for name, form, device, quantize in ways:
        if only and only.lower() not in name.lower():
            continue
        try:
            path = exported(weights, form, device) if form else weights
            ms = speed(YOLO(path, task="detect"), images, device, quantize)
            rows.append((name, ms, *accuracy(YOLO(path, task="detect"), device, quantize)))
        except Exception as error:  # biri çalışmazsa ötekiler yine ölçülsün
            print(f"\n{name} ölçülemedi: {type(error).__name__}: {error}")

    print(f"\n{'yöntem':<28} {'ms/görüntü':>10} {'FPS':>7} {'mAP50':>7} {'mAP50-95':>9}")
    for name, ms, map50, map95 in rows:
        print(f"{name:<28} {ms:>10.2f} {1000 / ms:>7.0f} {map50:>7.3f} {map95:>9.3f}")
    print("Süre yalnızca modelin kendisi içindir, resmi okuma ve kutuları ayıklama hariç.")


if __name__ == "__main__":
    main(*sys.argv[1:])
