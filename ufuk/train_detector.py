import sys

from ultralytics import YOLO

from ufuk.config import RUNS_DIR, SSDD_YAML


def main(size=640, epochs=100):
    model = YOLO("yolo26s.pt")
    model.train(
        data=str(SSDD_YAML),
        project=str(RUNS_DIR),
        name=f"yolo26s-{size}",
        exist_ok=True,
        imgsz=size,
        epochs=epochs,
        patience=25,
        batch=16,
        workers=4,
        seed=0,
        hsv_h=0.0,
        hsv_s=0.0,
        flipud=0.5,
    )


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
