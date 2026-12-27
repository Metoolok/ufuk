import hashlib
import random

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw

from ufuk.config import SSDD_DIR

SPLITS = ["train", "valid", "test"]
TOTAL = 1160


def read_boxes(image_path, width, height):
    """YOLO etiketini piksele çevirir: her satır x, y, genişlik, yükseklik (merkez)."""
    label = SSDD_DIR / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
    rows = [line.split()[1:5] for line in label.read_text().splitlines() if line.strip()]
    return np.array(rows, dtype=float).reshape(-1, 4) * [width, height, width, height]


def report():
    seen = {}
    for split in SPLITS:
        images = sorted((SSDD_DIR / "images" / split).glob("*.[jp]*g"))
        boxes = []
        for path in images:
            with Image.open(path) as image:
                boxes.append(read_boxes(path, *image.size))
            seen.setdefault(hashlib.md5(path.read_bytes()).hexdigest(), set()).add(split)

        empty = sum(len(b) == 0 for b in boxes)
        side = np.sqrt(np.concatenate(boxes)[:, 2:].prod(axis=1))
        small = 100 * (side < 32).mean()
        print(
            f"{split:<6} {len(images):>4} görüntü, {len(side):>5} gemi, boş {empty}, "
            f"ortanca boy {np.median(side):.0f} px, küçük (32 px altı) %{small:.0f}"
        )

    shared = sum(len(splits) > 1 for splits in seen.values())
    print(f"\nBirden fazla bölümde bulunan aynı görüntü: {shared}")


def draw_samples(count=9, size=400):
    paths = random.Random(1).sample(sorted((SSDD_DIR / "images" / "train").glob("*.[jp]*g")), count)
    sheet = Image.new("RGB", (3 * size, count // 3 * size))
    for i, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        for x, y, w, h in read_boxes(path, *image.size):
            draw.rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], outline="#ff9d00", width=2)
        sheet.paste(image.resize((size, size)), (i % 3 * size, i // 3 * size))
    out = SSDD_DIR.parent / "ornekler.png"
    sheet.save(out)
    print(f"Örnekler: {out}")


if __name__ == "__main__":
    if len(list(SSDD_DIR.glob("images/*/*"))) < TOTAL:
        snapshot_download(
            "dronefreak/SSDD",
            repo_type="dataset",
            allow_patterns="data/*",
            local_dir=SSDD_DIR.parent,
        )
    report()
    draw_samples()
    