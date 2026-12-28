import hashlib
from pathlib import Path

from ufuk.config import SSDD_DIR, SSDD_YAML

ORDER = ["test", "valid", "train"]


def fingerprint(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def clean_split(images_dir: Path) -> dict[str, list[Path]]:
    """Aynı görüntüyü tek bölümde bırakır. Öncelik sırası: test, valid, train."""
    seen = set()
    result = {}
    for split in ORDER:
        images = {path: fingerprint(path) for path in sorted((images_dir / split).glob("*.[jp]*g"))}
        result[split] = [path for path, mark in images.items() if mark not in seen]
        seen.update(images.values())
    return result


def main():
    splits = clean_split(SSDD_DIR / "images")
    lines = []
    for split, key in [("train", "train"), ("valid", "val"), ("test", "test")]:
        listing = SSDD_YAML.parent / f"{split}.txt"
        listing.write_text("\n".join(map(str, splits[split])), encoding="utf-8")
        lines.append(f"{key}: {listing.as_posix()}")
        print(f"{split:<6} {len(splits[split]):>4} görüntü")
    lines.append("names: {0: ship}")
    SSDD_YAML.write_text("\n".join(lines), encoding="utf-8")
    print(f"Ayar dosyası: {SSDD_YAML}")


if __name__ == "__main__":
    main()
