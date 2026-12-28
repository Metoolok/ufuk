from pathlib import Path

DATA_DIR = Path(r"C:\Veri\ais")
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"


def raw_csv(day: str) -> Path:
    """Bir günün ham CSV yolu. Örnek: raw_csv("2025-02-10")"""
    return RAW_DIR / f"aisdk-{day}.csv"


def clean_parquet(day: str) -> Path:
    """Bir günün temiz Parquet yolu."""
    return CLEAN_DIR / f"ais-{day}.parquet"


def risk_file(day: str) -> Path:
    """Bir günün risk puanları ve gerekçeleri."""
    return DATA_DIR / f"risk-{day}.parquet"


def raw_zip(day: str) -> Path:
    """İndirilen zip dosyasının yolu."""
    return RAW_DIR / f"aisdk-{day}.zip"


def download_url(day: str) -> str:
    """Danimarka arşivindeki adres. Klasör adı yıldır: day[:4] -> "2025" """
    return f"http://aisdata.ais.dk/{day[:4]}/aisdk-{day}.zip"


SSDD_DIR = Path(r"C:\Veri\ssdd\data")
SSDD_YAML = SSDD_DIR.parent / "clean.yaml"
RUNS_DIR = Path(r"C:\Veri\runs")
MODELS = [RUNS_DIR / name / "weights" / "best.pt" for name in ("yolo26s-640", "yolo26s-sentinel")]
SCENE_DIR = Path(r"C:\Veri\sentinel1")


def reference_tiff(code: str) -> Path:
    """Aynı yerin 12 gün önceki VH görüntüsü."""
    return SCENE_DIR / f"referans-{code}-vh.tiff"
