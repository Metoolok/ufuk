import shutil
import subprocess
import sys
import zipfile

from ufuk import clean
from ufuk.config import clean_parquet, download_url, raw_csv, raw_zip


def download(day: str) -> None:
    target = raw_zip(day)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".zip.part")
    subprocess.run(
        ["curl", "-f", "-L", "-C", "-", "-o", str(part), download_url(day)],
        check=True,
    )
    part.replace(target)


def unzip(day: str) -> None:
    target = raw_csv(day)
    part = target.with_suffix(".csv.part")
    with zipfile.ZipFile(raw_zip(day)) as archive:
        with archive.open(target.name) as source, open(part, "wb") as output:
            shutil.copyfileobj(source, output)
    part.replace(target)


def prepare(day: str) -> None:
    if clean_parquet(day).exists():
        print(f"{day}: temiz veri zaten var.")
        return
    if not raw_csv(day).exists():
        if not raw_zip(day).exists():
            print(f"{day}: indiriliyor...")
            download(day)
        print(f"{day}: zip açılıyor...")
        unzip(day)
    print(f"{day}: temizleniyor...")
    clean.main(day)
    raw_csv(day).unlink()


if __name__ == "__main__":
    for day in sys.argv[1:]:
        prepare(day)
