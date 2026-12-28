"""Bir kareyi ve 12 gün önceki referansını indirir. Üyelik gerekmez (Planetary Computer)."""

import subprocess
import sys

import requests

from ufuk.config import SCENE_DIR, reference_tiff
from ufuk.scenes import SCENES

API = "https://planetarycomputer.microsoft.com/api"
ITEMS = {
    "9C34": (
        "S1A_IW_GRDH_1SDV_20250210T171806_20250210T171831_057837_07221F",
        "S1A_IW_GRDH_1SDV_20250129T171807_20250129T171832_057662_071B2C",
    ),
    "D396": (
        "S1A_IW_GRDH_1SDV_20250210T171831_20250210T171856_057837_07221F",
        "S1A_IW_GRDH_1SDV_20250129T171832_20250129T171857_057662_071B2C",
    ),
}


def ask(url, **params):
    answer = requests.get(url, params=params, timeout=60)
    answer.raise_for_status()
    return answer.json()


def download(item, band, target):
    if target.exists():
        print(f"Zaten var: {target.name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    href = ask(f"{API}/stac/v1/collections/sentinel-1-grd/items/{item}")["assets"][band]["href"]
    signed = ask(f"{API}/sas/v1/sign", href=href)["href"]
    part = target.with_suffix(".part")
    subprocess.run(["curl", "-f", "-L", "-C", "-", "-o", str(part), signed], check=True)
    part.replace(target)
    print(f"İndi: {target.name}")


def main(code):
    scene, reference = ITEMS[code]
    folder = SCENE_DIR / f"{next(n for n in SCENES if code in n)}.SAFE" / "measurement"
    for band in ("vv", "vh"):
        if not list(folder.glob(f"*-{band}-*.tiff")):
            download(scene, band, folder / f"pc-{band}-cog.tiff")
    download(reference, "vh", reference_tiff(code))


if __name__ == "__main__":
    main(sys.argv[1])
