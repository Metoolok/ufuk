"""Son sınavın karesini (Kattegat, 7 Şubat) ve Aşama 5'in AIS günlerini indirir."""

import shutil

from ufuk.config import SCENE_DIR, reference_tiff
from ufuk.download_scene import download
from ufuk.prepare import prepare
from ufuk.train_sentinel import keep_awake, try_again

SCENE = "S1A_IW_GRDH_1SDV_20250207T165344_20250207T165409_057793_07205C"
REFERENCE = "S1A_IW_GRDH_1SDV_20250126T165344_20250126T165409_057618_07196E"
CODE = "6112"
DAYS = [f"2025-02-0{n}" for n in (7, 9, 8, 6, 5, 4, 3)]


def main():
    keep_awake()
    free = shutil.disk_usage(SCENE_DIR).free / 1e9
    print(f"Boş yer: {free:.0f} GB")
    if free < 20:
        raise SystemExit("En az 20 GB boş yer gerekiyor.")

    folder = SCENE_DIR / f"{SCENE}_{CODE}_COG.SAFE" / "measurement"
    jobs = [
        (download, SCENE, "vv", folder / "pc-vv-cog.tiff"),
        (download, SCENE, "vh", folder / "pc-vh-cog.tiff"),
        (download, REFERENCE, "vh", reference_tiff(CODE)),
        *((prepare, day) for day in DAYS),
    ]
    failed = []
    for job, *args in jobs:
        try:
            try_again(job, *args)
        except Exception as error:  # bir iş bozulursa diğerleri sürsün
            failed.append(f"{args[0]}: {error}")
    print("\nBitti." if not failed else "\nİnmeyenler:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
