import sys
from datetime import datetime

import numpy as np
import polars as pl

from ufuk.config import clean_parquet

# Copernicus kataloğundan: 10 Şubat 2025'te Danimarka çevresinden geçen Sentinel-1 kareleri.
SCENES = {
    "S1A_IW_GRDH_1SDV_20250210T171741_20250210T171806_057837_07221F_4C2E_COG": [
        (5.367257, 53.332203),
        (9.299830, 53.747673),
        (8.909022, 55.241512),
        (4.832797, 54.822422),
    ],
    "S1A_IW_GRDH_1SDV_20250210T171806_20250210T171831_057837_07221F_9C34_COG": [
        (4.832764, 54.822514),
        (8.910708, 55.241745),
        (8.504785, 56.734837),
        (4.269558, 56.311085),
    ],
    "S1A_IW_GRDH_1SDV_20250210T171831_20250210T171856_057837_07221F_D396_COG": [
        (4.269524, 56.311176),
        (8.506376, 56.735058),
        (8.083097, 58.227276),
        (3.673547, 57.797840),
    ],
    "S1A_IW_GRDH_1SDV_20250210T171856_20250210T171921_057837_07221F_4B77_COG": [
        (3.673510, 57.797932),
        (8.084755, 58.227497),
        (7.641463, 59.718700),
        (3.039986, 59.282402),
    ],
    # Son sınav karesi: Kattegat, 7 Şubat 2025.
    "S1A_IW_GRDH_1SDV_20250207T165344_20250207T165409_057793_07205C_6112_COG": [
        (10.582861, 55.911873),
        (14.789382, 56.335976),
        (14.371305, 57.828465),
        (9.995864, 57.399090),
    ],
}


def scene_time(name):
    return datetime.strptime(name.split("_")[4], "%Y%m%dT%H%M%S")


def scene_day(code):
    """Kısa koddan (ör. 9C34) karenin gününü bulur: hangi AIS dosyası okunacak?"""
    return f"{scene_time(next(name for name in SCENES if code in name)):%Y-%m-%d}"


def inside(lon, lat, corners):
    """Nokta dörtgenin içindeyse, saat yönünün tersine dizili her kenarın solunda kalır."""
    result = np.ones(len(lon), dtype=bool)
    for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1], strict=True):
        result &= (x2 - x1) * (lat - y1) - (y2 - y1) * (lon - x1) >= 0
    return result


def ships_at(day, moment, minutes=5):
    """Her geminin çekim anına en yakın AIS konumu."""
    return (
        pl.scan_parquet(clean_parquet(day))
        .with_columns((pl.col("ts") - moment).abs().alias("gap"))
        .filter(pl.col("gap") <= pl.duration(minutes=minutes))
        .sort("gap")
        .unique("mmsi", keep="first", maintain_order=True)
        .collect()
    )


def main(day):
    for name, corners in SCENES.items():
        if f"{scene_time(name):%Y-%m-%d}" != day:
            continue
        ships = ships_at(day, scene_time(name))
        ships = ships.filter(inside(ships["lon"].to_numpy(), ships["lat"].to_numpy(), corners))
        moving = ships.filter(pl.col("sog") > 1).height
        large = ships.filter(pl.col("length") >= 50).height
        counts = f"{ships.height:>4} gemi, {moving:>4} seyirde, {large:>4} büyük"
        print(f"{scene_time(name):%H:%M:%S}  {counts}")
        print(f"          {name}")


if __name__ == "__main__":
    main(sys.argv[1])
