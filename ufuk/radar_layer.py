"""Eşleştirme sonuçlarını haritaya hazırlar: hedefler, gerekçeler ve radar görüntüsü."""

import io
from datetime import UTC

import polars as pl
import rasterio
from PIL import Image
from rasterio.windows import Window

from ufuk.config import SCENE_DIR
from ufuk.detect_scene import to_model_image
from ufuk.look_scene import find_scene
from ufuk.scenes import SCENES, scene_day, scene_time

VIEW = 160  # görüntüde gösterilen kare, 1,6 km


def reason(row):
    """Kararın insana gösterilecek gerekçesi."""
    if row["sonuç"] == "eşleşti":
        return f"AIS izi {row['uzaklık_m']:.0f} m yakınında, bu cismi açıklıyor."
    if row["sonuç"] == "karanlık aday":
        return "Bu bölgede AIS iyi duyuluyor, ama hiçbir gemi izi bu cismi açıklamıyor."
    if row["duyulan"] < 5 or row["duyma"] < 0.8:
        return "Bu bölgede AIS iyi duyulmuyor. Gemi yayın yapıyor olabilir, bize ulaşmamıştır."
    return "Radardaki iz çok sönük. Gemi olduğundan emin olamıyoruz."


def codes(day):
    """O günün eşleştirmesi yapılmış karelerinin kısa kodları."""
    names = [name.split("_")[8] for name in SCENES]
    ready = [code for code in names if (SCENE_DIR / f"{code}-fuzyon.parquet").exists()]
    return [code for code in ready if scene_day(code) == day]


def radar_scenes(day):
    scenes = []
    for code in codes(day):
        name = next(n for n in SCENES if code in n)
        table = pl.read_parquet(SCENE_DIR / f"{code}-fuzyon.parquet")
        targets = [
            {
                "id": f"{code}-{number}",
                "lon": round(row["lon"], 5),
                "lat": round(row["lat"], 5),
                "verdict": row["sonuç"],
                "reason": reason(row),
                "size": round(row["size"]),
                "score": round(row["score"], 2),
                "mmsi": row["mmsi"],
                "ship": row["gemi"],
                "later": row["sonra_dk"],
                "heard": row["duyulan"],
                "hearing": round(row["duyma"], 2),
                "picture": f"/api/radar/{code}/{number}.png",
            }
            for number, row in enumerate(table.iter_rows(named=True))
        ]
        moment = scene_time(name).replace(tzinfo=UTC)
        scenes.append({"code": code, "t": int(moment.timestamp()), "targets": targets})
    return scenes


def picture(day, code, number):
    """Hedefin VH radar görüntüsü (PNG)."""
    if code not in codes(day):
        return None
    table = pl.read_parquet(SCENE_DIR / f"{code}-fuzyon.parquet")
    if not 0 <= number < table.height:
        return None
    row, col = table.select("row", "col").row(number)
    path = next(find_scene(code)[1].parent.glob("*-vh-*.tiff"))
    window = Window(int(col) - VIEW // 2, int(row) - VIEW // 2, VIEW, VIEW)
    with rasterio.open(path) as radar:
        values = radar.read(1, window=window, boundless=True, fill_value=0).astype(float)
    if not (values > 0).any():
        return None
    out = io.BytesIO()
    Image.fromarray(to_model_image(values)[:, :, 0]).resize((480, 480)).save(out, "PNG")
    return out.getvalue()
