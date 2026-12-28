"""Asistanın kullanabildiği kayıtlar. Her araç kısa kanıt cümleleri verir."""

import json
from datetime import UTC, datetime, timedelta

import duckdb
import numpy as np
import polars as pl

from ufuk.config import clean_parquet, risk_file
from ufuk.geo import to_xy
from ufuk.radar_layer import radar_scenes

MOST = 8  # bir aracın verebileceği en fazla kanıt
VERDICTS = ["eşleşti", "belirsiz", "karanlık aday"]


def clock(seconds):
    return datetime.fromtimestamp(seconds, UTC).strftime("%H:%M")


def number(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def risk_points(reasons):
    """Gerekçeler birbirini güçlendirir. Aynı türden yalnızca en ağırı sayılır."""
    worst = {}
    for reason in reasons:
        worst[reason["kind"]] = max(worst.get(reason["kind"], 0), reason["weight"])
    return round(100 * (1 - np.prod([1 - w for w in worst.values()])))


class Records:
    """Bir günün, belirli bir ana kadarki kayıtları. Harita hangi saatteyse asistan da oradadır."""

    def __init__(self, day, until=None):
        self.day = day
        self.midnight = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())
        self.until = until or self.midnight + 86399
        self.parquet = str(clean_parquet(day))

    def sql(self, query, *values):
        limit = datetime.fromtimestamp(self.until, UTC).replace(tzinfo=None)
        source = "(SELECT * FROM read_parquet(?) WHERE ts <= ?)"
        with duckdb.connect() as base:
            return base.execute(
                query.replace("AIS", source), [self.parquet, limit, *values]
            ).fetchall()

    def name(self, mmsi):
        found = self.sql("SELECT mode(name) FROM AIS WHERE mmsi = ?", mmsi)[0][0]
        return f"{found} ({mmsi})" if found else f"İsimsiz gemi ({mmsi})"

    def risks(self):
        """Şu ana kadar gerçekleşmiş gerekçeler: [(puan, mmsi, gerekçeler)]"""
        if not risk_file(self.day).exists():
            return []
        rows = []
        for mmsi, text in (
            pl.read_parquet(risk_file(self.day)).select("mmsi", "reasons").iter_rows()
        ):
            reasons = [r for r in json.loads(text) if r["t"] <= self.until]
            if reasons:
                rows.append((risk_points(reasons), mmsi, reasons))
        return sorted(rows, key=lambda row: (-row[0], row[1]))

    # --- Araçlar ------------------------------------------------------------------------

    def gemi_bul(self, ad):
        rows = self.sql(
            """SELECT mmsi, mode(name), mode(ship_type), max(length) FROM AIS
               WHERE name ILIKE '%' || ? || '%' GROUP BY mmsi ORDER BY length(mode(name)), mmsi""",
            str(ad).strip(),
        )
        facts = [
            f"{name}, MMSI {mmsi}, tür {kind}, " + (f"boyu {size:.0f} m" if size else "boyu yok")
            for mmsi, name, kind, size in rows[:MOST]
        ]
        if len(rows) > MOST:
            facts.append(f"Adı uyan toplam {len(rows)} gemi var, ilk {MOST} tanesi yazıldı")
        return facts

    def gemi_bilgisi(self, mmsi):
        row = self.sql(
            """SELECT count(*), mode(ship_type), max(length), min(ts), max(ts),
                      arg_max(lat, ts), arg_max(lon, ts), arg_max(sog, ts)
               FROM AIS WHERE mmsi = ?""",
            int(mmsi),
        )[0]
        count, kind, length, first, last, lat, lon, speed = row
        if count == 0:
            return []
        who = self.name(mmsi)
        size = f"boyu {length:.0f} m" if length else "boyu yayınlanmamış"
        moving = f", hızı {number(speed)} knot" if speed is not None else ""
        return [
            f"{who}: türü {kind}, {size}",
            f"{who}: ilk mesaj {first:%H:%M}, son mesaj {last:%H:%M}, toplam {count} mesaj",
            f"{who}: son konumu {number(lat, 3)} kuzey, {number(lon, 3)} doğu{moving}",
        ]

    def gemi_riski(self, mmsi):
        if not self.gemi_bilgisi(mmsi):
            return []
        who = self.name(mmsi)
        for points, ship, reasons in self.risks():
            if ship == int(mmsi):
                heavy = sorted(reasons, key=lambda r: -r["weight"])[: MOST - 1]
                return [f"{who}: risk puanı {points}"] + [
                    f"{who}, {clock(r['t'])}, {r['kind']}: {r['text']}" for r in heavy
                ]
        return [f"{who}: risk puanı 0, risk kurallarına takılan bir olay yok"]

    def riskli_gemiler(self, adet=5):
        rows = self.risks()
        facts = []
        for points, mmsi, reasons in rows[: min(max(int(adet), 1), MOST)]:
            top = max(reasons, key=lambda r: r["weight"])
            facts.append(f"{self.name(mmsi)}: risk puanı {points}, {top['kind']}: {top['text']}")
        return facts

    def radar_hedefleri(self, karar):
        facts = []
        for scene in radar_scenes(self.day):
            if scene["t"] > self.until:
                continue
            found = [t for t in scene["targets"] if t["verdict"] == karar]
            facts.append(
                f"{clock(scene['t'])} radar karesi {scene['code']}: {len(found)} {karar} hedef"
            )
            for target in found[:3] if karar != "karanlık aday" else found:
                spot = f"{number(target['lat'], 3)} kuzey, {number(target['lon'], 3)} doğu"
                text = f"{karar} hedef {target['id']}, {spot}, boyu yaklaşık {target['size']} m"
                if karar == "eşleşti":
                    text += f", gemi {target['ship']} ({target['mmsi']})"
                elif target["later"] is not None:
                    text += f"; {target['later']} dk sonra görünen {target['ship']} olabilir"
                else:
                    text += f"; {target['reason']}"
                facts.append(text)
        return facts[: 2 * MOST]

    def yakindaki_gemiler(self, mmsi, saat, km=5):
        """Bir geminin verilen saatte çevresindeki gemiler."""
        hour, minute = (int(part) for part in str(saat).split(":")[:2])
        moment = self.midnight + 3600 * hour + 60 * minute
        if moment > self.until:
            return []
        when = datetime.fromtimestamp(moment, UTC).replace(tzinfo=None)
        rows = self.sql(
            f"""SELECT mmsi, arg_min(lat, abs(epoch(ts) - {moment})),
                       arg_min(lon, abs(epoch(ts) - {moment}))
                FROM AIS WHERE ts BETWEEN ? AND ? GROUP BY mmsi""",
            when - timedelta(minutes=5),
            when + timedelta(minutes=5),
        )
        here = [i for i, row in enumerate(rows) if row[0] == int(mmsi)]
        if not here:
            return []
        x, y = to_xy(np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
        away = np.hypot(x - x[here[0]], y - y[here[0]]) / 1000
        order = [i for i in np.argsort(away) if i != here[0] and away[i] <= float(km)]
        who = self.name(mmsi)
        facts = [f"{saat} civarında {who} çevresindeki {km} km içinde {len(order)} gemi vardı"]
        return facts + [f"{self.name(rows[i][0])}: {number(away[i])} km uzakta" for i in order[:5]]


def tool(name, about, needed=(), **fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": about,
            "parameters": {
                "type": "object",
                "properties": fields,
                "required": list(needed),
            },
        },
    }


MMSI = {"type": "integer", "description": "9 haneli gemi numarası"}
TOOLS = [
    tool(
        "gemi_bul",
        "Adından geminin numarasını, türünü, boyunu bulur. Yalnız ad biliniyorsa önce bunu çağır.",
        ["ad"],
        ad={"type": "string", "description": "Geminin adı ya da adının bir parçası"},
    ),
    tool(
        "gemi_bilgisi", "Geminin türü, boyu, son konumu, hızı, mesaj saatleri.", ["mmsi"], mmsi=MMSI
    ),
    tool("gemi_riski", "Geminin risk puanı ve gerekçeleri.", ["mmsi"], mmsi=MMSI),
    tool(
        "riskli_gemiler",
        "Puanı en yüksek gemiler ve en ağır gerekçeleri.",
        adet={"type": "integer", "description": "Kaç gemi, en fazla 8"},
    ),
    tool(
        "radar_hedefleri",
        "Uydu radarındaki hedeflerin sayısı ve ayrıntıları.",
        ["karar"],
        karar={"type": "string", "enum": VERDICTS},
    ),
    tool(
        "yakindaki_gemiler",
        "Bir geminin verilen saatte çevresindeki gemiler ve uzaklıkları.",
        ["mmsi", "saat"],
        mmsi=MMSI,
        saat={"type": "string", "description": "UTC saat, örnek 14:30"},
        km={"type": "number", "description": "Yarıçap, kilometre"},
    ),
]
