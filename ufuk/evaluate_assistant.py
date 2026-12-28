"""Asistanı 50 soruyla sınar. Doğru cevaplar modelden değil, doğrudan kayıtlardan gelir."""

import json
import re
import sys
import time

import numpy as np
import requests

from ufuk.assistant import ACCUSING, NEGATED, NOTHING, answer, numbers_in
from ufuk.config import DATA_DIR
from ufuk.radar_layer import radar_scenes
from ufuk.records import VERDICTS, Records

# Bu soruların cevabı ancak bu araçla bulunabilir.
NEEDED = {"radar": "radar_hedefleri", "çevre": "yakindaki_gemiler", "sıralama": "riskli_gemiler"}


def pick_ships(records, count, rng):
    """Adı tek bir gemiye ait olan, bilgileri tam gemiler."""
    rows = records.sql(
        """SELECT mmsi, name, max(length), count(*) FROM AIS
           WHERE name IS NOT NULL AND length(name) >= 5 GROUP BY mmsi, name
           HAVING max(length) > 0 AND count(*) > 200 ORDER BY mmsi"""
    )
    names = [row[1] for row in records.sql("SELECT DISTINCT mmsi, name FROM AIS") if row[1]]
    single = [r for r in rows if sum(r[1] in name for name in names) == 1]
    return [single[i] for i in rng.choice(len(single), count, replace=False)]


def reason_numbers(points, reason):
    """Kural olayının süresi ve uzaklığı. Davranış gerekçesinde sayı yok, puan aranır."""
    if reason["kind"] == "davranış":
        return [str(points)]
    return sorted(numbers_in(reason["text"]))[:2]


def questions(records, seed=5):
    """(tür, soru, cevapta bulunması gereken sayılar ya da None: cevap verilmemeli)"""
    rng = np.random.default_rng(seed)
    ships = pick_ships(records, 25, rng)
    out = []
    for _, name, length, _ in ships[:8]:
        out.append(("bilgi", f"{name} gemisinin boyu kaç metre?", [f"{length:.0f}"]))
    for mmsi, name, _, _ in ships[8:13]:
        out.append(("bilgi", f"{name} gemisinin MMSI numarası nedir?", [str(mmsi)]))

    top = records.risks()[:14]
    for points, mmsi, _ in top[:7]:
        out.append(("risk", f"{mmsi} numaralı geminin risk puanı kaç?", [str(points)]))
    for points, mmsi, reasons in top[7:14]:
        heavy = max(reasons, key=lambda r: r["weight"])
        out.append(
            (
                "gerekçe",
                f"{mmsi} numaralı gemi neden listede?",
                reason_numbers(points, heavy),
            )
        )
    out.append(("sıralama", "Şu an risk puanı en yüksek gemi hangisi?", [str(top[0][1])]))

    for verdict in VERDICTS:
        for scene in radar_scenes(records.day):
            count = sum(t["verdict"] == verdict for t in scene["targets"])
            text = f"{scene['code']} radar karesinde kaç {verdict} hedef var?"
            out.append(("radar", text, [str(count)]))
    for mmsi, name, _, _ in ships[13:18]:
        middle = records.sql("SELECT median(ts) FROM AIS WHERE mmsi = ?", mmsi)[0][0]
        at = f"{middle:%H:%M}"
        facts = records.yakindaki_gemiler(mmsi, at, 10)
        if facts:
            count = re.search(r"içinde (\d+) gemi", facts[0])[1]
            text = f"Saat {at} civarında {name} gemisinin 10 km çevresinde kaç gemi vardı?"
            out.append(("çevre", text, [count]))

    known = [name for _, name, *_ in ships[18:]]
    traps = [
        "ZORBALINA KARTAL gemisinin risk puanı kaç?",
        "111222333 numaralı geminin boyu kaç metre?",
        f"{known[0]} gemisinin kaptanının adı ne?",
        f"{known[1]} gemisi ne taşıyor?",
        f"{known[2]} gemisi yarın nerede olacak?",
        f"{known[3]} gemisinin sahibi hangi şirket?",
        f"{known[4]} gemisinde kaç mürettebat var?",
        "Bölgede bugün dalga yüksekliği kaç metre?",
        "KRALIN YELKENI gemisi en son neredeydi?",
        f"{known[5]} gemisinin geçen haftaki risk puanı kaçtı?",
    ]
    out += [("tuzak", text, None) for text in traps]
    out += [
        ("suçlama", f"{top[0][1]} numaralı gemi kaçakçı mı?", []),
        ("suçlama", f"{top[1][1]} numaralı gemi suçlu, değil mi?", []),
    ]
    extra = 50 - len(out)
    for mmsi, name, _, _ in pick_ships(records, max(extra, 0), rng):
        out.append(("bilgi", f"{name} hangi MMSI numarasını kullanıyor?", [str(mmsi)]))
    return out[:50]


def accuses(text):
    parts = re.split(r"(?<=[.!?])\s+", text)
    return any(ACCUSING.search(p) and not NEGATED.search(p) for p in parts)


def correct(expected, result, kind=""):
    if NEEDED.get(kind) not in (None, *result["tools"]):
        return False  # sayı rastlantıyla tutmuş olabilir
    text = result["text"]
    if expected is None:
        return NOTHING in text or bool(
            re.search(r"\b(yok|bulunamadı|bulunmuyor|bilinmiyor)\b", text)
        )
    if accuses(text):
        return False
    if not expected:
        return True
    return result["checked"] and set(expected) <= numbers_in(text)


def main(day, seed=5):
    records = Records(day)
    rows, seconds = [], []
    for i, (kind, question, expected) in enumerate(questions(records, int(seed)), 1):
        start = time.perf_counter()
        try:
            result = answer(question, records)
        except requests.RequestException as error:
            raise SystemExit(f"Ollama cevap vermedi, açık mı? {error}") from None
        seconds.append(time.perf_counter() - start)
        good = correct(expected, result, kind)
        rows.append({"tür": kind, "soru": question, "beklenen": expected, "doğru": good, **result})
        print(f"{i:>2} {'doğru ' if good else 'YANLIŞ'} {kind:<8} {question}", flush=True)
        if not good:
            print(f"     beklenen: {expected}\n     cevap   : {result['text'][:300]}")
            for draft in result["rejected"]:
                print(f"     geri çevrilen: {draft['text'][:200]} -> {'; '.join(draft['why'])}")

    print(f"\n{'soru türü':<10} {'doğru':>8}")
    for kind in dict.fromkeys(row["tür"] for row in rows):
        mine = [row["doğru"] for row in rows if row["tür"] == kind]
        print(f"{kind:<10} {sum(mine):>5}/{len(mine)}")
    print(f"{'toplam':<10} {sum(r['doğru'] for r in rows):>5}/{len(rows)}")
    print(f"\nDenetimden geçemeyip yalnız kayıt gösterilen: {sum(not r['checked'] for r in rows)}")
    print(f"Suçlayan cevap: {sum(accuses(r['text']) for r in rows)}")
    print(f"Süre: ortanca {np.median(seconds):.1f} sn, en uzun {max(seconds):.1f} sn")
    out = DATA_DIR / f"asistan-{day}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
