from datetime import datetime

import polars as pl
import pytest

from ufuk import records
from ufuk.assistant import NOTHING, Evidence, answer, problems
from ufuk.evaluate_assistant import correct
from ufuk.records import Records

DAY = "2025-02-10"


@pytest.fixture
def day(tmp_path, monkeypatch):
    ships = pl.DataFrame(
        {
            "ts": [
                datetime(2025, 2, 10, 10),
                datetime(2025, 2, 10, 10, 1),
                datetime(2025, 2, 10, 20),
            ],
            "mmsi": [111000111, 222000222, 111000111],
            "lat": [56.0, 56.01, 56.5],
            "lon": [8.0, 8.0, 8.0],
            "ship_type": ["Cargo", "Tanker", "Cargo"],
            "sog": [10.0, 5.0, 0.0],
            "cog": [0.0, 0.0, 0.0],
            "kind": ["Class A"] * 3,
            "name": ["DENEME", "KOMSU", "DENEME"],
            "length": [120.0, 90.0, 120.0],
        }
    ).with_columns(pl.col("ts").cast(pl.Datetime("us")))
    ships.write_parquet(tmp_path / "ais.parquet")
    text = '[{"kind": "sessizlik", "t": 1739206800, "text": "62 dk sustu", "weight": 0.25}]'
    pl.DataFrame({"mmsi": [111000111], "reasons": [text]}).write_parquet(tmp_path / "risk.parquet")
    monkeypatch.setattr(records, "clean_parquet", lambda day: tmp_path / "ais.parquet")
    monkeypatch.setattr(records, "risk_file", lambda day: tmp_path / "risk.parquet")
    monkeypatch.setattr(records, "radar_scenes", lambda day: [])
    return Records(DAY)


def call(name, **given):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": given}}],
    }


def say(text):
    return {"role": "assistant", "content": text}


def script(*replies):
    left = list(replies)
    return lambda messages, tools: left.pop(0)


def test_tools_read_the_records(day):
    assert day.gemi_bul("dene") == ["DENEME, MMSI 111000111, tür Cargo, boyu 120 m"]
    assert "boyu 120 m" in day.gemi_bilgisi(111000111)[0]
    assert day.gemi_bilgisi(5) == []
    assert day.gemi_riski(111000111)[0].endswith("risk puanı 25")
    near = day.yakindaki_gemiler(111000111, "10:00", 5)
    assert "1 gemi vardı" in near[0] and near[1] == "KOMSU (222000222): 1,1 km uzakta"


def test_future_is_hidden(day):
    morning = Records(DAY, day.midnight + 12 * 3600)
    assert morning.risks() == []
    assert "son mesaj 10:00" in morning.gemi_bilgisi(111000111)[1]


def test_supported_answer_passes(day):
    chat = script(call("gemi_riski", mmsi=111000111), say("Gemi 62 dk sustu [K2]."))
    result = answer("Neden listede?", day, 111000111, chat)
    assert result["checked"] and result["facts"][0]["no"] == "K2"
    assert correct(["62"], result)


def test_invented_number_is_never_shown(day):
    lie = say("Gemi 999 dk sustu [K2].")
    result = answer("Neden?", day, 111000111, script(call("gemi_riski", mmsi=111000111), lie, lie))
    assert not result["checked"]
    assert "999" not in result["text"] and len(result["facts"]) == 2


def test_second_chance(day):
    chat = script(call("gemi_bilgisi", mmsi=5), say("Boyu 80 m."), say(NOTHING))
    assert answer("5 kaç metre?", day, None, chat)["text"] == NOTHING


def test_checks():
    evidence = Evidence()
    evidence.add(["X (1): risk puanı 70"])
    assert problems("Puanı 70 [K1].", evidence, "") == []
    assert problems("1. Puanı 70 [K1]", evidence, "") == []
    assert problems("Puanı 70.", evidence, "")
    assert problems("Puanı 70 [K4].", evidence, "")
    assert "Suçlayan" in problems("Puanı 70 [K1]. Bu gemi kaçakçıdır.", evidence, "")[0]
    assert problems("Puanı 70 [K1]. Gemiye kaçakçı denemez.", evidence, "") == []


def test_bad_tool_calls_do_not_crash(day):
    chat = script(call("olmayan"), call("gemi_riski", mmsi="abc"), call("gemi_riski"), say(NOTHING))
    assert answer("Ne var?", day, None, chat)["checked"]


def test_other_hour_than_asked_is_refused(day):
    wrong = call("yakindaki_gemiler", mmsi=111000111, saat="20:00", km=5)
    right = call("yakindaki_gemiler", mmsi=111000111, saat="10:00", km=5)
    chat = script(wrong, right, say("Çevresinde 1 gemi vardı [K1]."))
    result = answer("Saat 10:00 civarında 5 km içinde kaç gemi vardı?", day, None, chat)
    assert result["checked"] and "10:00" in result["facts"][0]["text"]


def test_other_days_are_not_answered(day):
    for text in ("Gemi yarın nerede olacak?", "Dün neredeydi?", "Geçen haftaki puanı kaçtı?"):
        result = answer(text, day, 111000111, script())
        assert result["text"].startswith(NOTHING) and "2025-02-10" in result["text"]


def test_guess_about_the_future_is_refused(day):
    guess = say("Risk puanı 25, gemi burada kalacak [K1].")
    chat = script(call("gemi_riski", mmsi=111000111), guess, guess)
    result = answer("Durumu ne?", day, 111000111, chat)
    assert not result["checked"] and len(result["rejected"]) == 2


def test_missing_citation_is_added(day):
    chat = script(call("gemi_bilgisi", mmsi=111000111), say("Boyu 120 m."))
    assert answer("Boyu?", day, 111000111, chat)["text"] == "Boyu 120 m. [K1]"


def test_citation_ranges_are_read(day):
    chat = script(call("gemi_riski", mmsi=111000111), say("Puanı 25, 62 dk sustu [K1-K2]."))
    result = answer("Neden?", day, 111000111, chat)
    assert result["checked"] and [f["no"] for f in result["facts"]] == ["K1", "K2"]
