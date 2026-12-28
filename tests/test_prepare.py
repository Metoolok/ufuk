import zipfile

import polars as pl

from ufuk import config
from ufuk.prepare import prepare

HEADER = "# Timestamp,Type of mobile,MMSI,Latitude,Longitude,SOG,COG,Heading,Name,Ship type,Length"
ROW = "10/02/2025 12:00:00,Class A,219000001,56.0,11.0,10.0,90.0,91,TEST,Cargo,100"


def test_zip_becomes_clean_parquet(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "CLEAN_DIR", tmp_path / "clean")
    day = "2025-02-10"

    config.RAW_DIR.mkdir()
    with zipfile.ZipFile(config.raw_zip(day), "w") as archive:
        archive.writestr(f"aisdk-{day}.csv", f"{HEADER}\n{ROW}\n{ROW}\n")

    prepare(day)

    assert pl.read_parquet(config.clean_parquet(day)).height == 1
    assert not config.raw_csv(day).exists()
    assert config.raw_zip(day).exists()
