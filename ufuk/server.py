"""Harita sunucusu. Çalıştırma: python -m ufuk.server 2025-02-10"""

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import polars as pl
import requests
import uvicorn
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ufuk.assistant import answer
from ufuk.config import clean_parquet, risk_file
from ufuk.live import Replay
from ufuk.radar_layer import picture, radar_scenes
from ufuk.records import Records
from ufuk.track_day import load_messages

WEB = Path(__file__).parent.parent / "web" / "dist"
SPEEDS = (1, 10, 60)


class Question(BaseModel):
    text: str = Field(min_length=2, max_length=500)
    mmsi: int | None = None


def load_names(parquet):
    rows = duckdb.execute(
        "SELECT mmsi, mode(name) FROM read_parquet(?) WHERE name IS NOT NULL GROUP BY mmsi",
        [parquet],
    ).fetchall()
    return dict(rows)


def create_app(day, first_hour=12, last_hour=16):
    parquet = str(clean_parquet(day))
    clients = set()
    midnight = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())
    names = load_names(parquet)
    replay = Replay(list(load_messages(day, first_hour, last_hour)), midnight + first_hour * 3600)

    async def play():
        """Saniyede bir kez saati ilerletir ve sonucu açık bütün ekranlara yollar."""
        last = time.monotonic()
        while True:
            await asyncio.sleep(max(0, last + 1 - time.monotonic()))
            elapsed, last = time.monotonic() - last, time.monotonic()
            restarted = replay.finished
            if restarted:
                replay.reset()
            jumps = replay.advance(round(elapsed * replay.speed))
            if not clients:
                continue
            message = json.dumps(
                {
                    "now": replay.now,
                    "speed": replay.speed,
                    "restarted": restarted,
                    "ships": replay.ships(),
                    "events": [
                        {"t": t, "mmsi": m, "name": names.get(m), "kind": kind, "km": d / 1000}
                        for t, m, kind, d in jumps
                    ],
                }
            )
            for client in list(clients):
                try:
                    await client.send_text(message)
                except (WebSocketDisconnect, RuntimeError):
                    clients.discard(client)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(play())
        yield
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    app = FastAPI(title="UFUK", lifespan=lifespan)

    @app.websocket("/ws")
    async def live(socket: WebSocket):
        await socket.accept()
        clients.add(socket)
        try:
            while True:
                speed = (await socket.receive_json()).get("speed")
                if speed in SPEEDS:
                    replay.speed = speed
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(socket)

    @app.get("/api/ships/{mmsi}")
    def ship(mmsi: int):
        """Geminin bilgileri ve son 1 saatlik izi. Parquet dosyasından doğrudan okunur."""
        now = datetime.fromtimestamp(replay.now, UTC).replace(tzinfo=None)
        about = duckdb.execute(
            """SELECT any_value(kind), mode(name), max(length),
                      mode(ship_type) FILTER (ship_type <> 'Undefined')
               FROM read_parquet(?) WHERE mmsi = ?""",
            [parquet, mmsi],
        ).fetchone()
        if about[0] is None:
            raise HTTPException(404, "Bu MMSI veride yok.")
        trail = duckdb.execute(
            """SELECT arg_min(lon, ts), arg_min(lat, ts) FROM read_parquet(?)
               WHERE mmsi = ? AND ts BETWEEN ?::TIMESTAMP - INTERVAL 1 HOUR AND ?
               GROUP BY time_bucket(INTERVAL 15 SECOND, ts) ORDER BY min(ts)""",
            [parquet, mmsi, now, now],
        ).fetchall()
        kind, name, length, ship_type = about
        return {
            "mmsi": mmsi,
            "class": kind,
            "name": name,
            "length": length,
            "type": ship_type,
            "trail": trail,
        }

    @app.get("/api/risk")
    def risk():
        """Gerekçesi olan gemiler. O ana kadarki puanı harita, gerekçelerin saatinden hesaplar."""
        if not risk_file(day).exists():
            return []
        ships = pl.read_parquet(risk_file(day)).select("mmsi", "name", "type", "reasons")
        return [ship | {"reasons": json.loads(ship["reasons"])} for ship in ships.to_dicts()]

    @app.get("/api/radar")
    def radar():
        return radar_scenes(day)

    @app.get("/api/radar/{code}/{number}.png")
    def radar_picture(code: str, number: int):
        image = picture(day, code, number)
        if image is None:
            raise HTTPException(404, "Radar görüntüsü bulunamadı.")
        return Response(image, media_type="image/png")

    @app.post("/api/ask")
    def ask(question: Question):
        """Asistan, haritanın o anda gösterdiği saate kadarki kayıtları görür."""
        try:
            return answer(question.text, Records(day, replay.now), question.mmsi)
        except requests.RequestException as error:
            raise HTTPException(503, "Asistana ulaşılamıyor. Ollama açık mı?") from error

    if WEB.exists():
        app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


if __name__ == "__main__":
    print("Veri yükleniyor, hazır olunca adres aşağıda yazacak...")
    uvicorn.run(create_app(sys.argv[1], *map(int, sys.argv[2:])), port=8000, log_level="info")
