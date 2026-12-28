import { useCallback, useEffect, useMemo, useState } from "react";

import ShipMap from "./ShipMap.jsx";
import {
  COLORS,
  JUMPED,
  NORMAL,
  SILENT,
  STATUS_TEXT,
  VERDICTS,
  clock,
  distance,
  duration,
  number,
  visibleScenes,
} from "./ships.js";
import { useLive } from "./useLive.js";

const NO_SHIPS = [];
const NO_TRAIL = [];

function Legend({ ships }) {
  const count = (status) => ships.filter((ship) => ship[7] === status).length;
  return (
    <ul className="legend">
      {[
        [NORMAL, "gemi izleniyor"],
        [SILENT, "sinyali kesilen"],
        [JUMPED, "sıçrayan"],
      ].map(([status, label]) => (
        <li key={status}>
          <i style={{ background: COLORS[status] }} />
          <b>{number(status === NORMAL ? ships.length : count(status))}</b> {label}
        </li>
      ))}
    </ul>
  );
}

function ShipCard({ ship, info, onClose }) {
  const [mmsi, lon, lat, knots, course, radius, silence, status] = ship;
  return (
    <section className="card">
      <header>
        <h2>{info?.name ?? "İsimsiz gemi"}</h2>
        <button onClick={onClose}>Kapat</button>
      </header>
      <p className="status" style={{ color: COLORS[status] }}>
        {STATUS_TEXT[status]}
      </p>
      <dl>
        <dt>MMSI</dt>
        <dd>{mmsi}</dd>
        <dt>Tür</dt>
        <dd>
          {info?.type ?? "Bilinmiyor"}
          {info?.length ? `, ${number(info.length)} m` : ""}
        </dd>
        <dt>Hız ve yön</dt>
        <dd>
          {number(knots, 1)} knot{knots > 1 ? `, ${course}°` : ""}
        </dd>
        <dt>Tahmini konum</dt>
        <dd>
          {lat.toFixed(4)}, {lon.toFixed(4)}
        </dd>
        <dt>Son mesaj</dt>
        <dd>{duration(silence)}</dd>
        <dt>%95 alan yarıçapı</dt>
        <dd>{distance(radius)}</dd>
      </dl>
    </section>
  );
}

function Mark({ verdict }) {
  return <i className={`mark ${VERDICTS[verdict].icon}`} />;
}

function TargetCard({ target, onClose }) {
  const { verdict, reason, ship, mmsi, later } = target;
  return (
    <section className="card">
      <header>
        <h2>{verdict === "eşleşti" ? (ship ?? mmsi) : "Radar hedefi"}</h2>
        <button onClick={onClose}>Kapat</button>
      </header>
      <p className="status" style={{ color: VERDICTS[verdict].color }}>
        {VERDICTS[verdict].text}
      </p>
      <p className="reason">{reason}</p>
      {later !== null && (
        <p className="reason">
          Çekimden {later} dk sonra AIS'te görünen <b>{ship ?? mmsi}</b> olabilir.
        </p>
      )}
      <img key={target.id} src={target.picture} alt="Hedefin 1,6 kilometrelik radar görüntüsü" />
      <dl>
        <dt>Konum</dt>
        <dd>
          {target.lat.toFixed(4)}, {target.lon.toFixed(4)}
        </dd>
        <dt>Radardaki boyu</dt>
        <dd>yaklaşık {number(target.size)} m</dd>
        <dt>Model güveni</dt>
        <dd>%{number(100 * target.score)}</dd>
        <dt>Çevrede duyulan gemi</dt>
        <dd>{number(target.heard)}</dd>
        <dt>AIS kesintisizliği</dt>
        <dd>%{number(100 * target.hearing)}</dd>
      </dl>
    </section>
  );
}

function Radar({ scenes, onPick }) {
  if (scenes.length === 0) return null;
  const targets = scenes.flatMap((scene) => scene.targets);
  const dark = targets.filter((target) => target.verdict === "karanlık aday");
  return (
    <section className="radar">
      <h2>Uydu radarı, {clock(scenes[0].t).slice(0, 5)}</h2>
      <ul>
        {Object.entries(VERDICTS).map(([verdict, { plural }]) => (
          <li key={verdict}>
            <Mark verdict={verdict} />
            <b>{targets.filter((target) => target.verdict === verdict).length}</b> {plural}
          </li>
        ))}
      </ul>
      {dark.map((target) => (
        <button key={target.id} onClick={() => onPick(target)}>
          <span>{target.lat.toFixed(3)}, {target.lon.toFixed(3)}</span>
          <b>{target.later === null ? "kimliği yok" : `${target.ship ?? target.mmsi} olabilir`}</b>
        </button>
      ))}
    </section>
  );
}

function Events({ events, onPick }) {
  return (
    <section className="events">
      <h2>Sıçrama kayıtları</h2>
      {events.length === 0 && <p>Henüz imkânsız hızla yer değiştiren gemi yok.</p>}
      <ol>
        {events.map((event) => (
          <li key={`${event.mmsi}-${event.t}`}>
            <button onClick={() => onPick(event.mmsi)}>
              <time>{clock(event.t)}</time>
              <span>{event.name ?? event.mmsi}</span>
              <b>{number(event.km, 1)} km</b>
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}

export default function App() {
  const { frame, events, connected, setSpeed } = useLive();
  const [selected, setSelected] = useState(null);
  const [info, setInfo] = useState(null);
  const [focus, setFocus] = useState(null);
  const [scenes, setScenes] = useState([]);
  const [targetId, setTargetId] = useState(null);

  const ships = frame?.ships ?? NO_SHIPS;
  const ship = useMemo(() => ships.find((s) => s[0] === selected), [ships, selected]);
  const minute = frame ? Math.floor(frame.now / 60) : 0;

  useEffect(() => {
    if (selected === null) return setInfo(null);
    const request = new AbortController();
    fetch(`/api/ships/${selected}`, { signal: request.signal })
      .then((response) => (response.ok ? response.json() : null))
      .then(setInfo)
      .catch(() => {});
    return () => request.abort();
  }, [selected, minute]);

  useEffect(() => {
    if (!connected) return;
    fetch("/api/radar")
      .then((response) => (response.ok ? response.json() : []))
      .then(setScenes)
      .catch(() => {});
  }, [connected]);

  const visible = useMemo(() => visibleScenes(scenes, minute * 60), [scenes, minute]);
  const targets = useMemo(() => visible.flatMap((scene) => scene.targets), [visible]);
  const target = targets.find((t) => t.id === targetId);

  const select = useCallback((mmsi) => {
    setSelected(mmsi);
    setTargetId(null);
  }, []);
  const selectTarget = useCallback((id) => {
    setSelected(null);
    setTargetId(id);
  }, []);
  const pickTarget = (found) => {
    selectTarget(found.id);
    setFocus({ center: [found.lon, found.lat] });
  };
  const pick = (mmsi) => {
    select(mmsi);
    const found = ships.find((s) => s[0] === mmsi);
    if (found) setFocus({ center: [found[1], found[2]] });
  };
  const current = info?.mmsi === selected ? info : null;

  return (
    <div className="app">
      <header className="bar">
        <h1>UFUK</h1>
        <time className="clock">{frame ? clock(frame.now) : "--:--:--"}</time>
        <div className="speeds" role="group" aria-label="Oynatma hızı">
          {[1, 10, 60].map((speed) => (
            <button key={speed} aria-pressed={frame?.speed === speed} onClick={() => setSpeed(speed)}>
              {speed}×
            </button>
          ))}
        </div>
        <Legend ships={ships} />
        {!connected && <p className="offline">Sunucuya bağlanılamıyor, yeniden deneniyor</p>}
      </header>
      <ShipMap
        ships={ships}
        targets={targets}
        selected={selected}
        target={target}
        trail={current?.trail ?? NO_TRAIL}
        focus={focus}
        onSelect={select}
        onTarget={selectTarget}
      />
      <aside>
        {ship ? (
          <ShipCard ship={ship} info={current} onClose={() => setSelected(null)} />
        ) : target ? (
          <TargetCard target={target} onClose={() => setTargetId(null)} />
        ) : (
          <p className="hint">
            {selected
              ? "Bu gemi şu an haritada değil. Uzun süredir mesaj göndermiyor."
              : "Bilgilerini, izini ve bulunabileceği alanı görmek için bir gemiye tıkla."}
          </p>
        )}
        <Radar scenes={visible} onPick={pickTarget} />
        <Events events={events} onPick={pick} />
      </aside>
    </div>
  );
}
