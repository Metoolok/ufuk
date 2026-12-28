import { useCallback, useEffect, useMemo, useRef, useState } from "react";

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
  riskAt,
  visibleScenes,
} from "./ships.js";
import { DEMO, useDemo } from "./useDemo.js";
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

function RiskReasons({ risk }) {
  return (
    <div className="why">
      <p className="points">
        <b style={{ color: risk.color }}>{risk.points}</b> risk puanı, {risk.level}
      </p>
      <ul>
        {risk.reasons.map((reason) => (
          <li key={reason.kind}>
            <time>{clock(reason.t).slice(0, 5)}</time>
            <span>{reason.text}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Assistant({ selected, onPick, remote }) {
  const [text, setText] = useState("");
  const [asked, setAsked] = useState(null);
  const [reply, setReply] = useState(null);

  const submit = (event) => {
    event.preventDefault();
    const question = text.trim();
    if (question.length >= 2 && (!asked || reply)) ask(question);
  };

  const ask = async (question) => {
    setAsked(question);
    setReply(null);
    setText("");
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: question, mmsi: selected }),
      });
      const body = await response.json();
      setReply(response.ok ? body : { text: body.detail, facts: [] });
    } catch {
      setReply({ text: "Sunucuya ulaşılamadı. Yeniden dene.", facts: [] });
    }
  };

  useEffect(() => {
    remote.current = ask; // demo, soruları buradan sorar
  });

  return (
    <section className="assistant">
      <h2>Kayıtlara sor</h2>
      <form onSubmit={submit}>
        <input
          value={text}
          onChange={(event) => setText(event.target.value)}
          placeholder={selected ? "Bu gemi neden listede?" : "En riskli gemi hangisi?"}
          aria-label="Asistana soru"
          maxLength={500}
        />
        <button>Sor</button>
      </form>
      <div aria-live="polite">
        {asked && <p className="asked">{asked}</p>}
        {asked && !reply && <p className="wait">Kayıtlara bakılıyor…</p>}
        {reply && <p>{reply.text}</p>}
      </div>
      {reply?.facts.length > 0 && (
        <ul>
          {reply.facts.map((fact) => {
            const mmsi = Number(fact.text.match(/\((\d{9})\)/)?.[1]);
            return (
              <li key={fact.no}>
                <b>{fact.no}</b>
                {mmsi ? <button onClick={() => onPick(mmsi)}>{fact.text}</button> : <span>{fact.text}</span>}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

function Risks({ risks, onPick }) {
  if (risks.length === 0) return null;
  return (
    <section className="risks">
      <h2>Önce bakılacak gemiler</h2>
      {risks.slice(0, 6).map((risk) => (
        <button key={risk.mmsi} onClick={() => onPick(risk.mmsi)}>
          <b style={{ color: risk.color }}>{risk.points}</b>
          <span>{risk.name ?? risk.mmsi}</span>
          <small>{risk.reasons[0].text}</small>
        </button>
      ))}
    </section>
  );
}

function ShipCard({ ship, info, risk, onClose }) {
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
      {risk && <RiskReasons risk={risk} />}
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
  const [entries, setEntries] = useState([]);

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
    fetch("/api/risk")
      .then((response) => (response.ok ? response.json() : []))
      .then(setEntries)
      .catch(() => {});
  }, [connected]);

  const visible = useMemo(() => visibleScenes(scenes, minute * 60), [scenes, minute]);
  const targets = useMemo(() => visible.flatMap((scene) => scene.targets), [visible]);
  const risks = useMemo(
    () =>
      entries
        .map((entry) => riskAt(entry, minute * 60))
        .filter(Boolean)
        .sort((a, b) => b.points - a.points),
    [entries, minute],
  );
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
  const pick = (mmsi, zoom) => {
    select(mmsi);
    const found = ships.find((s) => s[0] === mmsi);
    if (found) setFocus({ center: [found[1], found[2]], zoom });
  };
  const askRemote = useRef(null);
  const side = useRef(null);
  const demo = useDemo({
    ships,
    targets,
    risks,
    setSpeed,
    pick,
    pickTarget,
    look: (center, zoom) => setFocus({ center, zoom }),
    clear: () => {
      select(null);
      side.current?.scrollTo(0, 0);
    },
    ask: (question) => {
      const box = side.current?.querySelector(".assistant");
      if (box) side.current.scrollTo({ top: box.offsetTop - side.current.offsetTop, behavior: "smooth" });
      return askRemote.current(question);
    },
  });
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
      {DEMO && demo.caption && <p className="caption">{demo.caption}</p>}
      {DEMO && demo.stage !== "playing" && (
        <div className="start">
          <button onClick={demo.play}>{demo.stage === "saved" ? "Yeniden çek" : "Demoyu başlat ve kaydet"}</button>
          <p>
            {demo.stage === "saved"
              ? "Video İndirilenler klasörüne ufuk-demo.webm adıyla kaydedildi."
              : "Chrome sorunca bu sekmeyi paylaş. Yaklaşık bir buçuk dakika hiçbir şeye dokunma."}
          </p>
        </div>
      )}
      <aside ref={side}>
        {ship ? (
          <ShipCard
            ship={ship}
            info={current}
            risk={risks.find((risk) => risk.mmsi === selected)}
            onClose={() => setSelected(null)}
          />
        ) : target ? (
          <TargetCard target={target} onClose={() => setTargetId(null)} />
        ) : (
          <p className="hint">
            {selected
              ? "Bu gemi şu an haritada değil. Uzun süredir mesaj göndermiyor."
              : "Bilgilerini, izini ve bulunabileceği alanı görmek için bir gemiye tıkla."}
          </p>
        )}
        <Assistant selected={selected} onPick={pick} remote={askRemote} />
        <Risks risks={risks} onPick={pick} />
        <Radar scenes={visible} onPick={pickTarget} />
        <Events events={events} onPick={pick} />
      </aside>
    </div>
  );
}
