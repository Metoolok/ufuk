import { useEffect, useRef, useState } from "react";

import { SILENT } from "./ships.js";

export const DEMO = new URLSearchParams(window.location.search).has("demo");

const wait = (seconds) => new Promise((done) => setTimeout(done, seconds * 1000));

/** Koşul sağlanınca değerini verir, süre dolarsa null. */
async function until(check, seconds) {
  for (let i = 0; i < seconds * 5; i++) {
    const found = check();
    if (found) return found;
    await wait(0.2);
  }
  return null;
}

/** Bu sekmeyi kaydeder. İzin verilmezse demo kayıtsız oynar. */
async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: 30, cursor: "never" },
      audio: false,
      preferCurrentTab: true,
    });
    const type = ["video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
    const recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 8_000_000 });
    const chunks = [];
    recorder.ondataavailable = (event) => chunks.push(event.data);
    recorder.start(1000);
    return () =>
      new Promise((done) => {
        recorder.onstop = () => {
          stream.getTracks().forEach((track) => track.stop());
          const link = document.createElement("a");
          link.href = URL.createObjectURL(new Blob(chunks, { type }));
          link.download = "ufuk-demo.webm";
          link.click();
          done();
        };
        if (recorder.state === "inactive") recorder.onstop();
        else recorder.stop();
      });
  } catch {
    return null;
  }
}

/** Haritayı kendi kendine gezdiren tanıtım. `app` her çizimde güncel durumu ve işlevleri taşır. */
export function useDemo(app) {
  const [caption, setCaption] = useState("");
  const [stage, setStage] = useState("ready");
  const now = useRef(app);
  useEffect(() => {
    now.current = app;
  });

  const play = async () => {
    setStage("playing");
    now.current.clear();
    const save = await startRecording();
    // Model ilk soruda belleğe yükleniyor. Video beklemesin diye önden ısıtılır.
    fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: "En riskli gemi hangisi?", mmsi: null }),
    }).catch(() => {});

    now.current.look([10.2, 56.2], 6.4);
    now.current.setSpeed(10);
    await until(() => now.current.ships.length > 0, 20);
    setCaption(
      `UFUK replays real ship signals (AIS): ${now.current.ships.length.toLocaleString("en-US")} ships around Denmark, 10 February 2025.`,
    );
    await wait(6);

    if (now.current.targets.length === 0) {
      setCaption("Playing at 60× until the satellite radar image arrives.");
      now.current.setSpeed(60);
      await until(() => now.current.targets.length > 0, 90);
      now.current.setSpeed(10);
    }
    now.current.look([7.1, 56.3], 7.2);
    setCaption("Radar targets: green matches an AIS track, grey is uncertain, red has no AIS signal to explain it.");
    await wait(8);

    const dark = now.current.targets.filter((t) => t.verdict === "karanlık aday");
    const target = dark.find((t) => t.later !== null) ?? dark[0];
    if (target) {
      now.current.pickTarget(target);
      setCaption(
        target.later === null
          ? "This object is on radar, but no ship reported a position here."
          : `No AIS signal explained this object. ${target.later} minutes later ${target.ship ?? "a ship"} appeared close by.`,
      );
      await wait(9);
    }

    const silent = now.current.ships
      .filter((s) => s[7] === SILENT && s[1] > 5 && s[1] < 15 && s[5] < 9000)
      .sort((a, b) => b[5] - a[5])[0];
    if (silent) {
      now.current.pick(silent[0], 8.6);
      setCaption("This ship lost its signal. The circle shows where it can be, with 95% probability.");
      await wait(7);
    }

    const here = new Set(now.current.ships.map((s) => s[0]));
    const risky = now.current.risks.filter((r) => here.has(r.mmsi) && r.points >= 30);
    const risk = risky.find((r) => r.reasons[0].kind === "sessizlik") ?? risky[0];
    if (risk) {
      now.current.pick(risk.mmsi, 9);
      setCaption("Every ship gets a risk score from 0 to 100, always with its reasons.");
      await wait(7);
      setCaption("“Why is this ship on the list?” A local language model answers and cites its evidence.");
      await now.current.ask("Bu gemi neden listede?");
      await wait(8);
      setCaption("“Where will it be tomorrow?” It does not guess.");
      await now.current.ask("Bu gemi yarın nerede olacak?");
      await wait(6);
    }

    now.current.clear();
    now.current.look([10.2, 56.2], 6.4);
    setCaption("UFUK never calls a ship guilty. The decision stays with a human.");
    await wait(6);
    await save?.();
    setCaption("");
    setStage(save ? "saved" : "ready");
  };

  return { caption, stage, play };
}
