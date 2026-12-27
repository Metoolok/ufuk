import { useEffect, useRef, useState } from "react";

const MAX_EVENTS = 50;

/** Sunucuya bağlanır, her saniye gelen tabloyu verir. Bağlantı koparsa yeniden dener. */
export function useLive() {
  const [frame, setFrame] = useState(null);
  const [events, setEvents] = useState([]);
  const [connected, setConnected] = useState(false);
  const socket = useRef(null);

  useEffect(() => {
    let closed = false;
    let retry;

    function connect() {
      const ws = new WebSocket(`ws://${location.host}/ws`);
      socket.current = ws;
      ws.onopen = () => setConnected(true);
      ws.onmessage = (message) => {
        const data = JSON.parse(message.data);
        setFrame(data);
        if (data.restarted) setEvents(data.events);
        else if (data.events.length)
          setEvents((old) => [...data.events.toReversed(), ...old].slice(0, MAX_EVENTS));
      };
      ws.onclose = () => {
        setConnected(false);
        if (!closed) retry = setTimeout(connect, 2000);
      };
    }

    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      socket.current.close();
    };
  }, []);

  const setSpeed = (speed) => socket.current?.send(JSON.stringify({ speed }));
  return { frame, events, connected, setSpeed };
}
