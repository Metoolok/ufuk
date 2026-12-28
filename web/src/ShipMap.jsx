import { Map as MapLibre, Marker, NavigationControl, ScaleControl, setWorkerUrl } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import { useEffect, useRef } from "react";

import { COLORS, SILENT, VERDICTS } from "./ships.js";

setWorkerUrl(workerUrl);

const CITIES = [
  ["København", 12.57, 55.68],
  ["Göteborg", 11.97, 57.71],
  ["Aarhus", 10.2, 56.16],
  ["Aalborg", 9.92, 57.05],
  ["Esbjerg", 8.45, 55.47],
  ["Kiel", 10.13, 54.32],
  ["Rostock", 12.13, 54.09],
  ["Oslo", 10.75, 59.91],
];

const collection = (features) => ({ type: "FeatureCollection", features });

/** Merkezi ve yarıçapı metre olan daireyi haritada çizilecek çokgene çevirir. */
function circle([mmsi, lon, lat, , , radius]) {
  const ring = [];
  for (let i = 0; i <= 48; i++) {
    const angle = (i / 48) * 2 * Math.PI;
    const north = (radius * Math.cos(angle)) / 111320;
    const east = (radius * Math.sin(angle)) / (111320 * Math.cos((lat * Math.PI) / 180));
    ring.push([lon + east, lat + north]);
  }
  return { type: "Feature", properties: { mmsi }, geometry: { type: "Polygon", coordinates: [ring] } };
}

function point([mmsi, lon, lat, knots, course, , , status]) {
  return {
    type: "Feature",
    properties: { mmsi, course, icon: `${knots > 1 ? "arrow" : "dot"}-${status}`, status },
    geometry: { type: "Point", coordinates: [lon, lat] },
  };
}

function radarPoint({ id, lon, lat, verdict }) {
  const rank = Object.keys(VERDICTS).indexOf(verdict);
  return {
    type: "Feature",
    properties: { id, icon: VERDICTS[verdict].icon, rank },
    geometry: { type: "Point", coordinates: [lon, lat] },
  };
}

/** Radar hedefi: eşleşen boş kare, belirsiz boş daire, karanlık aday dolu baklava. */
function drawTarget({ icon, color }) {
  const size = 44;
  const c = new OffscreenCanvas(size, size).getContext("2d");
  c.beginPath();
  if (icon === "matched") c.rect(9, 9, 26, 26);
  else if (icon === "unsure") c.arc(22, 22, 14, 0, 2 * Math.PI);
  else {
    c.moveTo(22, 4);
    c.lineTo(40, 22);
    c.lineTo(22, 40);
    c.lineTo(4, 22);
    c.closePath();
  }
  c.strokeStyle = "#f6f8f7";
  c.lineWidth = 7;
  c.stroke();
  c.strokeStyle = color;
  c.lineWidth = 3.5;
  c.stroke();
  if (icon === "dark") {
    c.fillStyle = color;
    c.fill();
  }
  return c.getImageData(0, 0, size, size);
}

function drawIcon(shape, color) {
  const size = 36;
  const canvas = new OffscreenCanvas(size, size);
  const c = canvas.getContext("2d");
  c.fillStyle = color;
  c.strokeStyle = "#f6f8f7";
  c.lineWidth = 2;
  c.beginPath();
  if (shape === "arrow") {
    c.moveTo(18, 3);
    c.lineTo(27, 31);
    c.lineTo(18, 25);
    c.lineTo(9, 31);
    c.closePath();
  } else {
    c.arc(18, 18, 7, 0, 2 * Math.PI);
  }
  c.stroke();
  c.fill();
  return c.getImageData(0, 0, size, size);
}

function addLayers(map) {
  for (const id of ["areas", "trail", "chosen", "radar", "ships"])
    map.addSource(id, { type: "geojson", data: collection([]) });

  for (const [status, color] of COLORS.entries())
    for (const shape of ["arrow", "dot"])
      map.addImage(`${shape}-${status}`, drawIcon(shape, color), { pixelRatio: 2 });

  map.addLayer({
    id: "areas",
    type: "fill",
    source: "areas",
    paint: { "fill-color": COLORS[SILENT], "fill-opacity": 0.13 },
  });
  map.addLayer({
    id: "areas-edge",
    type: "line",
    source: "areas",
    paint: { "line-color": COLORS[SILENT], "line-width": 1, "line-opacity": 0.6 },
  });
  map.addLayer({
    id: "trail",
    type: "line",
    source: "trail",
    paint: { "line-color": "#16313f", "line-width": 2, "line-dasharray": [2, 1.5] },
  });
  map.addLayer({
    id: "chosen",
    type: "circle",
    source: "chosen",
    paint: {
      "circle-radius": 15,
      "circle-color": "rgba(255,255,255,0.45)",
      "circle-stroke-color": "#16313f",
      "circle-stroke-width": 2,
    },
  });
  for (const verdict of Object.values(VERDICTS))
    map.addImage(verdict.icon, drawTarget(verdict), { pixelRatio: 2 });
  map.addLayer({
    id: "radar",
    type: "symbol",
    source: "radar",
    layout: {
      "icon-image": ["get", "icon"],
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
      "icon-size": ["interpolate", ["linear"], ["zoom"], 5, 0.6, 8, 0.9, 12, 1.4],
      "symbol-sort-key": ["get", "rank"],
    },
  });
  map.addLayer({
    id: "ships",
    type: "symbol",
    source: "ships",
    layout: {
      "icon-image": ["get", "icon"],
      "icon-rotate": ["get", "course"],
      "icon-rotation-alignment": "map",
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
      "icon-size": ["interpolate", ["linear"], ["zoom"], 5, 0.55, 8, 0.85, 12, 1.3],
      "symbol-sort-key": ["get", "status"],
    },
  });
}

export default function ShipMap({ ships, targets, selected, target, trail, focus, onSelect, onTarget }) {
  const box = useRef(null);
  const map = useRef(null);
  const ready = useRef(false);
  const draw = useRef(() => {});

  draw.current = () => {
    if (!ready.current) return;
    const chosen = ships.find((ship) => ship[0] === selected);
    const areas = ships.filter((ship) => ship[7] === SILENT || ship === chosen);
    const line = chosen ? [...trail, [chosen[1], chosen[2]]] : trail;
    const set = (id, features) => map.current.getSource(id).setData(collection(features));

    set("ships", ships.map(point));
    set("areas", areas.map(circle));
    set("radar", targets.map(radarPoint));
    set("chosen", chosen ? [point(chosen)] : target ? [radarPoint(target)] : []);
    set(
      "trail",
      line.length > 1
        ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: line } }]
        : [],
    );
  };

  useEffect(() => {
    const m = new MapLibre({
      container: box.current,
      center: [11, 56.2],
      zoom: 6.4,
      minZoom: 4.5,
      maxBounds: [
        [-5, 50],
        [27, 63],
      ],
      dragRotate: false,
      attributionControl: { compact: false, customAttribution: "AIS: Danish Maritime Authority. Radar: Copernicus Sentinel-1. Kara: Natural Earth" },
      style: {
        version: 8,
        sources: { land: { type: "geojson", data: "/land.json" } },
        layers: [
          { id: "sea", type: "background", paint: { "background-color": "#d3e3ea" } },
          { id: "land", type: "fill", source: "land", paint: { "fill-color": "#ebe0b8" } },
          {
            id: "coast",
            type: "line",
            source: "land",
            paint: { "line-color": "#8f8457", "line-width": 0.8 },
          },
        ],
      },
    });
    map.current = m;
    m.addControl(new NavigationControl({ showCompass: false }), "bottom-left");
    m.addControl(new ScaleControl({ unit: "nautical" }), "bottom-left");

    for (const [name, lon, lat] of CITIES) {
      const label = document.createElement("span");
      label.className = "city";
      label.textContent = name;
      new Marker({ element: label }).setLngLat([lon, lat]).addTo(m);
    }

    m.on("load", () => {
      addLayers(m);
      ready.current = true;
      draw.current();
    });
    m.on("click", (event) => {
      const { x, y } = event.point;
      const near = [
        [x - 6, y - 6],
        [x + 6, y + 6],
      ];
      const hit = ready.current && m.queryRenderedFeatures(near, { layers: ["ships", "radar"] })[0];
      if (hit?.layer.id === "radar") onTarget(hit.properties.id);
      else onSelect(hit ? hit.properties.mmsi : null);
    });
    for (const layer of ["ships", "radar"]) {
      m.on("mousemove", layer, () => (m.getCanvas().style.cursor = "pointer"));
      m.on("mouseleave", layer, () => (m.getCanvas().style.cursor = ""));
    }

    return () => {
      ready.current = false;
      m.remove();
    };
  }, [onSelect, onTarget]);

  useEffect(() => draw.current(), [ships, targets, selected, target, trail]);

  useEffect(() => {
    if (focus) map.current.easeTo({ center: focus.center, zoom: focus.zoom ?? Math.max(map.current.getZoom(), 9) });
  }, [focus]);

  return <div className="map" ref={box} />;
}
