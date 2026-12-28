export const NORMAL = 0;
export const SILENT = 1;
export const JUMPED = 2;

export const COLORS = ["#16313f", "#c75300", "#b0127b"];

export const STATUS_TEXT = {
  [NORMAL]: "Sinyal geliyor",
  [SILENT]: "Seyir hâlinde sinyali kesildi",
  [JUMPED]: "Son 10 dakikada imkânsız hızla yer değiştirdi",
};

export const VERDICTS = {
  "eşleşti": { icon: "matched", color: "#2c6e49", plural: "eşleşti", text: "AIS ile eşleşti" },
  "belirsiz": { icon: "unsure", color: "#4c6672", plural: "belirsiz", text: "Belirsiz" },
  "karanlık aday": { icon: "dark", color: "#c4001a", plural: "karanlık aday", text: "Karanlık aday" },
};

/** Çekim anından sonraki bir saat boyunca haritada kalan radar kareleri. */
export const visibleScenes = (scenes, now) => scenes.filter((s) => now >= s.t && now < s.t + 3600);

export const clock = (seconds) => new Date(seconds * 1000).toISOString().slice(11, 19);

export const number = (value, digits = 0) =>
  value.toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const distance = (meters) =>
  meters < 1000 ? `${number(meters)} m` : `${number(meters / 1000, 1)} km`;

export function duration(seconds) {
  if (seconds < 60) return `${seconds} sn önce`;
  return `${Math.floor(seconds / 60)} dk önce`;
}
