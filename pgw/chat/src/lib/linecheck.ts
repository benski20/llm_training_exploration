// Display helpers for the line check report (POST /api/linecheck).

import type { LineReport } from "../api/types";

function ms(v: number | null): string {
  return v === null || !Number.isFinite(v) ? "not measured" : `${v < 10 ? v.toFixed(1) : Math.round(v)} ms`;
}

function mbit(v: number | null): string {
  return v === null || !Number.isFinite(v) ? "not measured" : `${v < 10 ? v.toFixed(1) : Math.round(v)} Mbit/s`;
}

/** The loaded RTT: the worse of the two directions. */
export function loadedRtt(r: LineReport): number | null {
  const xs = [r.loaded_down_rtt_ms, r.loaded_up_rtt_ms].filter((x): x is number => x !== null && Number.isFinite(x));
  return xs.length ? Math.max(...xs) : null;
}

export function lineFigures(r: LineReport): [string, string][] {
  const link = r.interface === "wifi" ? "Wi-Fi" : r.interface === "wired" ? "Wired" : "Unknown";
  const tps = r.model_tok_s;
  return [
    ["Idle round trip", ms(r.idle_rtt_ms)],
    ["Under load", ms(loadedRtt(r))],
    ["Download", mbit(r.down_mbit)],
    ["Upload", mbit(r.up_mbit)],
    ["Connection", link],
    ["Expected speed (7B)", tps === null || !Number.isFinite(tps) ? "not estimated" : `about ${tps < 10 ? tps.toFixed(2) : Math.round(tps)} tok/s`],
  ];
}

export function gradeTone(g: string): "ok" | "warn" | "bad" | "info" {
  if (g === "A" || g === "B") return "ok";
  if (g === "C" || g === "D") return "warn";
  if (g === "F") return "bad";
  return "info";
}
