import type { Outcome, Status } from "./api";

export function fmtSpeedup(x: number | null | undefined): string {
  if (x === null || x === undefined) return "—";
  return `${x.toFixed(x >= 10 ? 1 : 2)}×`;
}

export function fmtUs(x: number | null | undefined): string {
  if (x === null || x === undefined) return "—";
  if (x >= 1e6) return `${(x / 1e6).toFixed(2)} s`;
  if (x >= 1e3) return `${(x / 1e3).toFixed(2)} ms`;
  return `${x.toFixed(x >= 100 ? 0 : 2)} µs`;
}

export function fmtDuration(ms: number | null | undefined): string {
  if (!ms) return "—";
  const s = Math.round(ms / 1000);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h) return `${h}h ${m}m`;
  if (m) return `${m}m ${s % 60}s`;
  return `${s}s`;
}

export function timeAgo(epochSeconds: number | null | undefined): string {
  if (!epochSeconds) return "—";
  const d = Date.now() / 1000 - epochSeconds;
  if (d < 60) return "just now";
  if (d < 3600) return `${Math.floor(d / 60)}m ago`;
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`;
  if (d < 86400 * 30) return `${Math.floor(d / 86400)}d ago`;
  return new Date(epochSeconds * 1000).toLocaleDateString();
}

export function fmtDate(epochSeconds: number | null | undefined): string {
  if (!epochSeconds) return "—";
  return new Date(epochSeconds * 1000).toLocaleString();
}

export function fmtBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1 << 20) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1 << 20)).toFixed(1)} MB`;
}

export const STATUS_STYLE: Record<Status, string> = {
  queued: "bg-amber-100 text-amber-800 ring-amber-300",
  running: "bg-sky-100 text-sky-800 ring-sky-300",
  finished: "bg-emerald-100 text-emerald-800 ring-emerald-300",
  failed: "bg-rose-100 text-rose-800 ring-rose-300",
  cancelled: "bg-zinc-200 text-zinc-700 ring-zinc-300",
  stopped: "bg-zinc-100 text-zinc-600 ring-zinc-300",
  timeout: "bg-orange-100 text-orange-800 ring-orange-300",
};

export const OUTCOME_COLOR: Record<Outcome, string> = {
  win: "#059669",
  parity: "#71717a",
  regression: "#d97706",
  incorrect: "#e11d48",
  failed: "#e11d48",
  pending: "#a1a1aa",
};

/** Colour for a speedup: a clear win is green, within 5% of parity is grey. */
export function speedupClass(x: number | null | undefined, outcome?: Outcome | null): string {
  if (outcome === "incorrect" || outcome === "failed") return "text-rose-600";
  if (x === null || x === undefined) return "text-zinc-400";
  if (x >= 1.05) return "text-emerald-600";
  if (x > 0.95) return "text-zinc-500";
  return "text-amber-600";
}

export function languageFor(filename: string | null | undefined): string {
  const f = (filename || "").toLowerCase();
  if (f.endsWith(".py")) return "python";
  if (f.endsWith(".cpp") || f.endsWith(".hpp") || f.endsWith(".h") || f.endsWith(".cu")) return "cpp";
  if (f.endsWith(".yaml") || f.endsWith(".yml")) return "yaml";
  if (f.endsWith(".json")) return "json";
  if (f.endsWith(".md")) return "markdown";
  if (f.endsWith(".sh")) return "shell";
  return "plaintext";
}
