// Run-level charts: where the model's ops sit on the card's roofline, how each kernel's best
// speedup moved trial by trial, and a kernel's unitrace counters per trial.
//
// Palette (dataviz reference instance, validated): categorical slots 1-3 all-pairs for lines and
// scatter, 1-4 adjacent for stacked segments; three light slots sit under 3:1 on white, so every
// chart carries direct labels or a table. "Other" is neutral gray, never a hue.
import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import {
  CartesianGrid, LabelList, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter,
  ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import { api, type InModel, type InModelResult, type KernelTree, type RooflinePoint, type TrialProfile, type Card as CardInfo } from "../lib/api";
import { fmtSpeedup } from "../lib/format";
import { Card, Empty, Spinner } from "./ui";

export const SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"];
const OTHER = "#a1a1aa";
const INK = "#52514e";
const GRID = "#ececea";

const pct = (v: number | null | undefined, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);
const num = (v: number | null | undefined, d = 1) => (v == null ? "—" : v >= 100 ? v.toFixed(0) : v.toFixed(d));

function TooltipBox({ children }: { children: React.ReactNode }) {
  return <div className="max-w-xs rounded-md bg-white px-3 py-2 text-xs text-zinc-700 shadow-lg ring-1 ring-zinc-200">{children}</div>;
}

/** The model's ops on the card's roofline: x = FLOP per byte, y = achieved TFLOP/s, both log.
 *  An op being optimized shows twice: where the original ran, and where its optimized kernel
 *  lands (same intensity, the kernel's best correct speedup applied), joined by a segment. */
export function RooflineCard({ runId }: { runId: string }) {
  const q = useQuery({ queryKey: ["roofline", runId], queryFn: () => api.roofline(runId), retry: false });
  const m = q.data;
  const peakDtype = useMemo(() => {
    const share: Record<string, number> = {};
    for (const p of m?.points ?? []) if (p.dtype) share[p.dtype] = (share[p.dtype] ?? 0) + (p.share ?? 0);
    return Object.entries(share).sort((a, b) => b[1] - a[1])[0]?.[0] ?? "bfloat16";
  }, [m]);
  if (q.isLoading) return <Card title="Model roofline"><Spinner /></Card>;
  if (!m || !m.points.length) return <Card title="Model roofline"><Empty>No costed ops yet: the roofline appears after analysis.</Empty></Card>;
  const card = m.card;
  const plotted = m.points.filter((p) => p.intensity && p.tflops > 0);
  const memOnly = m.points.length - plotted.length;
  const bw = card?.bandwidth_gbs ?? null;
  const peak = card?.matmul_tflops[peakDtype] ?? null;
  const xs = plotted.map((p) => p.intensity!);
  const ys = plotted.flatMap((p) => (p.opt_tflops ? [p.tflops, p.opt_tflops] : [p.tflops]));
  const ridge = bw && peak ? (peak * 1000) / bw : null;
  const xMin = Math.max(1e-3, Math.min(...xs) / 2);
  const xMax = Math.max(...xs, ridge ? ridge * 4 : 0) * 2;
  const yMin = Math.max(1e-4, Math.min(...ys) / 3);
  const yMax = Math.max(...ys, peak ?? 0) * 1.6;
  const roof = bw && peak && ridge
    ? [{ x: xMin, y: (bw * xMin) / 1000 }, { x: ridge, y: peak }, { x: xMax, y: peak }]
    : bw ? [{ x: xMin, y: (bw * xMin) / 1000 }, { x: xMax, y: (bw * xMax) / 1000 }] : [];
  const chosen = plotted.filter((p) => p.chosen);
  const other = plotted.filter((p) => !p.chosen);
  const moved = chosen.filter((p) => p.opt_tflops);
  const anyOpt = m.points.some((p) => p.speedup != null);
  const top = [...m.points].sort((a, b) => (b.share ?? 0) - (a.share ?? 0)).slice(0, 12);
  const ticks = (lo: number, hi: number) => {
    const out: number[] = [];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) out.push(10 ** e);
    return out;
  };
  return (
    <Card title="Model roofline" actions={card && <span className="text-[11px] text-zinc-500">{card.host ? `CPU: ${card.name ?? "host"}, ${card.host.threads ?? "?"} threads on CPUs ${card.host.cpus ?? "?"}` : card.name} · measured {card.bandwidth_gbs} GB/s{card.host?.bandwidth_gbs_one_writer ? ` (${card.host.bandwidth_gbs_one_writer} from one core)` : ""} · {peakDtype} matmul {peak ?? "?"} TFLOP/s</span>}>
      <div className="p-3">
        {m.xforge && (
          <p className="mb-2 text-xs text-zinc-700">
            <span className="font-medium">X-Forge:</span> the model takes {(m.xforge.us / 1000).toLocaleString(undefined, { maximumFractionDigits: 1 })} ms ({m.xforge.of}); at the {card?.host ? "machine's" : "card's"} measured roofs it could take {(m.xforge.bound_us / 1000).toLocaleString(undefined, { maximumFractionDigits: 1 })} ms, an efficiency of {pct(m.xforge.eff, 0)} over the {pct(m.xforge.bounded_share, 0)} of its time it can bound.
          </p>
        )}
        <ResponsiveContainer width="100%" height={340}>
          <ScatterChart margin={{ top: 10, right: 24, bottom: 18, left: 6 }}>
            <CartesianGrid stroke={GRID} />
            <XAxis type="number" dataKey="x" scale="log" domain={[xMin, xMax]} ticks={ticks(xMin, xMax)} allowDataOverflow
              tickFormatter={(v: number) => (v >= 1 ? `${v}` : v.toString())} fontSize={11} stroke={INK}
              label={{ value: "arithmetic intensity (FLOP / byte)", position: "insideBottom", offset: -10, fontSize: 11, fill: INK }} />
            <YAxis type="number" dataKey="y" scale="log" domain={[yMin, yMax]} ticks={ticks(yMin, yMax)} allowDataOverflow
              tickFormatter={(v: number) => `${v}`} fontSize={11} stroke={INK} width={56}
              label={{ value: "achieved TFLOP/s", angle: -90, position: "insideLeft", fontSize: 11, fill: INK }} />
            <ZAxis type="number" dataKey="z" range={[36, 520]} />
            <Tooltip cursor={false} content={({ payload }) => {
              const d = payload?.[0]?.payload as { p?: RooflinePoint; opt?: boolean } | undefined;
              const p = d?.p;
              if (!p) return null;
              const roofAt = bw ? Math.min(peak ?? Infinity, (bw * (p.intensity ?? 0)) / 1000) : null;
              if (d?.opt && p.opt_tflops != null) return (
                <TooltipBox>
                  <div className="font-mono font-semibold text-zinc-900">{p.name} · optimized</div>
                  <div className="text-zinc-500">{p.size ?? "one size"} · {p.dtype ?? "?"} · kernel {p.kernel}</div>
                  <div className="mt-1"><b>{fmtSpeedup(p.speedup!)}</b> best correct trial: {num(p.us_per_call, 2)} → {num(p.opt_us_per_call, 2)} µs / call</div>
                  <div>{num(p.opt_gbs, 0)} GB/s{bw ? ` (${pct(p.opt_gbs! / bw, 0)} of DRAM roof)` : ""} · {num(p.opt_tflops, 2)} TFLOP/s{roofAt ? ` · roof here ${num(roofAt, 2)}` : ""}</div>
                  <div className="mt-1 text-zinc-500">Estimated: the kernel's speedup over its scored shapes, applied to this size.</div>
                </TooltipBox>
              );
              return (
                <TooltipBox>
                  <div className="font-mono font-semibold text-zinc-900">{p.name}</div>
                  <div className="text-zinc-500">{p.size ?? "one size"} · {p.dtype ?? "?"}{p.chosen ? (p.speedup != null ? " · original" : " · being optimized") : ""}</div>
                  <div className="mt-1">{pct(p.share)} of device time · {num(p.us_per_call, 2)} µs × {num(p.calls, 0)} calls</div>
                  <div>{num(p.intensity, 2)} FLOP/B · {num(p.gbs, 0)} GB/s{bw ? ` (${pct(p.gbs / bw, 0)} of DRAM roof)` : ""}</div>
                  <div>{num(p.tflops, 2)} TFLOP/s{roofAt ? ` · roof here ${num(roofAt, 2)}` : ""}</div>
                  {p.eff != null && <div>efficiency vs its bound: <b>{pct(p.eff, 0)}</b></div>}
                </TooltipBox>
              );
            }} />
            <Legend verticalAlign="top" height={26} iconSize={10} wrapperStyle={{ fontSize: 11, color: INK }} />
            {roof.length > 0 && (
              <Scatter name={`roof: ${bw} GB/s${peak ? `, ${peak} TFLOP/s` : ""}`} data={roof} line={{ stroke: INK, strokeWidth: 2 }} lineType="joint" fill={INK} shape={() => <g />} isAnimationActive={false} legendType="line" />
            )}
            <Scatter name="other ops" data={other.map((p) => ({ x: p.intensity, y: p.tflops, z: p.share ?? 0, p }))} fill={OTHER} fillOpacity={0.55} stroke="#ffffff" strokeWidth={2} isAnimationActive={false} />
            {moved.map((p, i) => (
              <ReferenceLine key={`mv${i}`} segment={[{ x: p.intensity!, y: p.tflops }, { x: p.intensity!, y: p.opt_tflops! }]}
                stroke={SERIES[1]} strokeWidth={1.5} strokeDasharray="3 3" ifOverflow="hidden" />
            ))}
            <Scatter name={anyOpt ? "being optimized: original" : "being optimized"} data={chosen.map((p) => ({ x: p.intensity, y: p.tflops, z: p.share ?? 0, p, label: p.opt_tflops ? "" : p.name.slice(0, 22) }))} fill={SERIES[0]} fillOpacity={0.85} stroke="#ffffff" strokeWidth={2} isAnimationActive={false}>
              <LabelList dataKey="label" position="right" fontSize={10} fill={INK} />
            </Scatter>
            {moved.length > 0 && (
              <Scatter name="optimized (best correct trial)" data={moved.map((p) => ({ x: p.intensity, y: p.opt_tflops, z: p.share ?? 0, p, opt: true, label: `${p.name.slice(0, 18)} ${fmtSpeedup(p.speedup!)}` }))} fill={SERIES[1]} fillOpacity={0.9} stroke="#ffffff" strokeWidth={2} isAnimationActive={false}>
                <LabelList dataKey="label" position="right" fontSize={10} fill={INK} />
              </Scatter>
            )}
          </ScatterChart>
        </ResponsiveContainer>
        <div className="mt-1 text-[11px] text-zinc-500">
          One dot per op and size it ran at; area = its share of the model's original {card?.host ? "time" : "device time"}. Below the sloped roof an op is memory-bound; under the flat roof, compute-bound. Roofs are {card?.host ? "this machine's measured peaks, on the cores the run was pinned to" : "this card's measured peaks"}, not datasheet numbers.
          {moved.length > 0 && " An optimized op moves straight up (same bytes and FLOPs, less time) to where its kernel's best correct trial lands; that speedup is measured over the kernel's scored shapes, so per size it is an estimate."}
          {memOnly > 0 && ` ${memOnly} op sizes with no FLOPs (copies, norms counted as bytes only) are in the table, not the plot.`}
          {m.uncosted_ops > 0 && ` ${m.uncosted_ops} ops (${pct(m.uncosted_share)} of time) have no cost model.`}
        </div>
        <div className="mt-3 overflow-auto">
          <table className="data w-full text-xs">
            <thead><tr><th>Op</th><th>Size</th><th className="text-right">Time</th><th className="text-right">µs / call</th><th className="text-right">FLOP/B</th><th className="text-right">GB/s</th><th className="text-right">of DRAM roof</th><th className="text-right">TFLOP/s</th><th className="text-right">vs its bound</th>{anyOpt && <><th className="text-right">optimized µs / call</th><th className="text-right">optimized of DRAM roof</th><th className="text-right">speedup</th></>}</tr></thead>
            <tbody>
              {top.map((p, i) => (
                <tr key={i}>
                  <td className="font-mono text-[11px]">{p.chosen && <span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: SERIES[0] }} title="being optimized" />}{p.name}</td>
                  <td className="font-mono text-[11px] text-zinc-500">{p.size ?? "—"}</td>
                  <td className="text-right tabular-nums">{pct(p.share)}</td>
                  <td className="text-right tabular-nums">{num(p.us_per_call, 2)}</td>
                  <td className="text-right tabular-nums">{num(p.intensity, 2)}</td>
                  <td className="text-right tabular-nums">{num(p.gbs, 0)}</td>
                  <td className="text-right tabular-nums">{bw ? pct(p.gbs / bw, 0) : "—"}</td>
                  <td className="text-right tabular-nums">{num(p.tflops, 2)}</td>
                  <td className="text-right tabular-nums">{pct(p.eff, 0)}</td>
                  {anyOpt && <>
                    <td className="text-right tabular-nums">{p.opt_us_per_call != null ? num(p.opt_us_per_call, 2) : "—"}</td>
                    <td className="text-right tabular-nums">{bw && p.opt_gbs != null ? pct(p.opt_gbs / bw, 0) : "—"}</td>
                    <td className="text-right tabular-nums">{p.speedup != null ? fmtSpeedup(p.speedup) : "—"}</td>
                  </>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </Card>
  );
}

/** Each kernel's best speedup so far, by trial number: one line per kernel. */
export function RunProgressCard({ trees }: { trees: KernelTree[] }) {
  const { rows, names } = useMemo(() => {
    const names = trees.filter((t) => t.trials.length).map((t) => t.kernel);
    const n = Math.max(0, ...trees.map((t) => t.trials.length));
    const rows: Record<string, number | null>[] = Array.from({ length: n }, (_, i) => ({ trial: i + 1 }));
    for (const t of trees) {
      let best: number | null = null;
      t.trials.forEach((tr, i) => {
        const s = tr.outcome === "parity" && tr.speedup == null ? 1 : tr.speedup;
        if ((tr.outcome === "win" || tr.outcome === "parity" || tr.outcome === "regression") && s != null) best = best == null ? s : Math.max(best, s);
        rows[i][t.kernel] = best;
      });
    }
    return { rows, names };
  }, [trees]);
  if (!names.length) return <Card title="Run progress"><Empty>No trials yet. One line per kernel appears here as trials are measured.</Empty></Card>;
  const shown = names.slice(0, 3); // three hues validate all-pairs; more kernels fold to gray
  const all = rows.flatMap((r) => names.map((k) => r[k])).filter((v): v is number => v != null);
  const top = Math.max(1.15, ...all) * 1.06;
  const bottom = Math.min(0.85, ...all) * 0.94;
  return (
    <Card title="Run progress" actions={<span className="text-[11px] text-zinc-500">best correct speedup so far, per kernel</span>}>
      <div className="p-3">
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={rows} margin={{ top: 10, right: 90, bottom: 14, left: 0 }}>
            <CartesianGrid stroke={GRID} />
            <XAxis dataKey="trial" type="number" domain={[1, Math.max(2, rows.length)]} allowDecimals={false} fontSize={11} stroke={INK}
              label={{ value: "trial", position: "insideBottom", offset: -6, fontSize: 11, fill: INK }} />
            <YAxis domain={[bottom, top]} tickFormatter={(v: number) => `${v.toFixed(2)}×`} fontSize={11} width={52} stroke={INK} />
            <ReferenceLine y={1} stroke={INK} strokeDasharray="4 4" label={{ value: "baseline", position: "insideBottomLeft", fontSize: 10, fill: INK }} />
            <Tooltip content={({ payload, label }) => (payload?.length ? (
              <TooltipBox>
                <div className="font-semibold text-zinc-900">trial {label}</div>
                {payload.map((e) => <div key={String(e.dataKey)}><span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: e.color }} />{String(e.dataKey)}: <b>{e.value == null ? "no correct trial yet" : fmtSpeedup(e.value as number)}</b></div>)}
              </TooltipBox>
            ) : null)} />
            <Legend verticalAlign="top" height={24} iconSize={10} wrapperStyle={{ fontSize: 11, color: INK }} />
            {names.map((k) => {
              const i = shown.indexOf(k);
              const color = i >= 0 ? SERIES[i] : OTHER;
              return (
                <Line key={k} dataKey={k} type="stepAfter" stroke={color} strokeWidth={2} connectNulls={false} isAnimationActive={false}
                  dot={{ r: 4, fill: color, stroke: "#ffffff", strokeWidth: 2 }} activeDot={{ r: 5 }}>
                  <LabelList dataKey={k} content={(props) => {
                    const { x, y, index, value } = props as { x: number; y: number; index: number; value: number | null };
                    const last = rows.reduce((at, r, j) => (r[k] != null ? j : at), -1);
                    if (index !== last || value == null) return null;
                    return <text x={x + 8} y={y + 3} fontSize={10} fill={INK}>{k.slice(0, 16)} {fmtSpeedup(value)}</text>;
                  }} />
                </Line>
              );
            })}
          </LineChart>
        </ResponsiveContainer>
        {names.length > 3 && <div className="text-[11px] text-zinc-500">The first three kernels are colored; the others are gray.</div>}
      </div>
    </Card>
  );
}

const STALL_LABEL: Record<string, string> = {
  SendStall: "send (memory)", SbidStall: "scoreboard (waiting on data)", SyncStall: "barrier / sync",
  DistStall: "distance (register dependency)", PipeStall: "pipe", ControlStall: "control flow",
  InstrFetchStall: "instruction fetch", PSDepStall: "PS dependency", OtherStall: "other",
};

/** A kernel's unitrace counters, per trial, against the card's measured DRAM bandwidth. */
export function UnitraceTrials({ trials, card }: { trials: TrialProfile[]; card: CardInfo | null }) {
  if (!trials.length) return <Empty>No unitrace profile yet. X-Forge profiles a trial (ComputeBasic counters and EU stall sampling) once it is correct.</Empty>;
  const bw = card?.bandwidth_gbs ?? null;
  // the stall reasons that matter across these trials: the top four, the rest as "other"
  const totals: Record<string, number> = {};
  for (const t of trials) for (const [k, v] of Object.entries(t.stalls)) totals[k] = (totals[k] ?? 0) + v;
  const top = Object.entries(totals).sort((a, b) => b[1] - a[1]).filter(([, v]) => v > 0).slice(0, 4).map(([k]) => k);
  return (
    <div className="space-y-4">
      <div className="overflow-auto">
        <table className="data w-full text-xs">
          <thead>
            <tr>
              <th>Trial</th><th className="text-right">Speedup</th><th className="text-right">µs / launch</th>
              <th className="text-right">DRAM read GB/s</th><th style={{ minWidth: 140 }}>of card's {bw ?? "?"} GB/s</th>
              <th className="text-right">XVE active</th><th className="text-right">XVE stall</th><th className="text-right">Occupancy</th>
              <th className="text-right">ALU0 / ALU1</th><th className="text-right">GRF · spill</th>
            </tr>
          </thead>
          <tbody>
            {trials.map((t) => {
              const c = t.counters;
              const frac = bw && t.dram_read_gbs != null ? (t.dram_read_gbs + (t.dram_write_gbs ?? 0)) / bw : null;
              return (
                <tr key={t.trial}>
                  <td className="font-mono">{t.trial}</td>
                  <td className="text-right">{t.speedup != null ? fmtSpeedup(t.speedup) : t.correctness ?? "—"}</td>
                  <td className="text-right tabular-nums">{num(t.us_per_launch, 1)}</td>
                  <td className="text-right tabular-nums">{num(t.dram_read_gbs, 0)}{t.dram_write_gbs ? <span className="text-zinc-400"> +{num(t.dram_write_gbs, 0)} w</span> : null}</td>
                  <td>
                    {frac != null ? (
                      <div className="flex items-center gap-2">
                        <div className="h-2 w-24 rounded-full bg-zinc-100"><div className="h-2 rounded-full" style={{ width: `${Math.min(100, frac * 100)}%`, background: SERIES[0] }} /></div>
                        <span className="tabular-nums text-zinc-700">{pct(frac, 0)}</span>
                      </div>
                    ) : "—"}
                  </td>
                  <td className="text-right tabular-nums">{num(c.XVE_ACTIVE, 1)}%</td>
                  <td className="text-right tabular-nums">{num(c.XVE_STALL, 1)}%</td>
                  <td className="text-right tabular-nums">{num(c.XVE_THREADS_OCCUPANCY_ALL, 0)}%</td>
                  <td className="text-right tabular-nums">{num(c.XVE_INST_EXECUTED_ALU0_ALL_UTILIZATION, 1)} / {num(c.XVE_INST_EXECUTED_ALU1_ALL_UTILIZATION, 1)}%</td>
                  <td className="text-right tabular-nums">{t.grf ?? "—"} · {t.spill_bytes ?? "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <div className="mt-1 text-[11px] text-zinc-500">
          From unitrace's ComputeBasic counters, sampled over the benchmark's launches (not its timing). DRAM traffic near 100% of the card's measured bandwidth means the kernel is at its memory roof; low XVE active with high stall means it is waiting, and the stall reasons below say on what.
        </div>
      </div>
      {top.length > 0 && (
        <div>
          <div className="mb-1 text-xs font-medium text-zinc-500">Where stalled samples went (EU stall sampling)</div>
          <div className="space-y-1.5">
            {trials.filter((t) => Object.keys(t.stalls).length).map((t) => {
              const total = Object.values(t.stalls).reduce((a, b) => a + b, 0) || 1;
              const parts = [...top.map((k, i) => ({ k, v: t.stalls[k] ?? 0, color: SERIES[i] })),
                { k: "other", v: Object.entries(t.stalls).filter(([k]) => !top.includes(k)).reduce((a, [, v]) => a + v, 0), color: "#c4c4c0" }];
              return (
                <div key={t.trial} className="flex items-center gap-2">
                  <span className="w-8 font-mono text-[11px] text-zinc-600">{t.trial}</span>
                  <div className="flex h-3.5 flex-1 gap-[2px] overflow-hidden rounded">
                    {parts.filter((p) => p.v > 0).map((p) => (
                      <div key={p.k} style={{ width: `${(p.v / total) * 100}%`, background: p.color }} title={`${STALL_LABEL[p.k] ?? p.k}: ${pct(p.v / total, 0)} (${p.v} samples)`} />
                    ))}
                  </div>
                  <span className="w-28 text-right text-[11px] tabular-nums text-zinc-500">{t.active_events != null ? `${pct(t.active_events / (t.active_events + total), 0)} active` : ""}</span>
                </div>
              );
            })}
          </div>
          <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-zinc-600">
            {top.map((k, i) => <span key={k}><span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: SERIES[i] }} />{STALL_LABEL[k] ?? k}</span>)}
            <span><span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: "#c4c4c0" }} />other</span>
          </div>
        </div>
      )}
    </div>
  );
}

// --- On a CPU -------------------------------------------------------------------------------

const rate = (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(v < 0.01 ? 2 : 1)}%`);

/** A kernel's perf profiles per trial (a run on the CPU): how much work the cores did per
 *  cycle, how often they missed the caches and mispredicted branches, and where time went. */
export function PerfTrials({ trials }: { trials: TrialProfile[] }) {
  const rows = trials.filter((t) => t.perf || t.hot?.length);
  if (!rows.length) return <Empty>No perf profile yet. On a CPU, X-Forge profiles each correct trial with perf stat.</Empty>;
  // perf's derived metrics (e.g. top-down tma_*), as perf named them: the ones these trials share
  const metricNames = [...new Set(rows.flatMap((t) => Object.keys(t.perf?.metrics ?? {})))]
    .filter((m) => m !== "insn per cycle").slice(0, 3);
  const unmeasured = [...new Set(rows.flatMap((t) => Object.keys(t.perf?.unmeasured ?? {})))];
  return (
    <div className="space-y-2">
      <div className="overflow-auto">
        <table className="data w-full text-xs">
          <thead>
            <tr>
              <th>Trial</th><th className="text-right">Speedup</th>
              <th className="text-right" title="instructions / cycles">Instructions per cycle</th>
              <th className="text-right" title="cache-misses / cache-references">Cache misses</th>
              <th className="text-right" title="branch-misses / branches">Branch mispredictions</th>
              {metricNames.map((m) => <th key={m} className="text-right" title="a metric perf derives, as perf names it">{m.replace(/^tma_/, "").replace(/_/g, " ")}</th>)}
              <th>Hottest code</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((t) => (
              <tr key={t.trial}>
                <td className="font-mono">{t.trial}</td>
                <td className="text-right">{t.speedup != null ? fmtSpeedup(t.speedup) : t.verdict === "INDISTINGUISHABLE" ? "within noise" : t.correctness ?? "—"}</td>
                <td className="text-right tabular-nums">{t.perf?.ipc != null ? t.perf.ipc.toFixed(2) : "—"}</td>
                <td className="text-right tabular-nums">{rate(t.perf?.cache_miss_rate)}</td>
                <td className="text-right tabular-nums">{rate(t.perf?.branch_miss_rate)}</td>
                {metricNames.map((m) => <td key={m} className="text-right tabular-nums">{t.perf?.metrics[m] ? `${num(t.perf.metrics[m].value, 1)}${t.perf.metrics[m].unit === "%" ? "%" : ""}` : "—"}</td>)}
                <td className="max-w-xs truncate font-mono text-[11px]" title={t.hot?.map((h) => `${h.overhead}% ${h.symbol} (${h.dso})`).join("\n")}>
                  {t.hot?.[0] ? `${t.hot[0].overhead}% ${t.hot[0].symbol}` : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="text-[11px] text-zinc-500">
        From perf, over the kernel's own calls. More instructions per cycle means the cores get more done each cycle; a lower cache-miss share usually means the data layout fits the caches better.
        {unmeasured.length > 0 && <> perf could not count {unmeasured.join(", ")} on this machine.</>}
      </div>
    </div>
  );
}

const VERDICT_TONE: Record<string, string> = {
  MEASURED: "text-emerald-700", INDISTINGUISHABLE: "text-zinc-600", SAME_SOURCE: "text-zinc-500",
};

/** Each trial built into the run's own engine, checked against the model and timed there. */
export function InModelTrials({ results }: { results: Record<string, InModelResult> }) {
  const ids = Object.keys(results).sort((a, b) => Number(a.replace(/\D/g, "")) - Number(b.replace(/\D/g, "")));
  if (!ids.length) return <Empty>No trial has been built into the engine yet.</Empty>;
  return (
    <div className="space-y-2">
      <table className="data w-full text-xs">
        <thead><tr><th>Trial</th><th>Result</th><th>Baseline → trial (per call)</th><th className="text-right">Speedup</th><th>Rounds agree</th></tr></thead>
        <tbody>
          {ids.flatMap((id) => {
            const r = results[id];
            if (!r.ok) {
              return [
                <tr key={id}>
                  <td className="font-mono">{id}</td>
                  <td className="text-rose-700">{r.label}</td>
                  <td colSpan={3} className="text-zinc-600">
                    {r.why}
                    {r.log && <details className="mt-1"><summary className="cursor-pointer text-zinc-500">build log</summary><pre className="mt-1 max-h-48 overflow-auto rounded bg-zinc-950 p-2 text-[11px] text-zinc-200">{r.log}</pre></details>}
                  </td>
                </tr>,
              ];
            }
            return Object.entries(r.variants).map(([variant, v], i) => (
              <tr key={`${id}:${variant}`}>
                <td className="font-mono">{i === 0 ? id : ""}</td>
                <td className={VERDICT_TONE[v.verdict] ?? "text-zinc-700"}>{i === 0 ? r.label : ""}<span className="ml-1 text-[11px] text-zinc-400">{variant}</span></td>
                <td className="tabular-nums">{num(v.baseline_us, 2)} → {num(v.trial_us, 2)} µs</td>
                <td className="text-right tabular-nums">{v.speedup != null ? fmtSpeedup(v.speedup) : "—"}</td>
                <td className="tabular-nums text-zinc-500">{v.low != null && v.high != null ? `${v.low.toFixed(2)}–${v.high.toFixed(2)}×` : "—"}</td>
              </tr>
            ));
          })}
        </tbody>
      </table>
      <div className="text-[11px] text-zinc-500">
        Each trial is built into the model's engine, checked against its reference and the model's output, then timed against the baseline in alternating rounds. "Within noise" means the rounds do not agree on a direction.
      </div>
    </div>
  );
}

/** What proving the winning patches in the model found, in one line a person can act on. */
export function InModelBanner({ im }: { im: InModel }) {
  const tb = im.tokens_b;
  const tone = im.state === "fail" ? "bg-rose-50 text-rose-800 ring-rose-200"
    : im.state === "not run" ? "bg-amber-50 text-amber-800 ring-amber-200"
    : im.speedup && im.speedup > 1 && !im.no_difference ? "bg-emerald-50 text-emerald-800 ring-emerald-200"
    : "bg-zinc-50 text-zinc-700 ring-zinc-200";
  const ms = (us: number | null) => (us == null ? "?" : `${(us / 1000).toLocaleString(undefined, { maximumFractionDigits: 1 })} ms`);
  const headline = im.state === "fail" ? "Not mergeable: with the patches the model's output fails its check"
    : im.state === "not run" ? "Not proved in the model"
    : im.no_difference ? "In the model: no difference beyond noise"
    : im.speedup ? `In the model: ${im.speedup}× ${im.speedup >= 1 ? "faster" : "slower"} with the patches (${ms(im.us_a)} → ${ms(im.us_b)})`
    : "Proved in the model";
  return (
    <div className={`rounded-md px-3 py-2 text-sm ring-1 ${tone}`}>
      <div className="font-medium">{headline}</div>
      {tb && (
        <div className="mt-0.5 text-xs">
          Output with the patches {tb.pass ? "passes its check again" : "fails its check"}
          {tb.worst != null && <> (worst sequence {tb.worst} nat{tb.reference ? `, against ${tb.reference}` : ""})</>}
          {tb.worst_step && <>; furthest step {tb.worst_step.block}.{tb.worst_step.layer}.{tb.worst_step.step}, relative error {tb.worst_step.rel_err.toPrecision(3)}</>}
          {tb.quantized && <>; {tb.quantized.quantization}: {tb.quantized.error ?? `worst ${tb.quantized.worst} nat`} ({tb.quantized.gated ? "gated" : "reported only"})</>}
          {!tb.pass && im.tokens_a && <> · without the patches it {im.tokens_a.pass ? "passes" : "fails too"}</>}
        </div>
      )}
      <details className="mt-1 text-xs opacity-80"><summary className="cursor-pointer">X-Forge's words</summary><p className="mt-1 whitespace-pre-wrap">{im.text}</p></details>
    </div>
  );
}
