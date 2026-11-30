import { CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import type { KernelTree, Trial } from "../lib/api";
import { OUTCOME_COLOR, fmtSpeedup, fmtUs } from "../lib/format";

interface Point {
  x: number;
  id: string;
  speedup: number | null;
  plotted: number;
  best: number | null;
  trial: Trial;
}

/** Each trial's speedup in the order it ran, the best-so-far as a step line, parity at 1.0. */
export function SpeedupChart({ tree, onSelect }: { tree: KernelTree; onSelect?: (id: string) => void }) {
  let bestSoFar: number | null = null;
  const points: Point[] = tree.trials.map((t, i) => {
    const s = t.outcome === "parity" && t.speedup == null ? 1 : t.speedup;
    const counts = t.outcome === "win" || t.outcome === "parity" || t.outcome === "regression";
    if (counts && s != null) bestSoFar = bestSoFar == null ? s : Math.max(bestSoFar, s);
    return { x: i, id: t.id, speedup: t.speedup, plotted: counts && s != null ? s : 0, best: bestSoFar, trial: t };
  });
  if (!points.length) return <div className="p-6 text-sm text-zinc-500">No trials yet.</div>;
  const ys = points.filter((p) => p.plotted > 0).map((p) => p.plotted);
  const top = Math.max(1.2, ...ys) * 1.08;
  const bottom = Math.min(0.8, ...ys.filter((y) => y > 0)) * 0.92;
  return (
    <ResponsiveContainer width="100%" height={260}>
      <ComposedChart data={points} margin={{ top: 10, right: 20, bottom: 0, left: 0 }}>
        <CartesianGrid stroke="#f4f4f5" />
        <XAxis dataKey="x" type="number" domain={[-0.5, points.length - 0.5]} ticks={points.map((p) => p.x)} tickFormatter={(x) => points[x]?.id ?? ""} fontSize={11} />
        <YAxis domain={[bottom, top]} tickFormatter={(v: number) => `${v.toFixed(2)}×`} fontSize={11} width={52} />
        <ReferenceLine y={1} stroke="#a1a1aa" strokeDasharray="4 4" label={{ value: "baseline", position: "insideTopRight", fontSize: 10, fill: "#a1a1aa" }} />
        <Line dataKey="best" type="stepAfter" stroke="#4f46e5" strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
        <Scatter
          dataKey="plotted"
          isAnimationActive={false}
          onClick={(d: unknown) => onSelect?.((d as { payload: Point }).payload.id)}
          shape={(props: unknown) => {
            const { cx, cy, payload } = props as { cx: number; cy: number; payload: Point };
            const color = OUTCOME_COLOR[payload.trial.outcome];
            if (payload.plotted === 0) {
              // failed / incorrect: an × on the axis floor
              const y = cy;
              return (
                <g style={{ cursor: "pointer" }}>
                  <path d={`M${cx - 4},${y - 4}L${cx + 4},${y + 4}M${cx - 4},${y + 4}L${cx + 4},${y - 4}`} stroke={color} strokeWidth={2} />
                </g>
              );
            }
            const isBest = payload.id === tree.best_trial;
            return <circle cx={cx} cy={cy} r={isBest ? 6 : 4.5} fill={color} stroke={isBest ? "#312e81" : "white"} strokeWidth={isBest ? 2 : 1} style={{ cursor: "pointer" }} />;
          }}
        />
        <Tooltip
          cursor={false}
          content={({ payload }) => {
            const p = payload?.[0]?.payload as Point | undefined;
            if (!p) return null;
            const t = p.trial;
            return (
              <div className="max-w-xs rounded-md bg-white px-3 py-2 text-xs shadow-lg ring-1 ring-zinc-200">
                <div className="font-semibold">
                  {t.id} {t.parent && <span className="font-normal text-zinc-400">← {t.parent}</span>}
                </div>
                <div>
                  speedup <b>{fmtSpeedup(t.speedup)}</b> · {fmtUs(t.time_us)} vs {fmtUs(t.baseline_us)}
                </div>
                <div className="text-zinc-500">{t.outcome}{t.verdict ? ` · ${t.verdict}` : ""}</div>
                {t.strategy && <div className="mt-1 line-clamp-4 text-zinc-600">{t.strategy}</div>}
              </div>
            );
          }}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
