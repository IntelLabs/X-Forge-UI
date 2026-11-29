import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Check, Circle, Loader2, OctagonX, Pause, Play } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type E2EInfo, type E2EKernel, type RunDetail, type StepRow } from "../lib/api";
import { Badge, Button, Card, ErrorBox, Select, Speedup } from "./ui";

const STEP_STYLE: Record<StepRow["status"], string> = {
  pending: "text-zinc-400 ring-zinc-200 bg-white",
  running: "text-sky-800 ring-sky-300 bg-sky-50",
  done: "text-emerald-800 ring-emerald-200 bg-emerald-50",
  failed: "text-rose-800 ring-rose-300 bg-rose-50",
  stopped: "text-orange-800 ring-orange-300 bg-orange-50",
};

function StepIcon({ status }: { status: StepRow["status"] }) {
  if (status === "done") return <Check className="h-3.5 w-3.5" />;
  if (status === "running") return <Loader2 className="h-3.5 w-3.5 animate-spin" />;
  if (status === "failed") return <OctagonX className="h-3.5 w-3.5" />;
  if (status === "stopped") return <Pause className="h-3.5 w-3.5" />;
  return <Circle className="h-3.5 w-3.5" />;
}

export function StepTimeline({ steps, onOpen }: { steps: StepRow[]; onOpen: (log: string) => void }) {
  return (
    <ol className="flex flex-wrap gap-2">
      {steps.map((s) => (
        <li key={s.id}>
          <button
            type="button"
            disabled={!s.log}
            onClick={() => s.log && onOpen(s.log)}
            title={s.log ? "Show this step's session" : undefined}
            className={clsx("flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium ring-1 ring-inset", STEP_STYLE[s.status], s.log && "hover:brightness-95")}
          >
            <StepIcon status={s.status} /> {s.label}
            {s.detail && <span className="font-normal opacity-70">· {s.detail}</span>}
          </button>
        </li>
      ))}
    </ol>
  );
}

const STATE_STYLE: Partial<Record<E2EKernel["state"], string>> = {
  running: "bg-sky-100 text-sky-800 ring-sky-300",
  finished: "bg-emerald-100 text-emerald-800 ring-emerald-300",
  interrupted: "bg-orange-100 text-orange-800 ring-orange-300",
  error: "bg-rose-100 text-rose-800 ring-rose-300",
  "turn limit": "bg-amber-100 text-amber-800 ring-amber-300",
};

export function KernelTable({ rows, selected, onSelect }: { rows: E2EKernel[]; selected?: string; onSelect: (k: E2EKernel) => void }) {
  if (!rows.length) return <div className="p-4 text-sm text-zinc-500">The kernels appear after analysis.</div>;
  return (
    <table className="data w-full">
      <thead>
        <tr>
          <th>Kernel</th>
          <th>State</th>
          <th>Repository</th>
          <th className="text-right">Trials</th>
          <th className="text-right">Best</th>
          <th>Outcome</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((k) => {
          // Openable once it has anything to show: trials, or a session or log that says why not.
          const openable = !!(k.tree_id || k.session_path || k.log_path);
          return (
          <tr key={`${k.phase}:${k.key}`} className={clsx(openable && "cursor-pointer hover:bg-zinc-50", `${k.phase}:${k.key}` === selected && "bg-indigo-50")} onClick={() => openable && onSelect(k)}>
            <td>
              <span className="font-mono text-xs font-medium">{k.name}</span>
              {k.phase === "fusions" && <Badge className="ml-1.5 bg-violet-50 text-violet-700 ring-violet-200">fusion</Badge>}
              {k.state === "skipped" && k.reason && <div className="max-w-xl truncate text-[11px] text-zinc-400" title={k.reason}>{k.reason}</div>}
            </td>
            <td><Badge className={STATE_STYLE[k.state]}>{k.state}</Badge></td>
            <td className="font-mono text-[11px] text-zinc-500">{k.repo ?? "—"}</td>
            <td className="text-right text-xs tabular-nums text-zinc-600">{k.n_trials || "—"}</td>
            <td className="text-right">{k.speedup != null ? <Speedup value={k.speedup} /> : <span className="text-zinc-300">—</span>}</td>
            <td className="max-w-xs truncate text-xs text-zinc-500" title={k.outcome ?? k.message ?? undefined}>
              {k.outcome ?? (k.state === "error" || k.state === "turn limit" ? (k.message?.split("\n")[0] ?? "—") : "—")}
              {k.patches?.length ? ` · ${k.patches.length} patch` : ""}
            </td>
          </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function ReviewPanel({ run, e2e }: { run: RunDetail; e2e: E2EInfo }) {
  const qc = useQueryClient();
  const choosable = e2e.kernels.filter((k) => k.phase === "kernels" && k.enabled && k.variant);
  const [chosen, setChosen] = useState<Set<string>>(() => new Set(choosable.map((k) => k.key)));
  const start = useMutation({
    mutationFn: () => api.resumeRun(run.id, { only: [...chosen] }),
    onSuccess: (d) => qc.setQueryData(["run", run.id], d),
  });
  const toggle = (key: string) =>
    setChosen((prev) => {
      const next = new Set(prev);
      if (!next.delete(key)) next.add(key);
      return next;
    });
  return (
    <Card title="Choose the kernels to optimize">
      <div className="space-y-2 p-4">
        <ErrorBox error={start.error} />
        <ul className="space-y-1">
          {e2e.kernels.filter((k) => k.phase === "kernels").map((k) => (
            <li key={k.key}>
              <label className={clsx("flex items-start gap-2 text-sm", !k.enabled && "text-zinc-400")}>
                <input type="checkbox" className="mt-1" disabled={!k.enabled || !k.variant} checked={chosen.has(k.key)} onChange={() => toggle(k.key)} />
                <span>
                  <span className="font-mono text-xs font-medium">{k.name}</span>
                  <span className="ml-2 text-xs text-zinc-500">{k.reason}</span>
                </span>
              </label>
            </li>
          ))}
        </ul>
        <Button variant="primary" loading={start.isPending} disabled={!chosen.size} onClick={() => start.mutate()}>
          <Play className="h-3.5 w-3.5" /> Optimize {chosen.size} kernel{chosen.size === 1 ? "" : "s"}
        </Button>
      </div>
    </Card>
  );
}

export function ContinuePanel({ run, onClose }: { run: RunDetail; onClose: () => void }) {
  const qc = useQueryClient();
  const [fromStep, setFromStep] = useState("");
  const [again, setAgain] = useState<Set<string>>(new Set());
  // A kernel that ran (any outcome) can be run again; a pending or skipped one runs anyway.
  const rerunnable = (run.e2e?.kernels ?? []).filter((k) => k.workspace && !["pending", "skipped", "not run", "running"].includes(k.state));
  const body = { ...(fromStep ? { from_step: fromStep } : {}), ...(again.size ? { redo_kernels: [...again] } : {}) };
  const plan = useQuery({ queryKey: ["resume-plan", run.id, fromStep, [...again].sort().join(",")], queryFn: () => api.resumePreview(run.id, body) });
  const go = useMutation({
    mutationFn: () => api.resumeRun(run.id, body),
    onSuccess: (d) => {
      qc.setQueryData(["run", run.id], d);
      onClose();
    },
  });
  useEffect(() => { setFromStep(""); setAgain(new Set()); }, [run.id]);
  const toggle = (key: string) => setAgain((prev) => { const next = new Set(prev); if (!next.delete(key)) next.add(key); return next; });
  const steps = run.e2e?.steps.filter((s) => s.id !== "collect" && s.id !== "setup") ?? [];
  return (
    <Card title="Continue this run">
      <div className="space-y-3 p-4">
        <ErrorBox error={plan.error ?? go.error} />
        {run.e2e && (
          <label className="block max-w-sm text-xs font-medium text-zinc-600">
            Where to continue from
            <Select className="mt-1" value={fromStep} onChange={(e) => setFromStep(e.target.value)} options={[{ value: "", label: "Where it stopped" }, ...steps.map((s) => ({ value: s.id, label: `Redo from ${s.label}` }))]} />
          </label>
        )}
        {fromStep && <p className="text-xs text-amber-700">Results from that step on are moved into this attempt's <code>replaced/</code> folder, not deleted.</p>}
        {!fromStep && rerunnable.length > 0 && (
          <div>
            <div className="text-xs font-medium text-zinc-600">Run these kernels again</div>
            <ul className="mt-1 space-y-0.5">
              {rerunnable.map((k) => (
                <li key={`${k.phase}:${k.key}`}>
                  <label className="flex items-center gap-2 text-sm">
                    <input type="checkbox" checked={again.has(k.key)} onChange={() => toggle(k.key)} />
                    <span className="font-mono text-xs">{k.name}</span>
                    <span className="text-xs text-zinc-500">{k.state}{k.n_trials ? ` · ${k.n_trials} trials` : " · no trials"}</span>
                  </label>
                </li>
              ))}
            </ul>
            <p className="mt-1 text-[11px] text-zinc-400">A kernel that stopped before its first trial runs again by itself; tick one to start it over even so. Its earlier work is moved into this attempt's <code>replaced/</code> folder.</p>
          </div>
        )}
        <ul className="list-inside list-disc text-sm text-zinc-600">{plan.data?.notes.map((n) => <li key={n}>{n}</li>)}</ul>
        <div className="flex gap-2">
          <Button variant="primary" loading={go.isPending} disabled={!plan.data} onClick={() => go.mutate()}>
            <Play className="h-3.5 w-3.5" /> Continue
          </Button>
          <Button variant="ghost" onClick={onClose}>Close</Button>
        </div>
      </div>
    </Card>
  );
}
