// One e2e kernel, as its workspace tells it: what is optimized (the scored shapes), what the agent
// found (its profiles), what it measures against (the baseline), and what it is doing now.
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { CheckCircle2, Download, Hammer, MessageSquare, XCircle } from "lucide-react";
import { useState } from "react";
import { api, type E2EKernel, type KernelView } from "../lib/api";
import { fmtBytes, fmtDuration, languageFor } from "../lib/format";
import { CodeEditor } from "./CodeEditor";
import { Markdown } from "./Markdown";
import { InModelTrials, PerfTrials, UnitraceTrials } from "./RunCharts";
import { Badge, Button, Card, Empty, Spinner, Speedup, Tabs } from "./ui";

type Tab = "overview" | "unitrace" | "inmodel" | `profile:${string}` | "baseline";

function Progress({ v }: { v: KernelView }) {
  const items = v.progress.items;
  if (!items.length) return <Empty>The agent has not started yet.</Empty>;
  const icon = (k: string) =>
    k === "done" ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" /> :
    k === "stopped" ? <XCircle className="h-3.5 w-3.5 text-rose-600" /> :
    k === "said" ? <MessageSquare className="h-3.5 w-3.5 text-indigo-500" /> :
    <Hammer className="h-3.5 w-3.5 text-zinc-400" />;
  return (
    <ol className="max-h-96 space-y-1 overflow-auto pr-1">
      {v.progress.total > items.length && <li className="text-[11px] text-zinc-400">… {v.progress.total - items.length} earlier steps</li>}
      {items.map((it, i) => (
        <li key={i} className={clsx("flex items-start gap-2 text-xs", i === items.length - 1 && "font-medium")}>
          <span className="mt-0.5 shrink-0">{icon(it.kind)}</span>
          <span className={clsx("break-words", it.kind === "said" ? "text-zinc-800" : it.kind === "tool" ? "font-mono text-[11px] text-zinc-500" : "text-zinc-700")}>
            {it.kind === "tool" && it.tool && it.tool !== "Bash" ? `${it.tool}: ` : ""}{it.text}
          </span>
        </li>
      ))}
    </ol>
  );
}

function Shapes({ v }: { v: KernelView }) {
  const s = v.shapes.shapes;
  if (!s.length) return <Empty>No spec yet: the inputs step writes the shapes.</Empty>;
  const dimKeys = Object.keys(s[0].dims);
  return (
    <div className="overflow-auto">
      <table className="data w-full text-xs">
        <thead>
          <tr>
            <th>Shape</th><th className="text-right">Weight</th><th>dtype</th><th>rtol / atol</th>
            {dimKeys.map((d) => <th key={d} className="font-mono text-[10px]">{d}</th>)}
          </tr>
        </thead>
        <tbody>
          {s.map((x) => (
            <tr key={x.name} className={clsx(x.name === v.shapes.default && "bg-indigo-50/60")}>
              <td className="font-mono text-[11px]">{x.name}{x.name === v.shapes.default && <span className="ml-1 text-[10px] text-indigo-600">default</span>}</td>
              <td className="text-right tabular-nums">{x.weight != null ? `${(x.weight * 100).toFixed(x.weight < 0.01 ? 2 : 1)}%` : "—"}</td>
              <td className="font-mono text-[11px]">{x.dtype ?? "—"}</td>
              <td className="tabular-nums">{x.rtol ?? "—"} / {x.atol ?? "—"}</td>
              {dimKeys.map((d) => <td key={d} className="text-right tabular-nums">{x.dims[d] ?? ""}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      {s[0].n_dims > dimKeys.length && <div className="mt-1 text-[11px] text-zinc-400">First {dimKeys.length} of {s[0].n_dims} dims; the rest are in the spec under Baseline.</div>}
      <div className="mt-1 text-[11px] text-zinc-400">Weight is the shape's share of the kernel's time in the model run; the speedup is scored over these.</div>
    </div>
  );
}

function Baseline({ runId, v }: { runId: string; v: KernelView }) {
  const [path, setPath] = useState<string | null>(null);
  const chosen = path ?? v.baseline.find((b) => !b.name.endsWith(".yaml"))?.path ?? v.baseline[0]?.path ?? null;
  const file = useQuery({ queryKey: ["run-file", runId, chosen], queryFn: () => api.file(runId, chosen!), enabled: !!chosen });
  if (!v.baseline.length) return <Empty>No baseline yet.</Empty>;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        {v.baseline.map((b) => (
          <Button key={b.path} variant={b.path === chosen ? "primary" : "ghost"} onClick={() => setPath(b.path)}>
            <span className="font-mono text-xs">{b.name}</span> <span className="text-[10px] opacity-70">{fmtBytes(b.bytes)}</span>
          </Button>
        ))}
        {chosen && <a href={api.fileUrl(runId, chosen)} className="ml-auto inline-flex items-center gap-1 text-xs text-zinc-600 hover:text-zinc-900"><Download className="h-3.5 w-3.5" /> download</a>}
      </div>
      {file.isLoading ? <Spinner /> : file.data && <CodeEditor value={file.data.text} language={languageFor(file.data.name)} readOnly height={520} />}
      <div className="text-[11px] text-zinc-400">The kernel as the agent copied it out of the framework: what every trial is measured against.</div>
    </div>
  );
}

export function KernelPanel({ runId, k, live, onSession }: { runId: string; k: E2EKernel; live: boolean; onSession: () => void }) {
  const [tab, setTab] = useState<Tab>("overview");
  const view = useQuery({
    queryKey: ["run-kernel", runId, k.workspace],
    queryFn: () => api.kernel(runId, k.workspace!),
    enabled: !!k.workspace,
    refetchInterval: live && k.state === "running" ? 5000 : false,
    retry: false,
  });
  const v = view.data;
  const title = (
    <span className="flex items-center gap-2">
      <span className="font-mono">{k.name}</span>
      <Badge className="bg-zinc-100 text-zinc-700 ring-zinc-200">{k.state}</Badge>
      {k.repo && <span className="text-xs font-normal text-zinc-500">{k.repo} · {k.dsl}</span>}
    </span>
  );
  if (!k.workspace || view.isError) {
    return <Card title={title}><Empty>{k.state === "skipped" ? (k.reason ?? "Not chosen for optimization.") : "Not started yet: its workspace appears when the agent starts."}</Empty></Card>;
  }
  if (!v) return <Card title={title}><Spinner /></Card>;
  // a CPU run: its profiles are perf's, or its card is the host's
  const onCpu = v.unitrace.some((t) => t.perf || t.hot) || !!v.card?.host;
  const tabs: { value: Tab; label: string }[] = [
    { value: "overview", label: "Overview" },
    { value: "unitrace", label: `${onCpu ? "perf" : "Unitrace"} (${v.unitrace.length})` },
    ...(Object.keys(v.inmodel ?? {}).length ? [{ value: "inmodel" as Tab, label: `Timed in the model (${Object.keys(v.inmodel).length})` }] : []),
    ...v.profiles.map((p) => ({ value: `profile:${p.name}` as Tab, label: p.name.replace(/^./, (c) => c.toUpperCase()) })),
    { value: "baseline", label: `Baseline (${v.baseline.length})` },
  ];
  const profile = tab.startsWith("profile:") ? v.profiles.find((p) => `profile:${p.name}` === tab) : undefined;
  return (
    <Card title={title} actions={v.session_path ? <Button variant="ghost" onClick={onSession}>Full session</Button> : undefined}>
      <div className="px-3"><Tabs value={tab} onChange={setTab} tabs={tabs} /></div>
      <div className="p-4">
        {tab === "overview" && (
          <div className="space-y-4">
            <div className="flex flex-wrap gap-x-6 gap-y-1 text-sm text-zinc-600">
              <span>Trials <span className="font-mono text-zinc-900">{k.n_trials}</span></span>
              <span>Best {k.speedup != null ? <Speedup value={k.speedup} /> : <span className="text-zinc-400">—</span>}</span>
              {v.elapsed_s != null && <span>{k.state === "running" ? "Running" : "Took"} <span className="font-mono text-zinc-900">{fmtDuration(v.elapsed_s * 1000)}</span></span>}
              <span>Agent turns <span className="font-mono text-zinc-900">{v.result?.turns ?? v.progress.turns}</span></span>
              {v.result?.cost_usd != null && <span>Cost <span className="font-mono text-zinc-900">${v.result.cost_usd.toFixed(2)}</span></span>}
              {v.exit_code != null && <span>Exit <span className="font-mono text-zinc-900">{v.exit_code}</span></span>}
              {k.outcome && <span>Outcome <span className="text-zinc-900">{k.outcome}</span></span>}
            </div>
            {v.result?.text && (
              <div>
                <div className="mb-1 text-xs font-medium text-zinc-500">The agent's report</div>
                <div className="max-h-96 overflow-auto rounded-md bg-zinc-50 p-3 ring-1 ring-zinc-200"><Markdown text={v.result.text} /></div>
              </div>
            )}
            <div className="grid gap-4 xl:grid-cols-2">
              <div>
                <div className="mb-1 text-xs font-medium text-zinc-500">Shapes scored</div>
                <Shapes v={v} />
              </div>
              <div>
                <div className="mb-1 text-xs font-medium text-zinc-500">What the agent did{k.state === "running" ? " (live)" : ""}</div>
                <Progress v={v} />
              </div>
            </div>
            {!v.profiles.length && <div className="text-xs text-zinc-400">No profiles yet: the agent writes a workload and a kernel profile before its first trial.</div>}
          </div>
        )}
        {profile && (
          <div>
            <div className="mb-2 text-[11px] text-zinc-400">Written by the agent from the capture and the kernel's source{profile.truncated ? "; cut at 400 KB" : ""}. <a className="underline" href={api.fileUrl(runId, profile.path)}>download</a></div>
            <Markdown text={profile.text} />
          </div>
        )}
        {tab === "baseline" && <Baseline runId={runId} v={v} />}
        {tab === "unitrace" && (onCpu ? <PerfTrials trials={v.unitrace} /> : <UnitraceTrials trials={v.unitrace} card={v.card} />)}
        {tab === "inmodel" && <InModelTrials results={v.inmodel ?? {}} />}
      </div>
    </Card>
  );
}
