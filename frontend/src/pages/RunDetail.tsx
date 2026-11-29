import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, GitCompare, Play, RotateCcw, Save, Square } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { CodeDiff, CodeEditor } from "../components/CodeEditor";
import { ContinuePanel, KernelTable, ReviewPanel, StepTimeline } from "../components/E2EPanels";
import { KernelPanel } from "../components/KernelPanel";
import { InModelBanner, RooflineCard, RunProgressCard } from "../components/RunCharts";
import { OutputsPointer, OutputsTab } from "../components/Outputs";
import { SessionTimeline } from "../components/SessionTimeline";
import { SpeedupChart } from "../components/SpeedupChart";
import { TrialTree } from "../components/TrialTree";
import { Badge, Button, Card, DslBadge, Empty, ErrorBox, Segmented, Select, Speedup, Spinner, Stat, StatusBadge, Tabs } from "../components/ui";
import { api, type E2EKernel, type KernelTree, type RunDetail, type SessionEvent } from "../lib/api";
import { fmtBytes, fmtDate, fmtDuration, fmtUs, languageFor } from "../lib/format";

const LIVE = new Set(["running", "queued"]);

/** Live session / stdout / state for one run over SSE, resuming from the last offsets. */
function useRunStream(id: string, attempt: number | null | undefined, log: string | undefined, onState: (d: RunDetail) => void) {
  const [events, setEvents] = useState<SessionEvent[]>([]);
  const [stdout, setStdout] = useState("");
  const [connected, setConnected] = useState(false);
  const offsets = useRef({ session: 0, stdout: 0 });
  const onStateRef = useRef(onState);
  onStateRef.current = onState;

  useEffect(() => {
    setEvents([]);
    setStdout("");
    offsets.current = { session: 0, stdout: 0 };
    let es: EventSource | null = null;
    let timer: number | undefined;
    let done = false;
    const open = () => {
      const { session, stdout } = offsets.current;
      const logParam = log ? `&log=${encodeURIComponent(log)}` : "";
      es = new EventSource(`/api/runs/${id}/events?session_offset=${session}&stdout_offset=${stdout}${logParam}`);
      es.onopen = () => setConnected(true);
      es.addEventListener("session", (m) => {
        const d = JSON.parse((m as MessageEvent).data);
        offsets.current.session = d.offset;
        setEvents((prev) => prev.concat(d.events));
      });
      es.addEventListener("stdout", (m) => {
        const d = JSON.parse((m as MessageEvent).data);
        offsets.current.stdout = d.offset;
        setStdout((prev) => (prev + d.text).slice(-2_000_000));
      });
      es.addEventListener("state", (m) => onStateRef.current(JSON.parse((m as MessageEvent).data)));
      es.addEventListener("end", () => {
        done = true;
        es?.close();
        setConnected(false);
      });
      es.onerror = () => {
        es?.close();
        setConnected(false);
        if (!done) timer = window.setTimeout(open, 3000); // resume from the offsets we have
      };
    };
    open();
    return () => {
      done = true;
      es?.close();
      window.clearTimeout(timer);
    };
  }, [id, attempt, log]);

  return { events, stdout, connected };
}

type SourceMode = "source" | "parent" | "baseline";
type Tab = "session" | "summary" | "outputs" | "stdout" | "artifacts" | "inputs" | "job" | "compare";

export function RunDetailPage() {
  const { id = "" } = useParams();
  const qc = useQueryClient();
  const nav = useNavigate();
  const run = useQuery({ queryKey: ["run", id], queryFn: () => api.run(id) });
  const r = run.data;
  const vision = r?.job?.spec.workload === "vision"; // an image or video model: its outputs are to be looked at
  const [logChoice, setLogChoice] = useState<string | null>(null); // null follows the active session
  const log = logChoice ?? r?.e2e?.active_log ?? undefined;
  const stream = useRunStream(id, r?.attempt, log, (d) => qc.setQueryData(["run", id], d));
  const [continuing, setContinuing] = useState(false);

  const [kernel, setKernel] = useState<string | null>(null);
  const [kernelRow, setKernelRow] = useState<string | null>(null); // e2e: `${phase}:${key}` of the row picked
  const [trial, setTrial] = useState<string | null | undefined>(undefined);
  const [mode, setMode] = useState<SourceMode>("parent");
  const [tab, setTab] = useState<Tab>("session");

  // e2e: the kernel shown -- the one picked, else the one running, else the first that ran.
  const picked: E2EKernel | undefined = useMemo(() => {
    const ks = r?.e2e?.kernels ?? [];
    return ks.find((k) => `${k.phase}:${k.key}` === kernelRow)
      ?? ks.find((k) => k.state === "running")
      ?? ks.find((k) => k.enabled && k.workspace && k.state !== "pending")
      ?? ks.find((k) => k.enabled);
  }, [r, kernelRow]);
  // An e2e kernel shows its own trials or none, never another kernel's tree.
  const tree: KernelTree | undefined = useMemo(
    () => (r?.e2e ? (picked?.tree_id ? r.trees.find((t) => t.id === picked.tree_id) : undefined)
      : r?.trees.find((t) => t.id === kernel) ?? r?.trees[0]),
    [r, kernel, picked],
  );
  const selected = trial === undefined ? (tree?.best_trial ?? tree?.trials.at(-1)?.id ?? null) : trial;
  const sel = tree?.trials.find((t) => t.id === selected);

  const cancel = useMutation({ mutationFn: () => api.cancelRun(id), onSuccess: (d) => qc.setQueryData(["run", id], d) });
  const saveTpl = useMutation({
    mutationFn: (name: string) => api.saveRunAsTemplate(id, name),
    onSuccess: (t) => nav(`/templates/${t.name}`),
  });

  useEffect(() => {
    if (r && !r.has_session && r.has_stdout) setTab("stdout");
  }, [r?.has_session, r?.has_stdout]); // eslint-disable-line react-hooks/exhaustive-deps

  if (run.isLoading) return <Spinner />;
  if (run.error || !r) return <ErrorBox error={run.error ?? "run not found"} />;

  const live = LIVE.has(r.status);
  const elapsed = r.duration_ms ?? (r.updated - r.created) * 1000;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-lg font-semibold">{r.name}</h1>
            <StatusBadge status={r.status} />
            <DslBadge dsl={r.dsl} />
            {r.variant && <Badge>{r.variant}</Badge>}
            {r.engine && <Badge className="bg-zinc-50 text-zinc-500 ring-zinc-200">{r.engine}</Badge>}
          </div>
          {r.problem && <div className="mt-1 max-w-3xl rounded bg-rose-50 px-2 py-1 font-mono text-[11px] text-rose-800 ring-1 ring-rose-200">{r.problem}</div>}
          <div className="mt-1 text-xs text-zinc-500">
            {r.target ?? r.launcher ?? "unknown launcher"}
            {r.framework && <> · {r.framework}</>}
            {r.n_attempts > 1 && <> · attempt {r.attempt}</>}
            {r.handle.job_id && <> · Slurm job <span className="font-mono">{r.handle.job_id}</span></>}
            {r.handle.pid && <> · pid <span className="font-mono">{r.handle.pid}</span></>}
            {" · "}started {fmtDate(r.created)} · <span className="font-mono">{r.rel}</span>
          </div>
          {r.job?.error && <div className="mt-2"><ErrorBox error={`Submit failed: ${r.job.error}`} /></div>}
        </div>
        <div className="flex items-center gap-2">
          {r.ui_launched && live && (
            <Button variant="danger" loading={cancel.isPending} onClick={() => confirm(`Cancel ${r.name}?`) && cancel.mutate()}>
              <Square className="h-3.5 w-3.5" /> Cancel
            </Button>
          )}
          {r.can_continue && !r.e2e?.awaiting_review && (
            <Button variant="primary" onClick={() => setContinuing(true)} title="Start a new attempt on the work this one left">
              <Play className="h-3.5 w-3.5" /> Continue
            </Button>
          )}
          {r.kind === "kernel" && (
            <Button onClick={() => nav(`/new?from=${id}`)} title="Open the wizard with this run's settings">
              <RotateCcw className="h-3.5 w-3.5" /> Re-run with tweaks
            </Button>
          )}
          <Button
            loading={saveTpl.isPending}
            onClick={() => {
              const name = prompt("Template name (lowercase, digits, - _ .)", r.name.toLowerCase().replace(/[^a-z0-9_.-]/g, "-"));
              if (name) saveTpl.mutate(name);
            }}
            title="Store the best kernel and its spec as a template"
          >
            <Save className="h-3.5 w-3.5" /> Save as template
          </Button>
        </div>
      </div>
      <ErrorBox error={cancel.error ?? saveTpl.error} />

      {continuing && r.can_continue && <ContinuePanel run={r} onClose={() => setContinuing(false)} />}
      {r.e2e && (
        <Card title="Progress">
          <div className="space-y-3 p-3">
            <StepTimeline steps={r.e2e.steps} onOpen={(l) => { setLogChoice(l); setTab("session"); }} />
            {r.attempts.at(-1)?.notes?.map((n) => <p key={n} className="text-xs text-zinc-500">{n}</p>)}
            {r.metrics_library && (
              <p className={r.metrics_library === "missing" ? "text-xs text-amber-700" : "text-xs text-zinc-500"}>
                {r.metrics_library === "missing" ? "Metrics Library not found on the machine running this job: unitrace hardware counters may be unavailable." : <>Metrics Library: <span className="font-mono">{r.metrics_library}</span></>}
              </p>
            )}
          </div>
        </Card>
      )}
      {r.e2e?.in_model && <InModelBanner im={r.e2e.in_model} />}
      {vision && <OutputsPointer runId={id} review={r.e2e?.review ?? null} finished={r.status === "finished"} onOpen={() => { setTab("outputs"); setTimeout(() => document.getElementById("run-tabs")?.scrollIntoView({ behavior: "smooth" }), 50); }} />}
      {r.e2e?.awaiting_review && <ReviewPanel run={r} e2e={r.e2e} />}
      {r.e2e && (
        <Card title="Kernels">
          <KernelTable
            rows={r.e2e.kernels}
            selected={picked ? `${picked.phase}:${picked.key}` : undefined}
            onSelect={(k) => {
              setKernelRow(`${k.phase}:${k.key}`);
              setKernel(k.tree_id);
              setTrial(undefined);
              if (k.session_path) setLogChoice(k.session_path);
            }}
          />
        </Card>
      )}
      {r.e2e && (
        <div className="grid gap-4 xl:grid-cols-2">
          <RunProgressCard trees={r.trees} />
          <RooflineCard runId={id} />
        </div>
      )}
      {r.e2e && picked && (
        <KernelPanel key={`${picked.phase}:${picked.key}`} runId={id} k={picked} live={live}
          onSession={() => { if (picked.session_path) setLogChoice(picked.session_path); setTab("session"); }} />
      )}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Best speedup" sub={r.best ? `trial ${r.best.trial}${r.kernels.length > 1 ? ` · ${r.best.kernel}` : ""}` : "no correct trial yet"}>
          {r.best ? <Speedup value={r.best.speedup} outcome={r.best.outcome} className="text-2xl" /> : <span className="text-zinc-300">—</span>}
        </Stat>
        <Stat label="Best vs baseline" sub={tree?.baseline_type ? `baseline: ${tree.baseline_type}` : undefined}>
          <span className="font-mono text-lg">
            {fmtUs(r.best?.best_us)} <span className="text-zinc-300">/</span> {fmtUs(r.best?.baseline_us ?? tree?.baseline_us)}
          </span>
        </Stat>
        <Stat label="Trials" sub="correct / total">
          <span className="font-mono">
            {r.n_pass} / {r.n_trials}
          </span>
        </Stat>
        <Stat label={live ? "Elapsed" : "Duration"} sub={r.num_turns ? `${r.num_turns} turns` : undefined}>
          <span className="font-mono">{fmtDuration(elapsed)}</span>
        </Stat>
      </div>

      {r.trees.length > 1 && !r.e2e && (
        <Segmented value={tree?.id ?? ""} onChange={(k) => { setKernel(k); setTrial(undefined); }} options={r.trees.map((t) => ({ value: t.id, label: t.kernel }))} />
      )}

      {tree ? (
        <>
          <div className="grid gap-4 lg:grid-cols-5">
            <Card title="Speedup by trial" className="lg:col-span-3">
              <div className="p-2">
                <SpeedupChart tree={tree} onSelect={setTrial} />
              </div>
            </Card>
            <Card title="Trial tree" className="lg:col-span-2">
              <div className="p-2">
                <TrialTree tree={tree} selected={selected} onSelect={setTrial} />
              </div>
            </Card>
          </div>
          <SourcePanel runId={id} tree={tree} trialId={selected} mode={mode} setMode={setMode} />
          {sel?.strategy && (
            <div className="rounded-md bg-white px-4 py-2 text-xs text-zinc-600 ring-1 ring-zinc-200">
              <span className="font-semibold text-zinc-800">{sel.id} strategy:</span> {sel.strategy}
            </div>
          )}
        </>
      ) : r.e2e && picked ? (
        <Card>
          <Empty>No trials yet for <span className="font-mono">{picked.name}</span>{picked.state === "running" ? ": they appear here as the agent records them." : "."}</Empty>
        </Card>
      ) : (
        <Card>
          <Empty>{live ? "Waiting for the first trial…" : "This run recorded no trials."}</Empty>
        </Card>
      )}

      <Card>
        <div className="px-3" id="run-tabs">
          <Tabs
            value={tab}
            onChange={setTab}
            tabs={[
              { value: "session", label: `Session${stream.events.length ? ` (${stream.events.length})` : ""}` },
              ...(r.e2e?.summary_md || r.e2e?.prove_md ? [{ value: "summary" as Tab, label: "Results" }] : []),
              ...(vision ? [{ value: "outputs" as Tab, label: "Outputs" }] : []),
              { value: "stdout", label: "Output" },
              { value: "artifacts", label: `Artifacts (${r.artifacts.length})` },
              { value: "inputs", label: `Inputs (${r.inputs.length})` },
              ...(r.job ? [{ value: "job" as Tab, label: "Launch" }] : []),
              { value: "compare", label: "Compare" },
            ]}
          />
        </div>
        {tab === "session" && r.sessions.length > 0 && (
          <div className="flex items-center gap-2 border-b border-zinc-100 px-3 py-2">
            <span className="text-xs text-zinc-500">Showing</span>
            <Select
              className="max-w-xl"
              value={logChoice ?? ""}
              onChange={(e) => setLogChoice(e.target.value || null)}
              options={[{ value: "", label: r.e2e ? "Follow what is running" : "Latest session" }, ...r.sessions.map((x) => ({ value: x.path, label: x.label }))]}
            />
          </div>
        )}
        {tab === "outputs" && <OutputsTab runId={id} patches={r.e2e?.patches ?? []} review={r.e2e?.review ?? null} onReviewed={() => qc.invalidateQueries({ queryKey: ["run", id] })} />}
        {tab === "summary" && r.e2e && (
          <div className="space-y-3 p-3">
            {[r.e2e.summary_md, r.e2e.fuse_summary_md, r.e2e.prove_md].filter(Boolean).map((t, i) => (
              <pre key={i} className="overflow-auto rounded-md bg-zinc-950 p-3 font-mono text-[11px] whitespace-pre text-zinc-200">{t}</pre>
            ))}
          </div>
        )}
        {tab === "session" &&
          (r.has_session || stream.events.length ? <SessionTimeline events={stream.events} live={live} /> : <Empty>No claude-session.log{r.engine === "dspy" ? " (dspy engine — see Output)" : ""}.</Empty>)}
        {tab === "stdout" && (
          <pre className="max-h-[70vh] overflow-auto bg-zinc-950 p-3 font-mono text-[11px] whitespace-pre-wrap text-zinc-200">
            {stream.stdout || (r.has_stdout ? "" : "No stdout.log for this run (not launched from the UI).")}
          </pre>
        )}
        {tab === "artifacts" && <FileList runId={id} files={r.artifacts} />}
        {tab === "inputs" && <FileList runId={id} files={r.inputs} preview />}
        {tab === "job" && r.job && <LaunchTab runId={id} run={r} />}
        {tab === "compare" && <Compare run={r} />}
      </Card>
    </div>
  );
}

function SourcePanel({ runId, tree, trialId, mode, setMode }: { runId: string; tree: KernelTree; trialId: string | null; mode: SourceMode; setMode: (m: SourceMode) => void }) {
  const t = tree.trials.find((x) => x.id === trialId);
  const other = mode === "parent" ? (t?.parent ?? null) : null; // null = baseline
  const cur = useQuery({ queryKey: ["src", runId, tree.id, trialId], queryFn: () => api.source(runId, tree.kernel, trialId, tree.workspace) });
  const base = useQuery({
    queryKey: ["src", runId, tree.id, other],
    queryFn: () => api.source(runId, tree.kernel, other, tree.workspace),
    enabled: mode !== "source" && !!trialId,
  });
  const lang = languageFor(cur.data?.name);
  return (
    <Card
      title={
        <span>
          {trialId ? (
            <>
              Source of <span className="font-mono">{trialId}</span>
              {mode !== "source" && (
                <span className="font-normal text-zinc-500">
                  {" "}
                  vs {mode === "parent" && t?.parent ? <span className="font-mono">{t.parent}</span> : "baseline"}
                </span>
              )}
            </>
          ) : (
            "Baseline source"
          )}
          {cur.data && <span className="ml-2 font-mono text-xs font-normal text-zinc-400">{cur.data.name}</span>}
        </span>
      }
      actions={
        trialId && (
          <Segmented
            value={mode}
            onChange={setMode}
            options={[
              { value: "source", label: "Source" },
              { value: "parent", label: "Diff vs parent" },
              { value: "baseline", label: "Diff vs baseline" },
            ]}
          />
        )
      }
    >
      <div className="p-2">
        {cur.isLoading || base.isLoading ? (
          <Spinner />
        ) : cur.error ? (
          <ErrorBox error={cur.error} />
        ) : mode === "source" || !trialId ? (
          <CodeEditor value={cur.data?.text ?? ""} language={lang} height={520} readOnly />
        ) : (
          <CodeDiff original={base.data?.text ?? ""} modified={cur.data?.text ?? ""} language={lang} />
        )}
      </div>
    </Card>
  );
}

function FileList({ runId, files, preview }: { runId: string; files: { path: string; size: number }[]; preview?: boolean }) {
  const [open, setOpen] = useState<string | null>(null);
  const content = useQuery({ queryKey: ["file", runId, open], queryFn: () => api.file(runId, open!), enabled: !!open });
  if (!files.length) return <Empty>Nothing here.</Empty>;
  return (
    <div className="grid gap-3 p-3 lg:grid-cols-3">
      <ul className="space-y-0.5 text-sm lg:col-span-1">
        {files.map((f) => (
          <li key={f.path} className={`flex items-center justify-between rounded px-2 py-1 ${open === f.path ? "bg-indigo-50" : "hover:bg-zinc-50"}`}>
            <button className="truncate text-left font-mono text-xs" title={f.path} onClick={() => setOpen(f.path)}>
              {f.path}
            </button>
            <span className="ml-2 flex shrink-0 items-center gap-2 text-[11px] text-zinc-400">
              {fmtBytes(f.size)}
              <a href={api.fileUrl(runId, f.path)} title="Download">
                <Download className="h-3.5 w-3.5 hover:text-zinc-700" />
              </a>
            </span>
          </li>
        ))}
      </ul>
      <div className="lg:col-span-2">
        {open ? (
          content.isLoading ? <Spinner /> : content.error ? <ErrorBox error={content.error} /> : <CodeEditor value={content.data?.text ?? ""} language={languageFor(open)} height={480} readOnly />
        ) : (
          <Empty>{preview ? "Pick a file to view it." : "Pick a file to view it, or download it."}</Empty>
        )}
      </div>
    </div>
  );
}

function LaunchTab({ runId, run }: { runId: string; run: RunDetail }) {
  const path = run.script_path ?? "launch.sh";
  const script = useQuery({ queryKey: ["file", runId, path], queryFn: () => api.file(runId, path) });
  return (
    <div className="grid gap-3 p-3 lg:grid-cols-2">
      <div>
        <div className="mb-1 text-xs font-medium text-zinc-600">launch.sh — re-run by hand with <code>bash launch.sh</code></div>
        {script.data ? <CodeEditor value={script.data.text} language="shell" height={420} readOnly /> : <Spinner />}
      </div>
      <div>
        <div className="mb-1 text-xs font-medium text-zinc-600">job.json</div>
        <CodeEditor value={JSON.stringify(run.job, null, 2)} language="json" height={420} readOnly />
      </div>
    </div>
  );
}

function Compare({ run }: { run: RunDetail }) {
  const runs = useQuery({ queryKey: ["runs"], queryFn: () => api.runs() });
  const [otherId, setOtherId] = useState("");
  const candidates = (runs.data ?? []).filter((x) => x.id !== run.id && (x.name === run.name || x.kernels.some((k) => run.kernels.includes(k))));
  const other = useQuery({ queryKey: ["run", otherId], queryFn: () => api.run(otherId), enabled: !!otherId });
  const kernel = run.best?.kernel ?? run.trees[0]?.kernel;
  const oKernel = other.data?.best?.kernel ?? kernel;
  const a = useQuery({ queryKey: ["src", run.id, kernel, run.best?.trial], queryFn: () => api.source(run.id, kernel!, run.best!.trial, run.best!.workspace), enabled: !!run.best && !!kernel });
  const b = useQuery({
    queryKey: ["src", otherId, oKernel, other.data?.best?.trial],
    queryFn: () => api.source(otherId, oKernel!, other.data!.best!.trial, other.data!.best!.workspace),
    enabled: !!other.data?.best && !!oKernel,
  });
  if (!candidates.length) return <Empty>No other run of this kernel to compare with.</Empty>;
  return (
    <div className="space-y-3 p-3">
      <div className="flex items-center gap-2">
        <GitCompare className="h-4 w-4 text-zinc-400" />
        <Select
          className="max-w-xl"
          value={otherId}
          onChange={(e) => setOtherId(e.target.value)}
          options={[{ value: "", label: "Pick a run to compare with…" }, ...candidates.map((c) => ({ value: c.id, label: `${c.rel} · ${c.status} · best ${c.best?.speedup ?? "—"}` }))]}
        />
      </div>
      {other.data && (
        <>
          <table className="data w-full max-w-3xl">
            <thead>
              <tr>
                <th />
                <th>This run</th>
                <th>
                  <Link className="hover:underline" to={`/runs/${otherId}`}>
                    Other run
                  </Link>
                </th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["Best speedup", <Speedup value={run.best?.speedup} outcome={run.best?.outcome} />, <Speedup value={other.data.best?.speedup} outcome={other.data.best?.outcome} />],
                  ["Best time", fmtUs(run.best?.best_us), fmtUs(other.data.best?.best_us)],
                  ["Baseline", fmtUs(run.best?.baseline_us), fmtUs(other.data.best?.baseline_us)],
                  ["Trials", `${run.n_pass}/${run.n_trials}`, `${other.data.n_pass}/${other.data.n_trials}`],
                  ["Variant", run.variant ?? "—", other.data.variant ?? "—"],
                  ["Duration", fmtDuration(run.duration_ms), fmtDuration(other.data.duration_ms)],
                ] as const
              ).map(([k, x, y]) => (
                <tr key={k}>
                  <td className="text-xs text-zinc-500">{k}</td>
                  <td className="font-mono text-xs">{x}</td>
                  <td className="font-mono text-xs">{y}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {a.data && b.data ? (
            <div>
              <div className="mb-1 text-xs text-zinc-500">
                Best kernels: other run ({b.data.name}) on the left, this run ({a.data.name}) on the right
              </div>
              <CodeDiff original={b.data.text} modified={a.data.text} language={languageFor(a.data.name)} />
            </div>
          ) : (
            (run.best && other.data.best) ? <Spinner /> : <Empty>One of the runs has no best trial to diff.</Empty>
          )}
        </>
      )}
    </div>
  );
}

