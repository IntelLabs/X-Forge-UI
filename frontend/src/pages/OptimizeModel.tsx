import { useMutation, useQuery } from "@tanstack/react-query";
import { AlertTriangle, ArrowDown, ArrowUp, Bot, Check, ChevronDown, ChevronRight, Info, Lock, Plus, Rocket, Search, Trash2, Wand2, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button, Card, ErrorBox, Field, Input, Segmented, Select, Spinner, Toggle } from "../components/ui";
import { VisionWorkload, VISION_DEFAULTS, type VisionFields } from "../components/VisionWorkload";
import { deviceLabel, isHost, kindOf } from "../lib/devices";
import { api, type Defaults, type FrameworkStatus, type HfModel, type JobSpec, type PrecisionKey, type PreflightCheck, type SizingPlan, type WorkloadRow } from "../lib/api";

function useDebounced<T>(value: T, ms = 400): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

const compact = new Intl.NumberFormat("en", { notation: "compact" });

function ModelResults({ query, tag, onPick, onClose }: { query: string; tag?: string; onPick: (m: HfModel) => void; onClose: () => void }) {
  const q = useQuery({ queryKey: ["hf", query, tag], queryFn: () => api.hfModels(query, tag), retry: false });
  return (
    <div className="mt-2 rounded-md ring-1 ring-zinc-200">
      <div className="flex items-center justify-between border-b border-zinc-100 px-3 py-1.5 text-xs text-zinc-500">
        <span>Hugging Face results for “{query}”, most downloaded first</span>
        <button type="button" onClick={onClose} title="Close">
          <X className="h-3.5 w-3.5 hover:text-zinc-800" />
        </button>
      </div>
      {q.isLoading && <Spinner />}
      <div className="p-2 empty:hidden"><ErrorBox error={q.error} /></div>
      {q.data?.length === 0 && <div className="p-3 text-sm text-zinc-500">No models found.</div>}
      <ul className="max-h-72 overflow-auto">
        {q.data?.map((m) => (
          <li key={m.id}>
            <button type="button" onClick={() => onPick(m)} className="flex w-full items-center justify-between gap-3 px-3 py-1.5 text-left hover:bg-indigo-50">
              <span className="truncate font-mono text-xs text-zinc-900">{m.id}</span>
              <span className="flex shrink-0 items-center gap-3 text-[11px] text-zinc-400">
                {m.gated && (
                  <span className="inline-flex items-center gap-0.5 text-amber-700" title="Needs access approval and a token in the job's environment">
                    <Lock className="h-3 w-3" /> gated
                  </span>
                )}
                {m.pipeline_tag && <span>{m.pipeline_tag}</span>}
                <span>{m.downloads != null ? `${compact.format(m.downloads)} downloads` : ""}</span>
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

function CheckRow({ c }: { c: PreflightCheck }) {
  const icon = c.ok ? (
    <Check className="h-3.5 w-3.5 text-emerald-600" />
  ) : c.level === "info" ? (
    <Info className="h-3.5 w-3.5 text-zinc-400" />
  ) : c.level === "warn" ? (
    <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
  ) : (
    <X className="h-3.5 w-3.5 text-rose-600" />
  );
  return (
    <li className="flex items-start gap-2 py-0.5 text-xs">
      <span className="mt-0.5 shrink-0">{icon}</span>
      <span className="font-medium text-zinc-700">{c.name}</span>
      <span className="truncate font-mono text-[11px] text-zinc-400" title={c.detail}>{c.detail}</span>
    </li>
  );
}

const num = (v: string) => (v === "" ? null : Number(v));

const gib = (b: number | null | undefined) => (b == null ? "?" : `${(b / 2 ** 30).toFixed(1)} GiB`);

const FIT_STYLE: Record<string, string> = {
  fits: "text-emerald-700",
  "too big": "text-rose-700",
  "over context": "text-rose-700",
  unknown: "text-zinc-400",
};

const PRECISION: { key: PrecisionKey; label: string; choices: "compute" | "quantization" | "kv_cache"; hint: string; flags: string[] }[] = [
  { key: "precision", label: "Compute", choices: "compute", hint: "Activations and the math between GEMMs.", flags: ["--precision"] },
  { key: "quantization", label: "Quantization", choices: "quantization", hint: "How the weights are stored: a dtype (int8), a scheme (awq), or scheme:dtype (gptq:int4).", flags: ["--quantization"] },
  { key: "kv_cache", label: "KV cache", choices: "kv_cache", hint: "The dtype the framework stores keys and values in.", flags: ["--kv-cache"] },
];

function Precision({ sizing, value, onChange, flags, action }: {
  sizing?: SizingPlan; value: Partial<Record<PrecisionKey, string | null>>; onChange: (k: PrecisionKey, v: string | null) => void;
  flags?: Record<string, boolean>; action?: boolean;
}) {
  const p = sizing?.precision;
  const fields = action ? PRECISION.filter((f) => f.key !== "kv_cache") : PRECISION; // a policy has no KV cache
  return (
    <div>
      <div className="mb-1 text-xs font-medium text-zinc-600">Precision</div>
      <div className={`grid gap-3 ${action ? "sm:grid-cols-2" : "sm:grid-cols-3"}`}>
        {fields.map((f) => {
          const own = p?.fields[f.key]?.checkpoint;
          const list = `precision-${f.key}`;
          const taken = !flags || f.flags.some((x) => flags[x]);
          return (
            <Field key={f.key} label={f.label} hint={taken ? f.hint : `This X-Forge's run has no ${f.flags[0]} yet: the framework's default is used.`}>
              <Input
                list={list}
                disabled={!taken && !value[f.key]}
                placeholder={own ? `auto (checkpoint: ${own})` : "auto"}
                value={value[f.key] ?? ""}
                onChange={(e) => onChange(f.key, e.target.value.trim() && e.target.value.trim() !== "auto" ? e.target.value.trim() : null)}
              />
              <datalist id={list}>{(p?.choices[f.choices] ?? ["auto"]).map((c) => <option key={c} value={c} />)}</datalist>
            </Field>
          );
        })}
      </div>
      <div className="mt-1 space-y-0.5 text-[11px]">
        {p?.problems.map((x) => <div key={x} className="text-rose-700">{x}</div>)}
        {p?.notes.map((x) => <div key={x} className="text-zinc-500">{x}</div>)}
        <div className="text-zinc-400">
          Empty is auto: the framework's default for this checkpoint. Kernels are optimized for the dtypes the run computes in; X-Forge records what it observed and checks it against what is set here.
        </div>
      </div>
    </div>
  );
}

export interface ActionFields {
  batch: number;
  calls: number;
  steps: number | null;
  prompt: string;
  images: { path: string; name: string }[];
  state: { path: string; name: string } | null;
}

const base = (p: string) => p.split("/").pop() || p;

function ActionWorkload({ sizing, loading, value, onChange, actionPrompt, cardGib, setCardGib }: {
  sizing?: SizingPlan; loading: boolean; value: ActionFields; onChange: (p: Partial<ActionFields>) => void;
  actionPrompt?: string | null; cardGib: string; setCardGib: (v: string) => void;
}) {
  const m = sizing?.model;
  const [imagePath, setImagePath] = useState("");
  const [statePath, setStatePath] = useState("");
  const uploadImages = useMutation({
    mutationFn: async (files: File[]) => Promise.all(files.map((f) => api.uploadInput(f, "image"))),
    onSuccess: (got) => onChange({ images: [...value.images, ...got.map((g) => ({ path: g.path, name: g.name }))] }),
  });
  const uploadState = useMutation({ mutationFn: (f: File) => api.uploadInput(f, "state"), onSuccess: (g) => onChange({ state: { path: g.path, name: g.name } }) });
  const move = (i: number, by: number) => {
    const next = [...value.images];
    const [x] = next.splice(i, 1);
    next.splice(i + by, 0, x);
    onChange({ images: next });
  };
  const left = sizing?.kv_budget_bytes; // card x usable fraction - weights - the framework's reserve
  return (
    <div className="space-y-3">
      <div>
        <div className="mb-1 flex items-center justify-between">
          <span className="text-xs font-medium text-zinc-600">Workload: a robot policy</span>
          {loading && <span className="text-[11px] text-zinc-400">checking…</span>}
        </div>
        <div className="space-y-0.5 text-[11px] text-zinc-500">
          {sizing?.error && <div className="text-amber-700">Model: {sizing.error}</div>}
          {m && <div><span className="font-mono">{m.model_type}</span> · weights {gib(m.weights_bytes)} {m.quantization ?? m.dtype} · <span className="text-zinc-400">{m.reason}</span></div>}
          <div className="flex flex-wrap items-center gap-2">
            {sizing?.card ? <span>{sizing.card.kind === "host" ? "Memory" : "Card"}: {sizing.card.label}, {gib(sizing.card.memory_bytes)}</span> : <span className="text-amber-700">Card not known for this target:</span>}
            <label className="flex items-center gap-1">
              {sizing?.card ? "override" : "memory"}
              <input className="w-16 rounded border border-zinc-200 px-1 py-0.5" type="number" min={1} placeholder="GiB" value={cardGib} onChange={(e) => setCardGib(e.target.value)} />
              GiB
            </label>
            {left != null && (left >= 0
              ? <span className="text-emerald-700">· fits, {gib(left)} left for activations</span>
              : <span className="text-rose-700">· the weights and the framework's reserve do not fit; try a smaller quantization</span>)}
          </div>
        </div>
      </div>
      <div className="grid gap-3 sm:grid-cols-4">
        <Field label="Batch" hint="Observations per call."><Input type="number" min={1} value={value.batch} onChange={(e) => onChange({ batch: Math.max(1, Number(e.target.value) || 1) })} /></Field>
        <Field label="Calls" hint="Policy calls per measured run, one per control step."><Input type="number" min={1} value={value.calls} onChange={(e) => onChange({ calls: Math.max(1, Number(e.target.value) || 1) })} /></Field>
        <Field label="Steps" hint="Denoising steps per call."><Input type="number" min={1} placeholder="policy default" value={value.steps ?? ""} onChange={(e) => onChange({ steps: e.target.value ? Math.max(1, Number(e.target.value)) : null })} /></Field>
        <div />
        <Field label="Instruction" className="sm:col-span-4" hint="What the robot is told to do. Empty: X-Forge's default.">
          <Input placeholder={actionPrompt ?? "X-Forge's default instruction"} value={value.prompt} onChange={(e) => onChange({ prompt: e.target.value })} />
        </Field>
      </div>
      <div>
        <div className="mb-1 text-xs font-medium text-zinc-600">Camera images</div>
        <p className="mb-1 text-[11px] text-zinc-400">View / frame order as the policy takes it. RLDX-1-MT-DROID takes two: the exterior (primary) camera, then the wrist camera, one frame each.</p>
        {value.images.length === 0 && <div className="rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-900 ring-1 ring-amber-200">At least one image: a policy acts on what it sees.</div>}
        <ol className="space-y-1">
          {value.images.map((img, i) => (
            <li key={`${img.path}-${i}`} className="flex items-center gap-2 rounded-md px-2 py-1 ring-1 ring-zinc-200">
              <span className="w-5 text-right font-mono text-[11px] text-zinc-400">{i + 1}</span>
              <span className="truncate text-xs text-zinc-800">{img.name}</span>
              <span className="truncate font-mono text-[11px] text-zinc-400" title={img.path}>{img.path}</span>
              <span className="ml-auto flex shrink-0 gap-1">
                <button type="button" title="Earlier" disabled={i === 0} onClick={() => move(i, -1)} className="text-zinc-400 hover:text-zinc-800 disabled:opacity-30"><ArrowUp className="h-3.5 w-3.5" /></button>
                <button type="button" title="Later" disabled={i === value.images.length - 1} onClick={() => move(i, 1)} className="text-zinc-400 hover:text-zinc-800 disabled:opacity-30"><ArrowDown className="h-3.5 w-3.5" /></button>
                <button type="button" title="Remove" onClick={() => onChange({ images: value.images.filter((_, j) => j !== i) })} className="text-zinc-400 hover:text-rose-600"><Trash2 className="h-3.5 w-3.5" /></button>
              </span>
            </li>
          ))}
        </ol>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <input type="file" multiple accept="image/png,image/jpeg,image/webp,image/bmp" className="text-xs" onChange={(e) => { const f = Array.from(e.target.files ?? []); if (f.length) uploadImages.mutate(f); e.target.value = ""; }} />
          {uploadImages.isPending && <span className="text-xs text-zinc-500">Uploading…</span>}
          <span className="text-[11px] text-zinc-400">or a path on this machine:</span>
          <Input className="w-64" placeholder="/data/frames/primary.png" value={imagePath} onChange={(e) => setImagePath(e.target.value)} />
          <Button type="button" disabled={!imagePath.trim()} onClick={() => { onChange({ images: [...value.images, { path: imagePath.trim(), name: base(imagePath.trim()) }] }); setImagePath(""); }}>
            <Plus className="h-3.5 w-3.5" /> Add
          </Button>
        </div>
        <div className="mt-1 empty:hidden"><ErrorBox error={uploadImages.error} /></div>
      </div>
      <div>
        <div className="mb-1 text-xs font-medium text-zinc-600">Robot state</div>
        {value.state ? (
          <div className="flex items-center gap-2 text-xs">
            <span className="text-zinc-800">{value.state.name}</span>
            <span className="truncate font-mono text-[11px] text-zinc-400">{value.state.path}</span>
            <button type="button" title="Clear" onClick={() => onChange({ state: null })} className="text-zinc-400 hover:text-rose-600"><X className="h-3.5 w-3.5" /></button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <input type="file" accept=".npy,.json" className="text-xs" onChange={(e) => { const f = e.target.files?.[0]; if (f) uploadState.mutate(f); e.target.value = ""; }} />
            <span className="text-[11px] text-zinc-400">or a path:</span>
            <Input className="w-64" placeholder="/data/frames/state.npy" value={statePath} onChange={(e) => setStatePath(e.target.value)} />
            <Button type="button" disabled={!statePath.trim()} onClick={() => { onChange({ state: { path: statePath.trim(), name: base(statePath.trim()) } }); setStatePath(""); }}>Set</Button>
          </div>
        )}
        <p className="mt-1 text-[11px] text-zinc-400">Optional, a .npy or a JSON list of numbers. Empty: zeros of the policy's state size. The images and the state are copied into the run, so every attempt uses the same files.</p>
        <div className="mt-1 empty:hidden"><ErrorBox error={uploadState.error} /></div>
      </div>
    </div>
  );
}

function frameworkNote(f: FrameworkStatus): string {
  if (f.state === "installed") return f.build ? `Built by X-Forge: ${f.build.version ?? ""} ${f.build.ref ?? ""}, torch ${f.build.torch ?? "?"}` : "Installed";
  if (f.state === "setup") return `Built by X-Forge's agent on the first run, from ${(f.source ?? "").replace("https://github.com/", "")}`;
  if (f.state === "install") return f.built_from_source ? "Built from source on first run" : "Installed automatically on first run";
  if (f.state === "blocked") return `Needs ${f.needs.join(", ")}`;
  return f.source ? "Needs an X-Forge that builds frameworks (--framework-source)" : "Not installed; no install recipe";
}

function Workload({ sizing, loading, rows, setRows, cardGib, setCardGib, generate, generating, error, defaults }: {
  sizing?: SizingPlan; loading: boolean; rows: WorkloadRow[]; setRows: (r: WorkloadRow[]) => void;
  cardGib: string; setCardGib: (v: string) => void; generate: () => void; generating: boolean; error: unknown; defaults: Defaults;
}) {
  const m = sizing?.model;
  const edit = (i: number, p: Partial<WorkloadRow>) => setRows(rows.map((r, j) => (j === i ? { ...r, ...p } : r)));
  const sized = sizing?.rows ?? [];
  return (
    <div>
      <div className="mb-1 flex items-center justify-between">
        <span className="text-xs font-medium text-zinc-600">Workload</span>
        {loading && <span className="text-[11px] text-zinc-400">checking…</span>}
      </div>
      <div className="mb-2 space-y-0.5 text-[11px] text-zinc-500">
        {sizing?.error && <div className="text-amber-700">Model: {sizing.error}</div>}
        {m && (
          <div>
            <span className="font-mono">{m.model_type}</span> · {m.layers} layers · {m.kv_heads} KV heads × {m.head_dim} · context {m.context ?? "?"} · weights {gib(m.weights_bytes)} {m.quantization ?? m.dtype}
            {m.experts ? ` · ${m.experts} experts, ${m.experts_per_token ?? "?"} per token` : ""}
            {m.kv_bytes_per_token ? ` · ${(m.kv_bytes_per_token / 1024).toFixed(0)} KiB KV per token` : ""}
            {!m.formula && <span className="text-amber-700"> · {m.reason}</span>}
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2">
          {sizing?.card ? (
            <span>{sizing.card.kind === "host" ? "Memory" : "Card"}: {sizing.card.label}, {gib(sizing.card.memory_bytes)} ({sizing.card.kind === "host" ? sizing.card.how : `${sizing.card.source}, from ${sizing.card.how}`})</span>
          ) : (
            <span className="text-amber-700">Card not known for this target:</span>
          )}
          <label className="flex items-center gap-1">
            {sizing?.card ? "override" : "memory"}
            <input className="w-16 rounded border border-zinc-200 px-1 py-0.5" type="number" min={1} placeholder="GiB" value={cardGib} onChange={(e) => setCardGib(e.target.value)} />
            GiB
          </label>
          {sizing?.kv_budget_bytes != null && <span>· KV cache budget {gib(sizing.kv_budget_bytes)}</span>}
        </div>
      </div>
      <div className="overflow-x-auto">
        <table className="data w-full">
          <thead>
            <tr>
              <th>Batch</th>
              <th>Input tokens</th>
              <th>Output tokens</th>
              <th>Weight</th>
              <th className="text-right">Decode M</th>
              <th className="text-right">Prefill M</th>
              <th>Fits</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => {
              const s = sized[i];
              const cell = (k: keyof WorkloadRow, min: number, step?: string) => (
                <Input className="w-24" type="number" min={min} step={step} value={r[k]} onChange={(e) => edit(i, { [k]: Number(e.target.value) })} />
              );
              return (
                <tr key={i}>
                  <td>{cell("batch", 1)}</td>
                  <td>{cell("input_len", 1)}</td>
                  <td>{cell("output_len", 32)}</td>
                  <td>{cell("weight", 0, "0.05")}</td>
                  <td className="text-right font-mono text-xs">{r.batch}</td>
                  <td className="text-right font-mono text-xs">{r.batch * r.input_len}</td>
                  <td className={`text-xs ${FIT_STYLE[s?.fit ?? "unknown"]}`} title={s?.detail}>
                    {s?.fit ?? "…"}
                    {s?.max_batch != null && <span className="text-zinc-400"> (up to {s.max_batch})</span>}
                  </td>
                  <td>
                    <button type="button" title="Remove row" disabled={rows.length === 1} onClick={() => setRows(rows.filter((_, j) => j !== i))} className="text-zinc-400 hover:text-rose-600 disabled:opacity-30">
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <Button type="button" onClick={() => setRows([...rows, { ...rows[rows.length - 1] }])}>
          <Plus className="h-3.5 w-3.5" /> Add row
        </Button>
        <Button type="button" loading={generating} onClick={generate} title={`Decode batches ${defaults.decode_batches.join(", ")}; prefill sizes ${defaults.prefill_tokens.join(", ")} (Settings)`}>
          <Wand2 className="h-3.5 w-3.5" /> Generate rows
        </Button>
      </div>
      <div className="mt-2 empty:hidden"><ErrorBox error={error} /></div>
      <p className="mt-1 text-[11px] text-zinc-400">
        Kernels are optimized for exactly these shapes: decode runs at M = batch, prefill at M = batch × input tokens. Weight is each row's share of serving time; weights are scaled to sum to 1. Several rows run as one capture at the largest batch × input, the launcher rerun per row, merged by weight. Generate rows pairs the decode batches and prefill sizes set in Settings.
      </p>
    </div>
  );
}

export function OptimizeModel() {
  const nav = useNavigate();
  const system = useQuery({ queryKey: ["system"], queryFn: api.system });
  const d = system.data?.defaults;

  const [model, setModel] = useState("");
  const [search, setSearch] = useState<string | null>(null);
  const [advanced, setAdvanced] = useState(false);
  const [details, setDetails] = useState(false);
  const [promptMode, setPromptMode] = useState<"wikitext" | "upload">("wikitext");
  const upload = useMutation({ mutationFn: api.uploadPrompts, onSuccess: (r) => set({ prompt_file: r.path }) });
  const [over, setOver] = useState<Partial<JobSpec>>({});
  const set = (p: Partial<JobSpec>) => setOver((o) => ({ ...o, ...p }));
  const [kind, setKind] = useState<"text" | "vision" | "action">("text");
  const [vis, setVis] = useState<VisionFields>(VISION_DEFAULTS);
  const vision = kind === "vision";
  const [act, setAct] = useState<ActionFields>({ batch: 1, calls: 8, steps: null, prompt: "", images: [], state: null });
  const [notes, setNotes] = useState("");
  const action = kind === "action";

  // What is shown is the override if there is one, else the setting; only overrides are sent.
  const target = over.target ?? d?.target ?? "";
  const serves = (f: FrameworkStatus) => (f.workloads ?? ["text"]).includes(kind);
  const offered = (system.data?.framework_status ?? []).filter(serves);
  const targetInfo = system.data?.targets[target];
  // What the run executes on: the target's device when it sets one, else the person's choice here.
  const fixedDevice = targetInfo?.device || "";
  const device = fixedDevice || over.device || system.data?.defaults.device || "xpu";
  const runsHere = (f: FrameworkStatus) => (f.devices ?? ["xpu", "cpu", "cuda"]).includes(kindOf(device));
  const usable = (f: FrameworkStatus) => runsHere(f) && f.state !== "missing" && f.state !== "blocked";
  const wanted = over.framework ?? d?.framework ?? "";
  const framework = offered.some((f) => f.key === wanted && runsHere(f)) ? wanted : (offered.find((f) => usable(f) && f.state === "installed") ?? offered.find(usable) ?? offered.find(runsHere) ?? offered[0])?.key ?? wanted;
  const partition = over.slurm?.partition ?? targetInfo?.partition ?? "";
  const [rowsOver, setRows] = useState<WorkloadRow[] | null>(null);
  const [cardGib, setCardGib] = useState("");
  const rows = useMemo<WorkloadRow[]>(
    () => rowsOver ?? (d ? [{ batch: d.batch, input_len: d.input_len, output_len: d.output_len, weight: 1 }] : []),
    [rowsOver, d],
  );
  const single = rows.length === 1 ? rows[0] : null;
  const framework_notes = useMemo(() => notes.split("\n").map((n) => n.trim()).filter(Boolean), [notes]);
  const job = useMemo<Partial<JobSpec>>(
    () => vision
      ? { kind: "e2e", model: model.trim(), target, ...over, device: fixedDevice ? undefined : device, framework, workload: "vision", framework_notes,
          batch: vis.frames > 1 ? 1 : vis.batch, steps: vis.steps, height: vis.height, width: vis.width, frames: vis.frames,
          prompt: vis.prompt.trim() || null, negative_prompt: vis.negative.trim() || null,
          input_images: vis.image ? [vis.image.path] : [], input_video: vis.video?.path ?? null, input_video_time: vis.video?.time ?? null,
          rows: [], prompt_file: null, kv_cache: null, fuse: over.fuse ?? false, prove: over.prove ?? true }
      : action
      ? { kind: "e2e", model: model.trim(), target, ...over, device: fixedDevice ? undefined : device, framework, workload: "action", framework_notes,
          batch: act.batch, calls: act.calls, steps: act.steps, prompt: act.prompt.trim() || null,
          input_images: act.images.map((i) => i.path), state: act.state?.path ?? null,
          rows: [], prompt_file: null, kv_cache: null, fuse: over.fuse ?? false, prove: over.prove ?? true }
      : { kind: "e2e", model: model.trim(), target, ...over, device: fixedDevice ? undefined : device, framework, framework_notes,
          ...(single ? { batch: single.batch, input_len: single.input_len, output_len: single.output_len, rows: [] } : { rows }) },
    [action, vision, act, vis, model, target, framework, over, single, rows, framework_notes, device, fixedDevice],
  );
  const where = { model: model.trim(), framework, target, partition, device, card_memory_gib: cardGib ? Number(cardGib) : null };
  const precision = { precision: over.precision ?? null, quantization: over.quantization ?? null, kv_cache: over.kv_cache ?? null };
  const sizingBody = useDebounced({ ...where, rows, ...precision });
  const sizing = useQuery({
    queryKey: ["sizing", sizingBody],
    queryFn: () => api.sizing(sizingBody),
    enabled: !!system.data,
    placeholderData: (prev) => prev,
    retry: false,
  });
  const generate = useMutation({
    mutationFn: () => api.sizing({ ...where, decode: d?.decode_batches, prefill: d?.prefill_tokens, output_len: single?.output_len ?? d?.output_len }),
    onSuccess: (p) => setRows(p.rows.map(({ batch, input_len, output_len, weight }) => ({ batch, input_len, output_len, weight }))),
  });

  const debounced = useDebounced(job);
  const preflight = useQuery({
    queryKey: ["preflight", debounced],
    queryFn: () => api.preflight(debounced),
    enabled: !!system.data,
  });
  const start = useMutation({ mutationFn: () => api.createRun(job), onSuccess: (r) => nav(`/runs/${r.id}`) });
  // A robotics model is a policy: switch once per model, when the sizing says so.
  const [switchedFor, setSwitchedFor] = useState("");
  const said = sizing.data?.model?.workload;
  useEffect(() => {
    if (said && model.trim() && switchedFor !== model.trim()) {
      setSwitchedFor(model.trim());
      if (said === "action" && system.data?.forge?.flags?.["--calls"]) setKind("action");
      if (said === "vision" && system.data?.forge?.flags?.["--frames"]) setKind("vision");
      if (said === "text" && kind === "vision") setKind("text");
    }
  }, [said, model, switchedFor, system.data]); // eslint-disable-line react-hooks/exhaustive-deps

  if (system.isLoading || !d || !system.data) return <Spinner />;
  const failing = preflight.data?.checks.filter((c) => !c.ok && c.level === "error") ?? [];
  const checks = preflight.data?.checks ?? [];
  const metrics = checks.find((c) => c.name === "Metrics Library");
  const visible = checks.filter((c) => c.show || (!c.ok && c.level !== "info"));
  const hidden = checks.filter((c) => !visible.includes(c));
  const showSearch = () => model.trim() && setSearch(model.trim());
  const takesAction = !!system.data.forge?.flags?.["--calls"];

  return (
    <div className="mx-auto max-w-3xl space-y-4">
      <div>
        <h1 className="text-lg font-semibold">Optimize a model</h1>
        <p className="text-sm text-zinc-500">Profile a model in its serving framework, find the kernels it spends its time in, and optimize them.</p>
      </div>

      <Card>
        <div className="space-y-4 p-4">
          <div>
            <div className="mb-1 text-xs font-medium text-zinc-600">What it is</div>
            <Segmented value={kind} onChange={(v) => setKind(v)} options={[
              { value: "text", label: "Text model" },
              { value: "vision", label: system.data.forge?.flags?.["--frames"] ? "Image / video model" : "Image / video model (update X-Forge)" },
              { value: "action", label: takesAction ? "Robot policy" : "Robot policy (update X-Forge)" },
            ]} />
            {action && !takesAction && <p className="mt-1 text-[11px] text-amber-700">This X-Forge's run has no --workload action yet: update X-Forge.</p>}
          </div>
          <Field label="Model" hint={action ? "A robot policy on Hugging Face (robotics), or a local path, e.g. RLWRLD/RLDX-1-MT-DROID." : "A Hugging Face id or a local path. Search sends what you type to Hugging Face."}>
            <div className="flex gap-2">
              <Input
                autoFocus
                placeholder={action ? "RLWRLD/RLDX-1-MT-DROID" : "Qwen/Qwen2.5-0.5B-Instruct"}
                value={model}
                onChange={(e) => setModel(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    showSearch();
                  }
                }}
              />
              <Button type="button" onClick={showSearch} disabled={!model.trim()}>
                <Search className="h-3.5 w-3.5" /> Search
              </Button>
            </div>
          </Field>
          {search && <ModelResults query={search} tag={action ? "robotics" : vision ? "all" : undefined} onClose={() => setSearch(null)}
            onPick={(m) => { setModel(m.id); setSearch(null); if (m.pipeline_tag === "robotics" && takesAction) setKind("action"); }} />}

          <div>
            <div className="mb-1 text-xs font-medium text-zinc-600">Framework</div>
            <div className="grid gap-2 sm:grid-cols-2">
              {offered.length === 0 && <div className="text-xs text-zinc-500">No framework here serves {action ? "robot policies" : vision ? "image or video models" : "text models"}.</div>}
              {offered.map((f) => {
                const active = framework === f.key;
                return (
                  <button
                    key={f.key}
                    type="button"
                    disabled={f.state === "missing" || f.state === "blocked" || !runsHere(f)}
                    title={runsHere(f) ? undefined : `Installed here for ${(f.devices ?? []).map(deviceLabel).join(", ")}; this target runs on ${deviceLabel(device)}.`}
                    onClick={() => set({ framework: f.key })}
                    className={`rounded-md p-3 text-left ring-1 disabled:cursor-not-allowed disabled:opacity-50 ${active ? "bg-indigo-50 ring-2 ring-indigo-500" : "bg-white ring-zinc-200 hover:bg-zinc-50"}`}
                  >
                    <div className="flex items-center gap-1 text-sm font-medium text-zinc-900">{f.workloads?.includes("action") && <Bot className="h-3.5 w-3.5 text-zinc-500" />}{f.label}</div>
                    <div className={`text-xs ${f.state === "installed" && runsHere(f) ? "text-emerald-700" : "text-zinc-500"}`}>
                      {runsHere(f) ? frameworkNote(f) : `Not for ${deviceLabel(device)}: installed here for ${(f.devices ?? []).map(deviceLabel).join(", ")}`}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field
              label="Run on"
              hint={targetInfo?.scheduler === "slurm" ? `Slurm${targetInfo.partition ? `, partition ${targetInfo.partition}` : ""}.` : "This machine."}
            >
              <Select
                value={target}
                onChange={(e) => set({ target: e.target.value, slurm: {}, device: undefined })}
                options={Object.entries(system.data.targets).map(([name, t]) => ({ value: name, label: t.device ? `${name} · ${deviceLabel(t.device)}` : name }))}
              />
            </Field>
            <Field
              label="Runs on"
              hint={fixedDevice
                ? `Set by target ${target}${isHost(device) && targetInfo?.pin ? `, pinned (${targetInfo.pin})` : ""}. Change it in Settings > Targets.`
                : isHost(device)
                  ? `The CPU${targetInfo?.pin ? `, pinned (${targetInfo.pin})` : ""}; profiled with perf, sized against the machine's memory. Frameworks built for Intel GPUs are greyed out.`
                  : "An Intel GPU; profiled with unitrace."}
            >
              <Segmented
                value={kindOf(device) === "cpu" ? "cpu" : "xpu"}
                onChange={(v) => { if (!fixedDevice) set({ device: v }); }}
                options={[{ value: "xpu", label: "Intel GPU", disabled: !!fixedDevice && kindOf(device) !== "xpu" }, { value: "cpu", label: "CPU", disabled: !!fixedDevice && kindOf(device) !== "cpu" }]}
              />
            </Field>
            {targetInfo?.scheduler === "slurm" && (
              <Field label="Partition">
                <Select
                  value={over.slurm?.partition ?? targetInfo.partition}
                  onChange={(e) => set({ slurm: { ...over.slurm, partition: e.target.value || undefined } })}
                  options={[...(targetInfo.partition ? [] : [{ value: "", label: "Cluster default" }]), ...system.data.partitions]}
                />
              </Field>
            )}
          </div>

          <Precision sizing={sizing.data} value={precision} onChange={(k, v) => set({ [k]: v })} flags={system.data.forge?.flags} action={action || vision} />

          {vision ? (
            <VisionWorkload sizing={sizing.data} loading={sizing.isFetching} value={vis} onChange={(p) => setVis((v) => ({ ...v, ...p }))}
              visionPrompt={system.data.forge?.vision_prompt} cardGib={cardGib} setCardGib={setCardGib} />
          ) : action ? (
            <ActionWorkload sizing={sizing.data} loading={sizing.isFetching} value={act} onChange={(p) => setAct((a) => ({ ...a, ...p }))}
              actionPrompt={system.data.forge?.action_prompt} cardGib={cardGib} setCardGib={setCardGib} />
          ) : (
            <Workload sizing={sizing.data} loading={sizing.isFetching} rows={rows} setRows={setRows} cardGib={cardGib} setCardGib={setCardGib}
              generate={() => generate.mutate()} generating={generate.isPending} error={sizing.error ?? generate.error} defaults={d} />
          )}

          <button type="button" className="flex items-center gap-1 text-xs font-medium text-zinc-500 hover:text-zinc-800" onClick={() => setAdvanced(!advanced)}>
            {advanced ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />} Advanced
          </button>
          {advanced && (
            <div className="grid gap-4 border-t border-zinc-100 pt-4 sm:grid-cols-3">
              {!action && !vision && <div className="sm:col-span-3">
                <div className="mb-1 text-xs font-medium text-zinc-600">Prompts</div>
                <Segmented value={promptMode} onChange={(v) => { setPromptMode(v); if (v === "wikitext") { upload.reset(); set({ prompt_file: null }); } }} options={[{ value: "wikitext", label: "WikiText" }, { value: "upload", label: "Upload a file" }]} />
                {promptMode === "upload" && (
                  <div className="mt-2 flex items-center gap-3">
                    <input type="file" accept=".txt,text/plain" className="text-xs" onChange={(e) => { const f = e.target.files?.[0]; if (f) upload.mutate(f); }} />
                    {upload.isPending && <span className="text-xs text-zinc-500">Uploading…</span>}
                    {upload.data && <span className="text-xs text-emerald-700">{upload.data.name} uploaded</span>}
                  </div>
                )}
                <p className="mt-1 text-[11px] text-zinc-400">Plain text; the run's prompts are cut from it.</p>
                <div className="mt-2 empty:hidden"><ErrorBox error={upload.error} /></div>
              </div>}
              <Field label="Kernels to optimize"><Input type="number" value={over.top ?? d.top} onChange={(e) => set({ top: num(e.target.value) })} /></Field>
              <Field label="Smallest gain worth it"><Input type="number" step="0.001" value={over.min_gain ?? d.min_gain} onChange={(e) => set({ min_gain: num(e.target.value) })} /></Field>
              <Field label="Turn limit per session"><Input type="number" placeholder="X-Forge default" value={over.max_turns ?? ""} onChange={(e) => set({ max_turns: num(e.target.value) })} /></Field>
              <Field label="Calibration file" hint="Empty: use the framework's, or measure the device once." className="sm:col-span-3"><Input value={over.calibration ?? ""} onChange={(e) => set({ calibration: e.target.value || null })} /></Field>
              <Field label="Review first"><Toggle checked={over.review ?? d.review} onChange={(v) => set({ review: v })} label="choose kernels after analysis" /></Field>
              {!action && !vision && <Field label="Fuse"><Toggle checked={over.fuse ?? d.fuse} onChange={(v) => set({ fuse: v })} label="fuse chains of ops" /></Field>}
              <Field label="Prove"><Toggle checked={over.prove ?? (action || vision ? true : d.prove)} onChange={(v) => set({ prove: v })} label="measure in the model" /></Field>
              <Field label="Stack check" hint="Each patch is built and tested in the framework's own environment, the proof it works there; without it no patch is marked mergeable."><Toggle checked={over.stack_check ?? d.stack_check} onChange={(v) => set({ stack_check: v })} label="build and test each patch in the framework" /></Field>
              <Field label="Pin repositories"><Toggle checked={over.pin_repos ?? d.pin_repos} onChange={(v) => set({ pin_repos: v })} label="this run's own checkouts" /></Field>
              <Field label="Framework notes" className="sm:col-span-3" hint="What the capture agent cannot discover, one per line. The framework's own notes are added for you.">
                <textarea className="h-16 w-full rounded-md border border-zinc-200 px-2 py-1 font-mono text-xs" value={notes} onChange={(e) => setNotes(e.target.value)}
                  placeholder={action ? "the wrist camera is mounted upside down" : "needs --enforce-eager on XPU"} />
              </Field>
              {targetInfo?.scheduler === "slurm" && (
                <Field label="Time limit"><Input placeholder={targetInfo.time} value={over.slurm?.time ?? ""} onChange={(e) => set({ slurm: { ...over.slurm, time: e.target.value || undefined } })} /></Field>
              )}
            </div>
          )}
        </div>
      </Card>

      <Card>
        <div className="p-4">
          {preflight.isLoading && <Spinner />}
          <ErrorBox error={preflight.error ?? start.error} />
          <ul>{visible.map((c) => <CheckRow key={c.name} c={c} />)}</ul>
          {metrics && !metrics.ok && (metrics.build_ok ? (
            <div className="mt-2 rounded-md bg-amber-50 p-3 text-xs text-amber-900 ring-1 ring-amber-200">
              <p className="mb-2">Without the Metrics Library, unitrace may not collect hardware counters. The build tools are here, so it can be built from source into the UI's directory.</p>
              <Toggle checked={over.build_metrics ?? d.build_metrics} onChange={(v) => set({ build_metrics: v })} label="Build it as the run's first step" />
            </div>
          ) : (
            <div className="mt-2 rounded-md bg-amber-50 p-3 text-xs text-amber-900 ring-1 ring-amber-200">
              Without the Metrics Library, unitrace may not collect hardware counters, and it cannot be built here. Please install {metrics.missing_tools?.join(", ")}, or put <span className="font-mono">libigdml.so.1</span> in <span className="font-mono">{metrics.install_dir}</span>. You can still start the run without it.
            </div>
          ))}
          {details && <ul className="mt-1 border-t border-zinc-100 pt-1">{hidden.map((c) => <CheckRow key={c.name} c={c} />)}</ul>}
          <div className="mt-3 flex items-center justify-between gap-3">
            <button type="button" className="text-xs text-zinc-500 hover:text-zinc-800" onClick={() => setDetails(!details)}>
              {failing.length ? `Fix ${failing.length} item${failing.length > 1 ? "s" : ""} first` : "Ready"} · {details ? "hide" : "show"} details
            </button>
            <Button variant="primary" loading={start.isPending} disabled={!preflight.data?.ok || !model.trim() || (!action && !vision && promptMode === "upload" && !over.prompt_file) || (action && !act.images.length) || (vision && !!sizing.data?.model?.takes_image && !vis.image)} onClick={() => start.mutate()}>
              <Rocket className="h-4 w-4" /> Start
            </Button>
          </div>
        </div>
      </Card>
    </div>
  );
}
