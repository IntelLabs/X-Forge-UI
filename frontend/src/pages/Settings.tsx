import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, RefreshCw, Save, Terminal, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { CodeEditor } from "../components/CodeEditor";
import { Button, Card, ErrorBox, Field, Input, Segmented, Select, Spinner, Toggle } from "../components/ui";
import { api, type Defaults, type Framework, type Settings, type Target } from "../lib/api";
import { DEVICE_KINDS, DSLS, isHost, kindOf } from "../lib/devices";

const list = (s: string) => s.split(",").map((x) => x.trim()).filter(Boolean);
const optNum = (v: string) => (v === "" ? null : Number(v));

function NumberList({ value, onChange }: { value: number[]; onChange: (v: number[]) => void }) {
  const [text, setText] = useState(value.join(", "));
  useEffect(() => setText(value.join(", ")), [value]);
  const commit = () => onChange(text.split(/[\s,]+/).filter(Boolean).map(Number).filter((x) => Number.isInteger(x) && x > 0));
  return <Input value={text} onChange={(e) => setText(e.target.value)} onBlur={commit} />;
}

const NEW_TARGET: Target = {
  transport: "local",
  scheduler: "slurm",
  host: "",
  device: "",
  pin: "",
  devices: [0],
  device_env: "ZE_AFFINITY_MASK",
  partition: "",
  card: "",
  time: "23:59:00",
  nodes: 1,
  ntasks: 1,
  cpus_per_task: 16,
  exclusive: true,
  extra_directives: [],
  env_setup: "",
  signal_grace_s: 120,
  sweep_grace_s: 10,
  cancel_grace_s: 30,
};
const NEW_FRAMEWORK: Framework = { python: "", reference_python: "", env_setup: "", calibration: "" };

function Remove({ onClick }: { onClick: () => void }) {
  return (
    <button type="button" onClick={onClick} title="Remove">
      <Trash2 className="h-4 w-4 text-zinc-400 hover:text-rose-600" />
    </button>
  );
}

function Add({ onClick }: { onClick: () => void }) {
  return (
    <Button variant="ghost" onClick={onClick}>
      <Plus className="h-3.5 w-3.5" /> Add
    </Button>
  );
}

// How a CPU run is pinned: presets a person can pick without knowing numactl, or their own command.
const PINS = [
  { value: "", label: "Don't pin", hint: "The run may use every core; timings vary more." },
  { value: "numactl --cpunodebind=0 --membind=0", label: "One socket", hint: "Cores and memory of NUMA node 0: steady timings on a multi-socket server." },
  { value: "numactl --interleave=all", label: "Whole machine", hint: "All sockets, memory spread over them." },
];

function PinEditor({ value, set }: { value: string; set: (v: string) => void }) {
  const preset = PINS.find((p) => p.value === value);
  const [custom, setCustom] = useState(!preset);
  return (
    <Field
      label="Pin the run to"
      hint={`${custom ? "Your own command; the run and its calibration start under it." : preset?.hint ?? ""} A calibration is kept per placement, so changing this measures the machine again.`}
      className="md:col-span-4"
    >
      <div className="flex flex-wrap items-center gap-2">
        <Segmented
          value={custom ? "custom" : value}
          onChange={(v) => {
            if (v === "custom") setCustom(true);
            else { setCustom(false); set(v); }
          }}
          options={[...PINS.map((p) => ({ value: p.value, label: p.label })), { value: "custom", label: "Custom…" }]}
        />
        {custom && <Input className="min-w-[22rem] flex-1 font-mono" value={value} placeholder="taskset -c 0-3" onChange={(e) => set(e.target.value)} />}
      </div>
    </Field>
  );
}

function TargetEditor({ value, set, defaultDevice }: { value: Target; set: (p: Partial<Target>) => void; defaultDevice: string }) {
  const host = isHost(value.device || defaultDevice);
  return (
    <div className="grid gap-3 md:grid-cols-4">
      <Field label="Runs on" hint={host ? "Jobs here run on the CPU and are profiled with perf. One run at a time per machine." : DEVICE_KINDS.find((d) => d.value === kindOf(value.device || defaultDevice))?.hint} className="md:col-span-2">
        <Segmented
          value={value.device ? kindOf(value.device) : ""}
          onChange={(v) => set({ device: v })}
          options={[{ value: "", label: `Default (${DEVICE_KINDS.find((d) => d.value === kindOf(defaultDevice))?.label ?? defaultDevice})` }, ...DEVICE_KINDS.map((d) => ({ value: d.value, label: d.label }))]}
        />
      </Field>
      <Field label="Scheduler" className="md:col-span-2">
        <Segmented value={value.scheduler} onChange={(v) => set({ scheduler: v })} options={[{ value: "none", label: "None (this machine)" }, { value: "slurm", label: "Slurm" }]} />
      </Field>
      {value.scheduler === "none" ? (
        host ? null : <>
          <Field label="XPU cards" hint="Comma-separated indices.">
            <Input value={value.devices.join(", ")} onChange={(e) => set({ devices: list(e.target.value).map(Number).filter((x) => !Number.isNaN(x)) })} />
          </Field>
          <Field label="Card variable"><Input value={value.device_env} onChange={(e) => set({ device_env: e.target.value })} /></Field>
          <Field label="Card" hint="A sizing catalog key, e.g. arc-pro-b70. Empty: from the partition or the local GPU."><Input value={value.card ?? ""} onChange={(e) => set({ card: e.target.value })} /></Field>
        </>
      ) : (
        <>
          <Field label="Partition"><Input value={value.partition} onChange={(e) => set({ partition: e.target.value })} /></Field>
          {!host && <Field label="Card" hint="A sizing catalog key, e.g. arc-pro-b70. Empty: from the partition or the local GPU."><Input value={value.card ?? ""} onChange={(e) => set({ card: e.target.value })} /></Field>}
          <Field label="Time limit"><Input value={value.time} onChange={(e) => set({ time: e.target.value })} /></Field>
          <Field label="CPUs per task"><Input type="number" value={value.cpus_per_task} onChange={(e) => set({ cpus_per_task: Number(e.target.value) })} /></Field>
          <Field label="Nodes"><Input type="number" value={value.nodes} onChange={(e) => set({ nodes: Number(e.target.value) })} /></Field>
          <Field label="Tasks"><Input type="number" value={value.ntasks} onChange={(e) => set({ ntasks: Number(e.target.value) })} /></Field>
          <Field label="Exclusive"><Toggle checked={value.exclusive} onChange={(v) => set({ exclusive: v })} label="whole node" /></Field>
          <Field label="Stop before limit (s)" hint="Time to stop cleanly."><Input type="number" value={value.signal_grace_s} onChange={(e) => set({ signal_grace_s: Number(e.target.value) })} /></Field>
          <Field label="Extra #SBATCH directives" hint="Comma-separated, e.g. --gres=gpu:1" className="md:col-span-4">
            <Input value={value.extra_directives.join(", ")} onChange={(e) => set({ extra_directives: list(e.target.value) })} />
          </Field>
        </>
      )}
      <Field label="Leftover process grace (s)"><Input type="number" value={value.sweep_grace_s} onChange={(e) => set({ sweep_grace_s: Number(e.target.value) })} /></Field>
      <Field label="Cancel grace (s)"><Input type="number" value={value.cancel_grace_s} onChange={(e) => set({ cancel_grace_s: Number(e.target.value) })} /></Field>
      {host && <PinEditor value={value.pin ?? ""} set={(pin) => set({ pin })} />}
      <Field
        label="Extra shell lines"
        hint={host ? "Sourced after the job environment on this target. Set the thread count here, e.g. export OMP_NUM_THREADS=64 (one per pinned core)." : "Sourced after the job environment on this target."}
        className="md:col-span-4"
      >
        <Input value={value.env_setup} placeholder={host ? "export OMP_NUM_THREADS=64" : ""} onChange={(e) => set({ env_setup: e.target.value })} />
      </Field>
    </div>
  );
}

export function SettingsPage() {
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["settings"], queryFn: api.settings });
  const system = useQuery({ queryKey: ["system"], queryFn: api.system });
  const [s, setS] = useState<Settings | null>(null);
  const [repos, setRepos] = useState<[string, string][]>([]);
  const [targets, setTargets] = useState<[string, Target][]>([]);
  const [frameworks, setFrameworks] = useState<[string, Framework][]>([]);
  const [showHelp, setShowHelp] = useState(false);
  const help = useQuery({ queryKey: ["xe-forge-help"], queryFn: api.xeForgeHelp, enabled: showHelp });

  useEffect(() => {
    if (q.data) {
      setS(q.data);
      setRepos(Object.entries(q.data.kernel_repos));
      setTargets(Object.entries(q.data.targets));
      setFrameworks(Object.entries(q.data.frameworks));
    }
  }, [q.data]);

  const save = useMutation({
    mutationFn: () =>
      api.saveSettings({
        ...s!,
        kernel_repos: Object.fromEntries(repos.filter(([n, p]) => n && p)),
        targets: Object.fromEntries(targets.filter(([n]) => n)),
        frameworks: Object.fromEntries(frameworks.filter(([n]) => n)),
      }),
    onSuccess: (d) => {
      qc.setQueryData(["settings"], d);
      qc.invalidateQueries({ queryKey: ["system"] });
      qc.invalidateQueries({ queryKey: ["kernels"] });
      qc.invalidateQueries({ queryKey: ["runs"] });
    },
  });

  const redetect = useMutation({
    mutationFn: api.detect,
    onSuccess: (r) => {
      qc.setQueryData(["settings"], r.settings);
      qc.invalidateQueries({ queryKey: ["system"] });
    },
  });

  if (q.isLoading || !s) return <Spinner />;
  const set = (p: Partial<Settings>) => setS({ ...s, ...p });
  const def = (p: Partial<Defaults>) => setS({ ...s, defaults: { ...s.defaults, ...p } });
  const agent = (p: Partial<Settings["agent"]>) => setS({ ...s, agent: { ...s.agent, ...p } });
  const hf = (p: Partial<Settings["huggingface"]>) => setS({ ...s, huggingface: { ...s.huggingface, ...p } });
  const tools = (p: Partial<Settings["tools"]>) => setS({ ...s, tools: { ...s.tools, ...p } });
  const timing = (p: Partial<Settings["timing"]>) => setS({ ...s, timing: { ...s.timing, ...p } });
  const d = s.defaults;
  const defNum = (key: keyof Defaults, label: string, step?: string) => (
    <Field label={label}>
      <Input type="number" step={step} value={d[key] as number} onChange={(e) => def({ [key]: Number(e.target.value) } as Partial<Defaults>)} />
    </Field>
  );
  const defList = (key: "decode_batches" | "prefill_tokens", label: string, hint: string) => (
    <Field label={label} hint={hint}><NumberList value={d[key]} onChange={(v) => def({ [key]: v })} /></Field>
  );
  const defBool = (key: keyof Defaults, label: string, text: string) => (
    <Field label={label}>
      <Toggle checked={d[key] as boolean} onChange={(v) => def({ [key]: v } as Partial<Defaults>)} label={text} />
    </Field>
  );

  return (
    <div className="mx-auto max-w-5xl space-y-4">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-lg font-semibold">Settings</h1>
          <p className="text-sm text-zinc-500">You should not need this page: frameworks, repositories and tools are found or installed for you. Change anything here to override it.</p>
        </div>
        <div className="flex gap-2">
          <Button loading={redetect.isPending} onClick={() => redetect.mutate()} title="Look again in the UI's own directory and on this machine; only empty settings are filled">
            <RefreshCw className="h-3.5 w-3.5" /> Detect again
          </Button>
          <Button variant="primary" loading={save.isPending} onClick={() => save.mutate()}>
            <Save className="h-4 w-4" /> Save
          </Button>
        </div>
      </div>
      <ErrorBox error={q.error ?? save.error} />
      {save.isSuccess && <div className="text-sm text-emerald-700">Saved.</div>}

      <Card title="X-Forge">
        <div className="grid gap-4 p-4 md:grid-cols-2">
          <Field label="Repository root" hint={system.data && (system.data.xe_forge_root_ok ? "found" : "not an X-Forge checkout")}>
            <Input value={s.xe_forge_root} onChange={(e) => set({ xe_forge_root: e.target.value })} />
          </Field>
          <Field label="Python" hint="Empty = installed into the UI's own directory on the first run.">
            <Input value={s.python} onChange={(e) => set({ python: e.target.value })} />
          </Field>
          <Field label="Runs directory" hint={`Every run launched from here. Empty = the UI's home.${system.data ? ` Now: ${system.data.runs_dir}` : ""}`}>
            <Input value={s.runs_dir} onChange={(e) => set({ runs_dir: e.target.value })} />
          </Field>
          <Field label="Cache directory" hint="X-Forge's calibrations and converted models. Empty = its default.">
            <Input value={s.cache_dir} onChange={(e) => set({ cache_dir: e.target.value })} />
          </Field>
          <Field label="Imported run locations" hint="Comma-separated globs, relative to the root or absolute.">
            <Input value={s.scan_roots.join(", ")} onChange={(e) => set({ scan_roots: list(e.target.value) })} />
          </Field>
          <Field label="Lessons directory" hint="Shared --lessons ledger; empty disables it.">
            <Input value={s.lessons_dir} onChange={(e) => set({ lessons_dir: e.target.value })} />
          </Field>
          <Field label="Claude CLI" hint="Empty = whatever is on PATH.">
            <Input value={s.tools.claude_bin} onChange={(e) => tools({ claude_bin: e.target.value })} />
          </Field>
          <Field label="unitrace (Intel GPU profiler)" hint="Empty = the one the job environment provides.">
            <Input value={s.tools.unitrace_bin} onChange={(e) => tools({ unitrace_bin: e.target.value })} />
          </Field>
          <Field label="perf (CPU profiler)" hint="Empty = perf on the job's PATH. CPU runs are profiled with it.">
            <Input value={s.tools.perf_bin} onChange={(e) => tools({ perf_bin: e.target.value })} />
          </Field>
          <Field label="Profile CPU runs" hint="Off: trials on a CPU are timed but not profiled (where perf is not allowed).">
            <Toggle checked={s.tools.perf_enabled !== false} onChange={(v) => tools({ perf_enabled: v ? null : false })} label="with perf" />
          </Field>
          <Field label="Credentials file" hint="Sourced by each job when it exists; keep it chmod 600. API keys and tokens go here, not in any other setting." className="md:col-span-2">
            <Input value={s.env_file} onChange={(e) => set({ env_file: e.target.value })} />
          </Field>
          <div className="md:col-span-2">
            <Button variant="ghost" onClick={() => setShowHelp(!showHelp)}>
              <Terminal className="h-3.5 w-3.5" /> {showHelp ? "Hide" : "Show"} xe-forge --help
            </Button>
            {showHelp &&
              (help.isLoading ? (
                <Spinner />
              ) : (
                <pre className="mt-2 max-h-96 overflow-auto rounded-md bg-zinc-950 p-3 font-mono text-[11px] text-zinc-200">
                  {help.data ? help.data.stdout || help.data.stderr : String(help.error)}
                </pre>
              ))}
          </div>
        </div>
      </Card>

      <Card title="Frameworks" actions={<Add onClick={() => setFrameworks([...frameworks, ["", { ...NEW_FRAMEWORK }]])} />}>
        <div className="space-y-4 p-4">
          <p className="text-xs text-zinc-500">Added automatically when a framework is installed. Add one here only to use your own environment.</p>
          {frameworks.map(([name, f], i) => {
            const patch = (p: Partial<Framework>) => setFrameworks(frameworks.map((r, j) => (j === i ? [r[0], { ...r[1], ...p }] : r)));
            return (
              <div key={i} className="grid gap-3 rounded-md p-3 ring-1 ring-zinc-200 md:grid-cols-2">
                <div className="flex items-end gap-2">
                  <Field label="Name" className="flex-1"><Input placeholder="vllm" value={name} onChange={(e) => setFrameworks(frameworks.map((r, j) => (j === i ? [e.target.value, r[1]] : r)))} /></Field>
                  <Remove onClick={() => setFrameworks(frameworks.filter((_, j) => j !== i))} />
                </div>
                <Field label="Python"><Input placeholder="/path/to/venv/bin/python" value={f.python} onChange={(e) => patch({ python: e.target.value })} /></Field>
                <Field label="Reference Python" hint="GPU torch + transformers, if the framework's own has neither."><Input value={f.reference_python} onChange={(e) => patch({ reference_python: e.target.value })} /></Field>
                <Field label="Calibration file" hint="Empty = measure the device once and reuse it."><Input value={f.calibration} onChange={(e) => patch({ calibration: e.target.value })} /></Field>
                <Field label="Extra shell lines" hint="Sourced before a run of this framework." className="md:col-span-2"><Input value={f.env_setup} onChange={(e) => patch({ env_setup: e.target.value })} /></Field>
              </div>
            );
          })}
        </div>
      </Card>

      <Card title="Kernel repositories" actions={<Add onClick={() => setRepos([...repos, ["", ""]])} />}>
        <div className="space-y-2 p-4">
          <Field label="Repositories directory" hint="Empty = the UI's own directory. Repositories a framework needs are cloned here.">
            <Input value={s.kernel_repos_dir} onChange={(e) => set({ kernel_repos_dir: e.target.value })} />
          </Field>
          <p className="pt-2 text-xs text-zinc-500">Where “by name” single-kernel runs look (X-Forge --kernel-repo).</p>
          {repos.map(([n, p], i) => (
            <div key={i} className="flex gap-2">
              <Input className="w-48" placeholder="name" value={n} onChange={(e) => setRepos(repos.map((r, j) => (j === i ? [e.target.value, r[1]] : r)))} />
              <Input placeholder="path" value={p} onChange={(e) => setRepos(repos.map((r, j) => (j === i ? [r[0], e.target.value] : r)))} />
              <Remove onClick={() => setRepos(repos.filter((_, j) => j !== i))} />
            </div>
          ))}
        </div>
      </Card>

      <Card title="Targets" actions={<Add onClick={() => setTargets([...targets, ["", { ...NEW_TARGET }]])} />}>
        <div className="space-y-4 p-4">
          <p className="text-xs text-zinc-500">Where jobs can run.</p>
          {targets.map(([name, t], i) => (
            <div key={i} className="space-y-3 rounded-md p-3 ring-1 ring-zinc-200">
              <div className="flex items-end gap-2">
                <Field label="Name" className="w-64"><Input value={name} onChange={(e) => setTargets(targets.map((r, j) => (j === i ? [e.target.value, r[1]] : r)))} /></Field>
                <Remove onClick={() => setTargets(targets.filter((_, j) => j !== i))} />
              </div>
              <TargetEditor value={t} defaultDevice={d.device} set={(p) => setTargets(targets.map((r, j) => (j === i ? [r[0], { ...r[1], ...p }] : r)))} />
            </div>
          ))}
        </div>
      </Card>

      <Card title="Defaults for new runs">
        <div className="grid gap-4 p-4 md:grid-cols-4">
          <Field label="Target"><Select value={d.target} onChange={(e) => def({ target: e.target.value })} options={targets.map(([n]) => n).filter(Boolean)} /></Field>
          <Field label="Framework"><Select value={d.framework} onChange={(e) => def({ framework: e.target.value })} options={[{ value: "", label: "None" }, ...frameworks.map(([n]) => n).filter(Boolean)]} /></Field>
          <Field label="Device" hint="For targets that do not set their own."><Select value={kindOf(d.device)} onChange={(e) => def({ device: e.target.value })} options={DEVICE_KINDS.map((k) => ({ value: k.value, label: k.label }))} /></Field>
          <Field label="Kernel language" hint="A CPU kernel run uses C++ unless you pick SYCL."><Select value={d.dsl} onChange={(e) => def({ dsl: e.target.value })} options={DSLS.filter((x) => x.value !== "cpp").map((x) => ({ value: x.value, label: x.label }))} /></Field>
          {defNum("max_trials", "Max trials")}
          {defNum("batch", "Batch")}
          {defNum("input_len", "Input tokens")}
          {defNum("output_len", "Output tokens")}
          {defList("decode_batches", "Decode batches", "Generate rows on the model page: decode M values.")}
          {defList("prefill_tokens", "Prefill sizes", "Generate rows: prefill M = batch × input tokens.")}
          {defNum("min_input_len", "Shortest input")}
          {defNum("top", "Kernels to optimize")}
          {defNum("min_gain", "Smallest gain worth it", "0.001")}
          {defNum("name_coverage", "Naming coverage", "0.01")}
          {defNum("fuse_top", "Fusions to optimize")}
          {defNum("prove_repeat", "Prove captures per arm")}
          {defBool("review", "Review first", "choose kernels")}
          {defBool("fuse", "Fuse", "chains of ops")}
          {defBool("prove", "Prove", "in the model")}
          {defBool("stack_check", "Stack check", "build ports")}
          {defBool("pin_repos", "Pin repositories", "per-run copies")}
          <Field label="Prompts"><Select value={d.prompts} onChange={(e) => def({ prompts: e.target.value })} options={[{ value: "wikitext", label: "WikiText-2" }, { value: "synthetic", label: "Synthetic ids" }]} /></Field>
          {defBool("build_metrics", "Metrics Library", "build it if missing")}
          <Field label="SYCL compiler flags" className="md:col-span-4"><Input value={d.compiler_flags} onChange={(e) => def({ compiler_flags: e.target.value })} /></Field>
        </div>
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Advanced: CPU timing">
          <div className="grid grid-cols-2 gap-4 p-4">
            <p className="col-span-2 text-xs text-zinc-500">How X-Forge times a kernel inside the model on a CPU. Empty leaves its defaults; most runs never need these.</p>
            <Field label="Warm-up calls" hint="X-Forge default 200"><Input type="number" value={s.timing.kernel_warmup ?? ""} onChange={(e) => timing({ kernel_warmup: optNum(e.target.value) })} /></Field>
            <Field label="Timed calls" hint="Default 200, split over the rounds"><Input type="number" value={s.timing.kernel_iters ?? ""} onChange={(e) => timing({ kernel_iters: optNum(e.target.value) })} /></Field>
            <Field label="Rounds" hint="Default 10; more rounds, tighter numbers"><Input type="number" value={s.timing.kernel_rounds ?? ""} onChange={(e) => timing({ kernel_rounds: optNum(e.target.value) })} /></Field>
            <Field label="Profile seconds" hint="Default 10"><Input type="number" value={s.timing.kernel_profile_seconds ?? ""} onChange={(e) => timing({ kernel_profile_seconds: optNum(e.target.value) })} /></Field>
            <Field label="perf events" hint="Default cycles,instructions,cache-misses,branch-misses" className="col-span-2"><Input value={s.timing.model_events} onChange={(e) => timing({ model_events: e.target.value })} /></Field>
          </div>
        </Card>
        <Card title="Agent limits">
          <div className="grid grid-cols-2 gap-4 p-4">
            <p className="col-span-2 text-xs text-zinc-500">Empty leaves X-Forge's own defaults.</p>
            <Field label="Turns per session"><Input type="number" value={s.agent.max_turns ?? ""} onChange={(e) => agent({ max_turns: optNum(e.target.value) })} /></Field>
            <Field label="Turns per agent step"><Input type="number" value={s.agent.agent_max_turns ?? ""} onChange={(e) => agent({ agent_max_turns: optNum(e.target.value) })} /></Field>
            <Field label="Agent timeout (s)"><Input type="number" value={s.agent.timeout_s ?? ""} onChange={(e) => agent({ timeout_s: optNum(e.target.value) })} /></Field>
            <Field label="Benchmark timeout per shape (s)" hint="A hung kernel benchmark ends in VERDICT: TIMEOUT after this; empty leaves X-Forge's 30 min per shape"><Input type="number" value={s.agent.benchmark_timeout_s ?? ""} onChange={(e) => agent({ benchmark_timeout_s: optNum(e.target.value) })} /></Field>
            <Field label="Agent resumes"><Input type="number" value={s.agent.resumes ?? ""} onChange={(e) => agent({ resumes: optNum(e.target.value) })} /></Field>
            <Field label="Model for helper agents" hint="The cheaper model X-Forge's helper agents (running tools, finding code) use, named like your main model, e.g. a smaller one. Empty: the main model." className="col-span-2">
              <Input value={s.agent.fast_model ?? ""} placeholder="same as the main model" onChange={(e) => agent({ fast_model: e.target.value })} />
            </Field>
          </div>
        </Card>
        <Card title="Hugging Face search">
          <div className="grid grid-cols-2 gap-4 p-4">
            <Field label="Endpoint" className="col-span-2"><Input value={s.huggingface.endpoint} onChange={(e) => hf({ endpoint: e.target.value })} /></Field>
            <Field label="Results"><Input type="number" value={s.huggingface.search_limit} onChange={(e) => hf({ search_limit: Number(e.target.value) })} /></Field>
            <Field label="Task filter" hint="Empty = every kind of model."><Input value={s.huggingface.pipeline_tag} onChange={(e) => hf({ pipeline_tag: e.target.value })} /></Field>
          </div>
        </Card>
      </div>

      <Card title="Job environment">
        <div className="p-2">
          <p className="px-2 pb-2 text-xs text-zinc-500">Shell lines sourced before every job, on every target: toolchains, device selectors and the like. $X_FORGE_ROOT and $X_FORGE_DSL are set. Never set an XE_FORGE_* variable here: X-Forge refuses to start with one.</p>
          <CodeEditor value={s.env_setup} onChange={(v) => set({ env_setup: v })} language="shell" height={220} />
        </div>
      </Card>
    </div>
  );
}
