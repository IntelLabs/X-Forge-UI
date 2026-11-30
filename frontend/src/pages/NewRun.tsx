import { useMutation, useQuery } from "@tanstack/react-query";
import { Boxes, Check, Code2, FileCode, LayoutTemplate, Rocket, Search } from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { CodeEditor } from "../components/CodeEditor";
import { Badge, Button, Card, ErrorBox, Field, Input, Segmented, Select, Spinner, Textarea, Toggle } from "../components/ui";
import { api, type JobSpec, type KernelRow, type SpecCheck, type TemplateParam } from "../lib/api";
import { DEVICE_KINDS, defaultDsl, dslsFor, isHost, kindOf } from "../lib/devices";
import { languageFor } from "../lib/format";

type Mode = JobSpec["mode"];

const CODE_SKELETON = `import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


def get_inputs():
    return [torch.randn(4096, 4096, dtype=torch.bfloat16)]


def get_init_inputs():
    return []
`;

const SPEC_SKELETON = `inputs:
  x: {shape: [M, N], dtype: bfloat16}
bench-xpu:
  - {params: [x], dims: {M: 4096, N: 4096}, flop: "M*N", bytes: "2*M*N*2"}
default_variant: bench-xpu
`;

/** Debounce a value so the API is not called on every keystroke. */
function useDebounced<T>(value: T, ms = 400): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

function coerce(p: TemplateParam, raw: unknown): unknown {
  if (p.type === "int") return raw === "" ? raw : Number.parseInt(String(raw), 10);
  if (p.type === "float") return raw === "" ? raw : Number.parseFloat(String(raw));
  return raw;
}

export function NewRun() {
  const [params] = useSearchParams();
  const nav = useNavigate();
  const system = useQuery({ queryKey: ["system"], queryFn: api.system });
  const kernels = useQuery({ queryKey: ["kernels"], queryFn: api.kernels });
  const templates = useQuery({ queryKey: ["templates"], queryFn: api.templates });
  const repoNames = Object.keys(system.data?.kernel_repos ?? {});

  const [step, setStep] = useState(0);
  const [mode, setMode] = useState<Mode>("name");
  const [job, setJob] = useState<Partial<JobSpec>>({
    kernel_name: "",
    kernel_repos: [],
    unitrace: null,
    hints: "",
    use_lessons: true,
    extra_args: [],
    slurm: {},
  });
  const patch = (p: Partial<JobSpec>) => setJob((j) => ({ ...j, ...p }));
  const curTarget = system.data?.targets[job.target ?? ""];

  // Sources for template / existing / code modes.
  const [tplName, setTplName] = useState("");
  const [tplParams, setTplParams] = useState<Record<string, unknown>>({});
  const [existing, setExisting] = useState<KernelRow | null>(null);
  const [kernelCode, setKernelCode] = useState(CODE_SKELETON);
  const [referenceCode, setReferenceCode] = useState("");
  const [specYaml, setSpecYaml] = useState("");
  const [specLoaded, setSpecLoaded] = useState(""); // spec as read from disk; send only if edited

  // Defaults once system info arrives.
  useEffect(() => {
    if (!system.data) return;
    setJob((j) => ({
      ...j,
      target: j.target ?? system.data.defaults.target,
      engine: j.engine ?? system.data.defaults.engine,
      device: j.device ?? (system.data.targets[j.target ?? system.data.defaults.target]?.device || system.data.defaults.device),
      dsl: j.dsl ?? defaultDsl(j.device ?? (system.data.targets[j.target ?? system.data.defaults.target]?.device || system.data.defaults.device), system.data.defaults.dsl),
      max_trials: j.max_trials ?? system.data.defaults.max_trials,
      kernel_repos: j.kernel_repos?.length ? j.kernel_repos : repoNames.slice(0, 1),
      device_index: j.device_index ?? system.data.targets[j.target ?? system.data.defaults.target]?.devices[0] ?? 0,
    }));
  }, [system.data]); // eslint-disable-line react-hooks/exhaustive-deps

  // Prefill: ?kernel=<catalog name>, ?template=<name>, ?from=<run id>.
  const fromId = params.get("from");
  const fromRun = useQuery({ queryKey: ["run", fromId], queryFn: () => api.run(fromId!), enabled: !!fromId });
  useEffect(() => {
    const name = params.get("kernel");
    if (!name || !kernels.data) return;
    const row = kernels.data.find((k) => k.name === name);
    if (!row) return patch({ kernel_name: name });
    pickExisting(row);
  }, [kernels.data]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const t = params.get("template");
    if (t) {
      setMode("template");
      setTplName(t);
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const spec = fromRun.data?.job?.spec;
    if (!spec) return;
    setMode(spec.mode);
    setJob({ ...spec, kernel_repos: spec.kernel_repos.map((p) => repoNames.find((n) => system.data?.kernel_repos[n] === p) ?? p) });
    if (spec.kernel_code) setKernelCode(spec.kernel_code);
    if (spec.reference_code) setReferenceCode(spec.reference_code);
    if (spec.spec_yaml) setSpecYaml(spec.spec_yaml);
    if (spec.template) {
      setTplName(spec.template.name);
      setTplParams(spec.template.params);
    }
  }, [fromRun.data, system.data]); // eslint-disable-line react-hooks/exhaustive-deps

  function pickExisting(row: KernelRow) {
    setExisting(row);
    patch({ kernel_name: row.name, dsl: row.dsl ?? job.dsl });
    if (row.repo_name && !row.kernel_file) {
      // a manifest entry: the kernel lives in a repo and is located by name
      setMode("name");
      patch({ kernel_name: row.name, dsl: row.dsl ?? job.dsl, kernel_repos: [row.repo_name] });
    } else {
      setMode("existing");
    }
    if (row.spec_file) {
      api.readSpec(row.spec_file).then((s) => {
        setSpecYaml(s.yaml);
        setSpecLoaded(s.yaml);
      });
    } else {
      setSpecYaml("");
      setSpecLoaded("");
    }
  }

  // Template rendering follows the params form.
  const tpl = useQuery({ queryKey: ["template", tplName], queryFn: () => api.template(tplName), enabled: mode === "template" && !!tplName });
  useEffect(() => {
    if (!tpl.data) return;
    setTplParams((cur) => Object.fromEntries(tpl.data.params.map((p) => [p.name, p.name in cur ? cur[p.name] : p.default])));
  }, [tpl.data]);
  const tplParamsD = useDebounced(tplParams);
  const rendered = useQuery({
    queryKey: ["render", tplName, tplParamsD],
    queryFn: () => api.renderTemplate(tplName, tplParamsD),
    enabled: mode === "template" && !!tpl.data,
    retry: false,
  });
  useEffect(() => {
    const r = rendered.data;
    if (!r) return;
    if (r.kernel) setKernelCode(r.kernel);
    setReferenceCode(r.reference ?? "");
    setSpecYaml(r.spec ?? "");
    setSpecLoaded("");
    patch({ kernel_name: r.kernel_name, dsl: r.dsl ?? job.dsl, kernel_filename: r.kernel_filename, hints: r.hints || job.hints });
  }, [rendered.data]); // eslint-disable-line react-hooks/exhaustive-deps

  // Spec validation.
  const specD = useDebounced(specYaml);
  const specCheck = useQuery({ queryKey: ["spec", specD], queryFn: () => api.validateSpec(specD), enabled: !!specD.trim(), retry: false });

  // The job as sent to the backend.
  const full: Partial<JobSpec> = useMemo(() => {
    const j: Partial<JobSpec> = { ...job, mode, kernel_file: null, reference_file: null, spec_file: null, kernel_code: null, reference_code: null, spec_yaml: null, template: null };
    if (mode !== "name") j.kernel_repos = [];
    if (mode === "existing" && existing) {
      j.kernel_file = existing.kernel_file;
      j.reference_file = existing.reference_file;
      j.spec_file = existing.spec_file;
    }
    if (mode === "template" || mode === "code") {
      j.kernel_code = kernelCode;
      j.reference_code = referenceCode.trim() ? referenceCode : null;
      if (mode === "template") j.template = { name: tplName, params: tplParams };
      else j.kernel_filename = null;
    }
    if (specYaml.trim() && specYaml !== specLoaded) j.spec_yaml = specYaml;
    if (!specYaml.trim()) j.spec_file = null;
    return j;
  }, [job, mode, existing, kernelCode, referenceCode, tplName, tplParams, specYaml, specLoaded]);

  const fullD = useDebounced(full, 500);
  const preview = useQuery({ queryKey: ["preview", fullD], queryFn: () => api.previewRun(fullD), enabled: step === 2, retry: false });
  const launch = useMutation({ mutationFn: () => api.createRun(full), onSuccess: (r) => nav(`/runs/${r.id}`) });

  const steps = ["What to optimize", "Shapes & correctness", "How to run"];
  const variants = specCheck.data?.variants ?? existing?.variants ?? [];

  return (
    <div className="mx-auto max-w-6xl space-y-4">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-lg font-semibold">New optimization</h1>
          <p className="text-sm text-zinc-500">Most of the time the op name is enough; X-Forge finds the kernel and its reference.</p>
        </div>
        {fromId && <Badge>re-run of {fromRun.data?.name ?? fromId}</Badge>}
      </div>

      <ol className="flex gap-2">
        {steps.map((s, i) => (
          <li key={s} className="flex-1">
            <button
              onClick={() => setStep(i)}
              className={`flex w-full items-center gap-2 rounded-md px-3 py-2 text-left text-sm ring-1 ${
                i === step ? "bg-indigo-600 text-white ring-indigo-600" : i < step ? "bg-white text-indigo-700 ring-indigo-200" : "bg-white text-zinc-500 ring-zinc-200"
              }`}
            >
              <span className={`flex h-5 w-5 items-center justify-center rounded-full text-[11px] font-semibold ${i === step ? "bg-white/20" : "bg-zinc-100"}`}>
                {i < step ? <Check className="h-3 w-3" /> : i + 1}
              </span>
              {s}
            </button>
          </li>
        ))}
      </ol>

      {step === 0 && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <ModeCard icon={<Search />} active={mode === "name"} onClick={() => setMode("name")} title="By name in a repo" sub="You know the op, e.g. rms_norm. X-Forge locates source and reference." />
            <ModeCard icon={<LayoutTemplate />} active={mode === "template"} onClick={() => setMode("template")} title="From a template" sub="Fill in dims, dtype, epilogue… and get a kernel + spec." />
            <ModeCard icon={<Boxes />} active={mode === "existing"} onClick={() => setMode("existing")} title="Existing kernel" sub="Anything in the catalog: its file and spec are reused." />
            <ModeCard icon={<Code2 />} active={mode === "code"} onClick={() => setMode("code")} title="Custom code" sub="Paste a Model / get_inputs / get_init_inputs module." />
          </div>

          {mode === "name" && (
            <Card title="Kernel by name">
              <div className="grid gap-4 p-4 md:grid-cols-2">
                <Field label="Op or symbol name" hint="As it appears in the repo: a function, a torch op, or a file stem.">
                  <Input list="kernel-names" value={job.kernel_name ?? ""} onChange={(e) => patch({ kernel_name: e.target.value.trim() })} placeholder="rms_norm" autoFocus />
                  <datalist id="kernel-names">{kernels.data?.map((k) => <option key={k.name} value={k.name} />)}</datalist>
                </Field>
                <Field label="Search in" hint={repoNames.length ? "Kernel repositories from Settings." : "No kernel repositories configured — add them in Settings."}>
                  <div className="flex flex-wrap gap-2 pt-1">
                    {repoNames.map((r) => (
                      <Toggle
                        key={r}
                        label={<span title={system.data?.kernel_repos[r]}>{r}</span>}
                        checked={!!job.kernel_repos?.includes(r)}
                        onChange={(on) => patch({ kernel_repos: on ? [...(job.kernel_repos ?? []), r] : (job.kernel_repos ?? []).filter((x) => x !== r) })}
                      />
                    ))}
                  </div>
                </Field>
              </div>
            </Card>
          )}

          {mode === "template" && (
            <div className="grid gap-4 lg:grid-cols-3">
              <Card title="Template">
                <div className="space-y-3 p-4">
                  <Select value={tplName} onChange={(e) => setTplName(e.target.value)} options={[{ value: "", label: "Pick a template…" }, ...(templates.data ?? []).filter((t) => !t.error).map((t) => ({ value: t.name, label: `${t.name}${t.dsl ? ` (${t.dsl})` : ""}` }))]} />
                  {tpl.data?.description && <p className="text-xs text-zinc-500">{tpl.data.description}</p>}
                  {tpl.data?.params.map((p) => (
                    <ParamInput key={p.name} p={p} value={tplParams[p.name]} onChange={(v) => setTplParams((c) => ({ ...c, [p.name]: coerce(p, v) }))} />
                  ))}
                  <ErrorBox error={rendered.error} />
                  {rendered.data?.spec_check && !rendered.data.spec_check.ok && <ErrorBox error={`Rendered spec: ${rendered.data.spec_check.errors.join("; ")}`} />}
                </div>
              </Card>
              <Card title={<span>Rendered kernel {rendered.isFetching && <Spinner />}</span>} className="lg:col-span-2">
                <div className="p-2">
                  {tplName ? <CodeEditor value={kernelCode} onChange={setKernelCode} language={languageFor(job.kernel_filename)} height={520} /> : <p className="p-6 text-sm text-zinc-400">Pick a template to see its kernel. Edits here are kept for this run only.</p>}
                </div>
              </Card>
            </div>
          )}

          {mode === "existing" && (
            <Card title="Kernel from the catalog">
              <div className="space-y-3 p-4">
                <Select
                  value={existing?.name ?? ""}
                  onChange={(e) => {
                    const row = kernels.data?.find((k) => k.name === e.target.value);
                    if (row) pickExisting(row);
                  }}
                  options={[{ value: "", label: "Pick a kernel…" }, ...(kernels.data ?? []).filter((k) => k.kernel_file || k.spec_file).map((k) => ({ value: k.name, label: `${k.name}${k.dsl ? ` (${k.dsl})` : ""}` }))]}
                />
                {existing && (
                  <dl className="grid grid-cols-[8rem_1fr] gap-y-1 text-xs">
                    <dt className="text-zinc-500">Kernel</dt>
                    <dd className="font-mono">{existing.kernel_file ?? "— (spec only)"}</dd>
                    <dt className="text-zinc-500">Reference</dt>
                    <dd className="font-mono">{existing.reference_file ?? "—"}</dd>
                    <dt className="text-zinc-500">Spec</dt>
                    <dd className="font-mono">{existing.spec_file ?? "—"}</dd>
                  </dl>
                )}
              </div>
            </Card>
          )}

          {mode === "code" && (
            <div className="grid gap-4 lg:grid-cols-2">
              <Card title="Kernel (KernelBench format)">
                <div className="space-y-3 p-2">
                  <div className="grid grid-cols-2 gap-3 px-2 pt-2">
                    <Field label="Name">
                      <Input value={job.kernel_name ?? ""} onChange={(e) => patch({ kernel_name: e.target.value.trim() })} placeholder="my_kernel" />
                    </Field>
                    <Field label="Language">
                      <Select value={job.dsl} onChange={(e) => patch({ dsl: e.target.value })} options={[...dslsFor(job.device).map((d) => ({ value: d.value, label: d.label })), { value: "pytorch", label: "PyTorch" }]} />
                    </Field>
                  </div>
                  <CodeEditor value={kernelCode} onChange={setKernelCode} language={job.dsl === "sycl" || job.dsl === "cuda" ? "cpp" : "python"} height={460} />
                </div>
              </Card>
              <Card title="Reference (optional)">
                <div className="p-2">
                  <p className="px-2 pb-2 text-xs text-zinc-500">A PyTorch module with the same interface. Without one, the kernel itself is the baseline.</p>
                  <CodeEditor value={referenceCode} onChange={setReferenceCode} language="python" height={500} />
                </div>
              </Card>
            </div>
          )}
        </div>
      )}

      {step === 1 && (
        <div className="grid gap-4 lg:grid-cols-3">
          <Card
            title="Spec YAML"
            className="lg:col-span-2"
            actions={
              !specYaml.trim() && (
                <Button variant="ghost" onClick={() => setSpecYaml(SPEC_SKELETON)}>
                  <FileCode className="h-3.5 w-3.5" /> Start from a skeleton
                </Button>
              )
            }
          >
            <div className="p-2">
              <CodeEditor value={specYaml} onChange={setSpecYaml} language="yaml" height={520} />
            </div>
          </Card>
          <Card title="Check">
            <div className="space-y-3 p-4 text-sm">
              {!specYaml.trim() ? (
                <p className="text-zinc-500">
                  {mode === "name" ? "Optional: without a spec X-Forge derives shapes from the located kernel's test harness." : "No spec: X-Forge uses get_inputs() for shapes."}
                </p>
              ) : specCheck.isFetching && !specCheck.data ? (
                <Spinner />
              ) : (
                <SpecStatus check={specCheck.data} error={specCheck.error} />
              )}
              {specYaml && specYaml === specLoaded && <p className="text-xs text-zinc-400">Unchanged from the file on disk; edit to send a copy with this run.</p>}
            </div>
          </Card>
        </div>
      )}

      {step === 2 && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title="Optimization">
            <div className="grid grid-cols-2 gap-4 p-4">
              <Field label="Kernel name">
                <Input value={job.kernel_name ?? ""} onChange={(e) => patch({ kernel_name: e.target.value.trim() })} />
              </Field>
              <Field label="Engine" hint="dspy needs an input kernel.">
                <Segmented value={job.engine ?? "claude"} onChange={(v) => patch({ engine: v })} options={[{ value: "claude", label: "claude" }, { value: "dspy", label: "dspy", disabled: mode === "name" }]} />
              </Field>
              <Field label="Runs on" hint={curTarget?.device ? `Set by target ${job.target}.` : DEVICE_KINDS.find((d) => d.value === kindOf(job.device))?.hint}>
                <Select
                  value={kindOf(job.device)}
                  disabled={!!curTarget?.device}
                  onChange={(e) => patch({ device: e.target.value, dsl: defaultDsl(e.target.value, job.dsl ?? "sycl") })}
                  options={DEVICE_KINDS.map((d) => ({ value: d.value, label: d.label }))}
                />
              </Field>
              <Field label="Kernel language" hint={isHost(job.device) ? "C++ runs on the CPU as a torch extension; SYCL can target the CPU too." : undefined}>
                <Select value={job.dsl} onChange={(e) => patch({ dsl: e.target.value })} options={dslsFor(job.device).map((d) => ({ value: d.value, label: d.label }))} />
              </Field>
              <Field label="Max trials">
                <Input type="number" min={1} value={job.max_trials ?? ""} onChange={(e) => patch({ max_trials: e.target.value ? Number(e.target.value) : null })} />
              </Field>
              <Field label="Variant" hint={variants.length ? undefined : "The spec's default_variant."}>
                <Select value={job.variant ?? ""} onChange={(e) => patch({ variant: e.target.value || null })} options={[{ value: "", label: "default" }, ...variants]} />
              </Field>
              <Field label="Profiling">
                <Segmented
                  value={job.unitrace === null || job.unitrace === undefined ? "auto" : job.unitrace ? "on" : "off"}
                  onChange={(v) => patch({ unitrace: v === "auto" ? null : v === "on" })}
                  options={[{ value: "auto", label: "default" }, { value: "on", label: isHost(job.device) ? "perf" : "unitrace" }, { value: "off", label: "off" }]}
                />
              </Field>
              <Field label="Lessons">
                <Toggle checked={!!job.use_lessons} onChange={(v) => patch({ use_lessons: v })} label="use the shared lessons" />
              </Field>
              <Field label="Hints" hint="Your guidance for this run, passed to X-Forge as a lessons file." className="col-span-2">
                <Textarea rows={4} value={job.hints ?? ""} onChange={(e) => patch({ hints: e.target.value })} placeholder="e.g. keep the reduction in registers; the hidden size is always a multiple of 256" />
              </Field>
            </div>
          </Card>
          <div className="space-y-4">
            <Card title="Where">
              <div className="space-y-4 p-4">
                <Field label="Target" hint="Defined in Settings.">
                  <Select value={job.target ?? ""} onChange={(e) => {
                    const t = system.data?.targets[e.target.value];
                    const device = t?.device || (system.data?.defaults.device ?? "xpu");
                    patch({ target: e.target.value, device, dsl: defaultDsl(device, job.dsl ?? "sycl"), device_index: t?.devices[0] ?? null, slurm: {} });
                  }} options={Object.keys(system.data?.targets ?? {})} />
                </Field>
                {curTarget?.scheduler === "slurm" ? (
                  <div className="grid grid-cols-3 gap-3">
                    <Field label="Partition">
                      <Select value={job.slurm?.partition ?? ""} onChange={(e) => patch({ slurm: { ...job.slurm, partition: e.target.value || undefined } })} options={[{ value: "", label: "default" }, ...(system.data?.partitions ?? [])]} />
                    </Field>
                    <Field label="Time limit">
                      <Input value={job.slurm?.time ?? ""} placeholder="default" onChange={(e) => patch({ slurm: { ...job.slurm, time: e.target.value || undefined } })} />
                    </Field>
                    <Field label="Exclusive">
                      <Toggle checked={job.slurm?.exclusive ?? true} onChange={(v) => patch({ slurm: { ...job.slurm, exclusive: v } })} label="node" />
                    </Field>
                  </div>
                ) : isHost(job.device) ? (
                  <p className="text-xs text-zinc-500">Runs on this machine's CPUs, {curTarget?.pin ? <>pinned with <code>{curTarget.pin}</code></> : "not pinned (any core)"}. One CPU run at a time per machine; others wait.</p>
                ) : (
                  <Field label="XPU card" hint="A per-card lock queues this run behind any other local run on the same card.">
                    <Select value={String(job.device_index ?? 0)} onChange={(e) => patch({ device_index: Number(e.target.value) })} options={(curTarget?.devices ?? [0]).map((d) => ({ value: String(d), label: `card ${d}` }))} />
                  </Field>
                )}
              </div>
            </Card>
            <Card title="Launch script">
              <div className="p-2">
                {preview.data?.errors.length ? <ErrorBox error={preview.data.errors.join("\n")} /> : null}
                <ErrorBox error={preview.error} />
                {preview.data ? <CodeEditor value={preview.data.script} language="shell" height={280} readOnly /> : <Spinner />}
              </div>
            </Card>
          </div>
        </div>
      )}

      <ErrorBox error={launch.error} />
      <div className="flex justify-between">
        <Button variant="ghost" disabled={step === 0} onClick={() => setStep(step - 1)}>
          Back
        </Button>
        {step < 2 ? (
          <Button variant="primary" onClick={() => setStep(step + 1)}>
            Next
          </Button>
        ) : (
          <Button variant="primary" loading={launch.isPending} disabled={!!preview.data?.errors.length || !job.kernel_name} onClick={() => launch.mutate()}>
            <Rocket className="h-4 w-4" /> Launch
          </Button>
        )}
      </div>
    </div>
  );
}

function ModeCard({ icon, title, sub, active, onClick }: { icon: ReactNode; title: string; sub: string; active: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className={`rounded-lg p-4 text-left ring-1 transition ${active ? "bg-indigo-50 ring-2 ring-indigo-500" : "bg-white ring-zinc-200 hover:ring-zinc-300"}`}
    >
      <div className={`mb-2 h-5 w-5 ${active ? "text-indigo-600" : "text-zinc-400"}`}>{icon}</div>
      <div className="text-sm font-medium">{title}</div>
      <div className="mt-1 text-xs text-zinc-500">{sub}</div>
    </button>
  );
}

function ParamInput({ p, value, onChange }: { p: TemplateParam; value: unknown; onChange: (v: unknown) => void }) {
  const label = (
    <span>
      {p.name} <span className="font-normal text-zinc-400">{p.type}</span>
    </span>
  );
  if (p.type === "bool") return <Toggle checked={!!value} onChange={onChange} label={label} />;
  if (p.type === "choice")
    return (
      <Field label={label} hint={p.help}>
        <Select value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} options={p.choices ?? []} />
      </Field>
    );
  return (
    <Field label={label} hint={p.help}>
      <Input type={p.type === "str" ? "text" : "number"} step={p.type === "float" ? "any" : undefined} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />
    </Field>
  );
}

export function SpecStatus({ check, error }: { check?: SpecCheck; error?: unknown }) {
  if (error) return <ErrorBox error={error} />;
  if (!check) return null;
  return (
    <div className="space-y-2">
      <div className={`font-medium ${check.ok ? "text-emerald-700" : "text-rose-700"}`}>{check.ok ? "Valid spec" : "Invalid spec"}</div>
      {check.errors.map((e) => (
        <div key={e} className="rounded bg-rose-50 px-2 py-1 font-mono text-xs text-rose-800">
          {e}
        </div>
      ))}
      {check.warnings.map((w) => (
        <div key={w} className="rounded bg-amber-50 px-2 py-1 font-mono text-xs text-amber-800">
          {w}
        </div>
      ))}
      {check.ok && (
        <dl className="grid grid-cols-[5rem_1fr] gap-y-1 text-xs">
          <dt className="text-zinc-500">Inputs</dt>
          <dd className="font-mono">{check.inputs.join(", ") || "—"}</dd>
          <dt className="text-zinc-500">Dims</dt>
          <dd className="font-mono">{check.dims.join(", ") || "—"}</dd>
          <dt className="text-zinc-500">Variants</dt>
          <dd className="flex flex-wrap gap-1">
            {check.variants.map((v) => (
              <Badge key={v}>{v}</Badge>
            ))}
          </dd>
        </dl>
      )}
    </div>
  );
}
