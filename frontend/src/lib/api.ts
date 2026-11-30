// Types mirror the JSON the FastAPI backend returns (xe_forge_ui/runs.py, catalog.py, ...).

export type Status = "queued" | "running" | "finished" | "failed" | "cancelled" | "stopped" | "timeout";
export type Outcome = "win" | "parity" | "regression" | "incorrect" | "failed" | "pending";

export interface Best {
  kernel: string;
  trial: string;
  speedup: number | null;
  baseline_us: number | null;
  best_us: number | null;
  outcome: Outcome | null;
  run_id?: string;
  workspace?: string;
}

export interface RunSummary {
  id: string;
  kind: "kernel" | "e2e";
  workload?: "text" | "vision" | "action";
  review?: "acceptable" | "not acceptable" | null; // vision: a person's verdict on the outputs
  framework: string | null;
  target: string | null;
  attempt: number | null;
  n_attempts: number;
  can_continue: boolean;
  path: string;
  rel: string;
  name: string;
  dsl: string | null;
  device: string | null;
  engine: string | null;
  variant: string | null;
  launcher: "local" | "slurm" | null;
  handle: { pid?: number; job_id?: string };
  status: Status;
  problem?: string | null; // why a run that exited cleanly is failed anyway
  created: number;
  updated: number;
  duration_ms: number | null;
  num_turns: number | null;
  best: Best | null;
  n_trials: number;
  n_pass: number;
  kernels: string[];
  ui_launched: boolean;
}

export interface Trial {
  id: string;
  parent: string | null;
  file: string | null;
  strategy: string;
  correctness: string | null;
  validation: string | null;
  speedup: number | null;
  baseline_us: number | null;
  time_us: number | null;
  status: string | null;
  verdict: string | null;
  outcome: Outcome;
}

export interface KernelTree {
  id: string;
  workspace: string;
  kernel: string;
  baseline_type: string | null;
  baseline_file: string | null;
  baseline_us: number | null;
  best_trial: string | null;
  best_speedup: number | null;
  best_us: number | null;
  best_outcome: Outcome | null;
  n_trials: number;
  n_pass: number;
  trials: Trial[];
}

export interface FileEntry {
  path: string;
  name?: string;
  size: number;
}

export interface StepRow {
  id: string;
  label: string;
  status: "pending" | "running" | "done" | "failed" | "stopped";
  detail: string;
  log: string | null;
}

export interface E2EKernel {
  name: string;
  key: string;
  phase: "kernels" | "fusions";
  repo: string | null;
  dsl: string | null;
  enabled: boolean;
  reason: string | null;
  priority: number | null;
  variant: string | null;
  workspace: string | null;
  state: "skipped" | "pending" | "not run" | "running" | "finished" | "interrupted" | "error" | "turn limit";
  speedup: number | null;
  n_trials: number;
  tree_id: string | null;
  session: string | null;
  outcome: string | null;
  patches?: string[];
  mergeable?: boolean | null;
  // run-relative paths, for the session picker and /api/runs/{id}/file
  session_path?: string | null;
  log_path?: string | null;
  exit_code?: number | null;
  seconds?: number | null;
  message?: string | null; // the agent's last words: why it stopped
  cost_usd?: number | null;
}

export interface KernelView {
  workspace: string;
  started: number | null;
  elapsed_s: number | null;
  exit_code: number | null;
  result: { text: string | null; cost_usd: number | null; turns: number | null } | null;
  shapes: { default: string | null; shapes: { name: string; weight: number | null; dtype: string | null; rtol: number | null; atol: number | null; dims: Record<string, number>; n_dims: number }[] };
  profiles: { name: string; path: string; text: string; truncated: boolean; updated: number }[];
  baseline: { name: string; path: string; bytes: number; updated: number }[];
  progress: { items: { kind: "said" | "tool" | "done" | "stopped"; tool?: string; text: string }[]; total: number; turns: number };
  session_path: string | null;
  unitrace: TrialProfile[]; // every trial's profiles: unitrace on a GPU, perf on a CPU
  inmodel: Record<string, InModelResult>; // trial id -> built into the engine and timed there (CPU)
  card: Card | null;
}

export interface InModelResult {
  ok: boolean;
  verdict: string; // MEASURED, INDISTINGUISHABLE, SAME_SOURCE, BUILD_FAILED, NUMERIC_FAILED, OUTPUT_FAILED
  label: string;
  why?: string | null;
  log?: string | null;
  variants: Record<string, { baseline_us: number | null; trial_us: number | null; speedup: number | null; low: number | null; high: number | null; verdict: string }>;
  rounds?: number | null;
  iters?: number | null;
  warmup?: number | null;
}

export interface PerfStat {
  counters: Record<string, number>;
  metrics: Record<string, { value: number; unit: string; event: string }>; // perf's derived metrics, by perf's name
  unmeasured: Record<string, string>;
  window: { iterations?: number; window_s?: number; threads?: number } | null;
  ipc: number | null;
  cache_miss_rate: number | null;
  branch_miss_rate: number | null;
}

export interface Card {
  name: string | null;
  bandwidth_gbs: number;
  matmul_tflops: Record<string, number>;
  source: string;
  // a CPU's calibration: what its roofs were measured on
  host?: { threads: number | null; cpus: string | null; cpu_count: number | null; sockets: number | null; numa_nodes: number | null; llc_bytes: number | null; memory_policy: string | null; bandwidth_gbs_one_writer: number | null; bandwidth_dtype: string | null; not_requested: string[] };
}

export interface TrialProfile {
  trial: string;
  speedup: number | null;
  correctness: string | null;
  us: number | null;
  baseline_us: number[] | number | null;
  groups: string[];
  verdict?: string | null;
  perf?: PerfStat; // "perf stat", on a CPU
  hot?: { overhead: number | null; dso: string | null; symbol: string | null }[]; // "perf record"
  us_per_launch?: number;
  dram_read_gbs?: number;
  dram_write_gbs?: number;
  counters: Record<string, number>;
  stalls: Record<string, number>;
  active_events?: number;
  spill_bytes?: number;
  grf?: number;
}

export interface RooflinePoint {
  workload_id: string;
  name: string;
  family: string | null;
  size: string | null;
  dtype: string | null;
  calls: number;
  us_per_call: number;
  share: number | null;
  bytes: number;
  flops: number;
  intensity: number | null;
  gbs: number;
  tflops: number;
  eff: number | null;
  chosen: boolean;
  kernel: string | null;
  reason: string | null;
  // where the optimized kernel lands: same intensity, the kernel's best correct speedup applied
  speedup?: number;
  opt_us_per_call?: number;
  opt_gbs?: number;
  opt_tflops?: number;
}

export interface RooflineModel {
  card: Card | null;
  points: RooflinePoint[];
  uncosted_ops: number;
  uncosted_share: number;
  total_device_us: number | null;
  // X-Forge's own model roofline (analysis.json): the first line of SUMMARY.md
  xforge: { us: number; of: string; attributed_us: number; bound_us: number; bounded_share: number; eff: number } | null;
}

export interface SessionRef {
  path: string;
  label: string;
  step: string | null;
}

export interface E2EInfo {
  steps: StepRow[];
  kernels: E2EKernel[];
  sessions: SessionRef[];
  active_log: string | null;
  summary_md: string | null;
  fuse_summary_md: string | null;
  prove_md: string | null;
  // the winning patches proved in the model (SUMMARY.md's "## In model")
  in_model: InModel | null;
  patches: PatchRound[]; // framework patches the capture asked for (patch-N/)
  review: Review | null; // vision: a person's verdict on what it generated
  awaiting_review: boolean;
}

export interface Attempt {
  n: number;
  created: number;
  target: string;
  mode: string;
  redo?: string[];
  only?: string[] | null;
  notes?: string[];
  marked?: string[];
}

export interface RunDetail extends RunSummary {
  trees: KernelTree[];
  job: { spec: JobSpec; launcher: string; handle: object; error?: string; paths: object } | null;
  has_session: boolean;
  has_stdout: boolean;
  script_path: string | null;
  metrics_library: string | null;
  attempts: Attempt[];
  sessions: SessionRef[];
  artifacts: FileEntry[];
  inputs: FileEntry[];
  e2e: E2EInfo | null;
}

export interface ResumePlan {
  mode: string;
  redo: string[];
  only: string[] | null;
  notes: string[];
}

export interface PreflightCheck {
  name: string;
  ok: boolean;
  detail: string;
  level: "error" | "warn" | "info";
  show?: boolean;
  build_ok?: boolean;
  missing_tools?: string[];
  install_dir?: string;
}

export interface FrameworkStatus {
  key: string;
  label: string;
  state: "installed" | "install" | "setup" | "blocked" | "missing"; // setup: built by X-Forge's agent on first run
  needs: string[];
  built_from_source: boolean;
  workloads?: ("text" | "vision" | "action")[];
  devices?: ("xpu" | "cpu" | "cuda")[]; // what the environment installed here runs on
  source?: string | null; // URL@REF X-Forge's setup agent builds it from
  build?: { version: string | null; commit: string | null; torch: string | null; ref: string | null } | null;
  python: string | null;
  repos: string[];
}

export interface HfModel {
  id: string;
  downloads: number | null;
  likes: number | null;
  pipeline_tag: string | null;
  gated: boolean;
  last_modified: string | null;
}

export interface SessionEvent {
  kind: "init" | "task" | "info" | "text" | "tool" | "result" | "done" | "raw";
  text: string;
  tool?: string;
  id?: string;
  error?: boolean;
  duration_ms?: number;
  num_turns?: number;
  parent?: string; // a helper agent's entry: the id of the Task/Agent call that started it
  agent?: string; // on a Task/Agent call: the helper agent it dispatched (tool-runner, code-explorer, ...)
}

export interface KernelRow {
  name: string;
  sources: string[];
  dsl: string | null;
  kernel_file: string | null;
  reference_file: string | null;
  spec_file: string | null;
  repo: string | null;
  repo_name?: string | null;
  variants: string[];
  runs: number;
  best: Best | null;
  last_run: { id: string; status: Status; updated: number } | null;
  enabled?: boolean;
}

export interface System {
  xe_forge_root: string;
  xe_forge_root_ok: boolean;
  xe_forge_root_detail?: string; // why it is not usable: "predates X-Forge", no src/x_forge/cli.py
  python: string;
  python_ok: boolean;
  slurm: boolean;
  partitions: string[];
  kernel_repos: Record<string, string>;
  local_devices: number[];
  kernel_repos_dir: string;
  runs_dir: string;
  targets: Record<string, Target>;
  frameworks: Record<string, Framework>;
  framework_status: FrameworkStatus[];
  defaults: Defaults;
  user: string;
  forge?: { flags: Record<string, boolean>; dtypes: string[]; action_prompt?: string | null; vision_prompt?: string | null };
}

export interface JobSpec {
  kernel_name: string;
  kind: "kernel" | "e2e";
  target: string | null;
  model: string;
  framework: string | null;
  batch: number | null;
  input_len: number | null;
  output_len: number | null;
  prompt_file: string | null;
  top: number | null;
  min_gain: number | null;
  name_coverage: number | null;
  calibration: string | null;
  kernel_repos_dir: string | null;
  agent_max_turns: number | null;
  fuse: boolean | null;
  fuse_top: number | null;
  prove: boolean | null;
  prove_repeat: number | null;
  stack_check: boolean | null;
  review: boolean | null;
  pin_repos: boolean | null;
  prompts: string | null;
  build_metrics: boolean | null;
  compiler_flags: string | null;
  mode: "name" | "template" | "existing" | "code";
  engine: "claude" | "dspy";
  dsl: string;
  device: string;
  kernel_repos: string[];
  kernel_file: string | null;
  reference_file: string | null;
  spec_file: string | null;
  kernel_code: string | null;
  kernel_filename: string | null;
  reference_code: string | null;
  spec_yaml: string | null;
  variant: string | null;
  max_trials: number | null;
  max_turns: number | null;
  unitrace: boolean | null;
  rtol: number | null;
  atol: number | null;
  target_dtype: string | null;
  precision?: string | null;
  quantization?: string | null;
  kv_cache?: string | null;
  rows?: WorkloadRow[];
  // what one measured run is: "text" (prefill + decode) or "action" (a robot policy's calls)
  workload?: "text" | "vision" | "action";
  calls?: number | null; // action: policy calls per measured run
  steps?: number | null; // action: denoising steps per call; null = the policy's own
  input_images?: string[]; // action: camera views / history frames, in the policy's order
  state?: string | null; // action: robot state, .npy or .json; null = zeros
  prompt?: string | null; // vision: the prompt; action: the instruction; null = X-Forge's default
  negative_prompt?: string | null; // vision
  height?: number | null; // vision: the generated size
  width?: number | null;
  frames?: number | null; // vision: 1 = a still image
  input_video?: string | null; // vision: the video the input image was taken from (kept for the record)
  input_video_time?: number | null;
  framework_notes?: string[]; // one --framework-note each
  framework_source?: string | null; // set by the server: X-Forge's setup agent builds the framework
  framework_venv?: string | null;
  hints: string;
  use_lessons: boolean;
  extra_args: string[];
  launcher: "local" | "slurm" | null;
  device_index: number | null;
  slurm: { partition?: string; time?: string; cpus_per_task?: number; exclusive?: boolean };
  template: { name: string; params: Record<string, unknown> } | null;
}

export interface SpecCheck {
  ok: boolean;
  errors: string[];
  warnings: string[];
  variants: string[];
  inputs: string[];
  dims: string[];
  data?: unknown;
}

export interface TemplateParam {
  name: string;
  type: "int" | "float" | "str" | "bool" | "choice";
  default?: unknown;
  choices?: string[];
  help?: string;
}

export interface TemplateInfo {
  name: string;
  description?: string;
  dsl?: string;
  tags?: string[];
  extends?: string | null;
  builtin: boolean;
  params: TemplateParam[];
  files: Record<string, string>;
  error?: string;
}

export interface TemplateFull extends TemplateInfo {
  meta: Record<string, unknown> & { params: TemplateParam[] };
  own_files: Record<string, string>;
  kernel_name?: string;
}

export interface Rendered {
  kernel_name: string;
  dsl: string | null;
  params: Record<string, unknown>;
  kernel: string | null;
  reference: string | null;
  spec: string | null;
  kernel_filename: string | null;
  hints: string;
  spec_check?: SpecCheck;
}

export interface Target {
  transport: string;
  scheduler: "none" | "slurm";
  host: string;
  device: string; // X-Forge --device for jobs here (xpu, cpu, cuda, :N); empty: the default
  pin: string; // on a CPU: the command a run starts under (numactl ...); empty: not pinned
  devices: number[];
  device_env: string;
  partition: string;
  card: string;
  time: string;
  nodes: number;
  ntasks: number;
  cpus_per_task: number;
  exclusive: boolean;
  extra_directives: string[];
  env_setup: string;
  signal_grace_s: number;
  sweep_grace_s: number;
  cancel_grace_s: number;
}

export interface Framework {
  python: string;
  reference_python: string;
  env_setup: string;
  calibration: string;
}

export interface Defaults {
  target: string;
  framework: string;
  engine: "claude" | "dspy";
  dsl: string;
  device: string;
  max_trials: number;
  batch: number;
  input_len: number;
  output_len: number;
  decode_batches: number[];
  prefill_tokens: number[];
  min_input_len: number;
  top: number;
  min_gain: number;
  name_coverage: number;
  fuse: boolean;
  fuse_top: number;
  prove: boolean;
  prove_repeat: number;
  stack_check: boolean;
  review: boolean;
  pin_repos: boolean;
  prompts: string;
  build_metrics: boolean;
  compiler_flags: string;
}

export interface Settings {
  xe_forge_root: string;
  python: string;
  runs_dir: string;
  cache_dir: string;
  scan_roots: string[];
  lessons_dir: string;
  kernel_repos_dir: string;
  kernel_repos: Record<string, string>;
  env_setup: string;
  env_file: string;
  frameworks: Record<string, Framework>;
  tools: { claude_bin: string; unitrace_bin: string; perf_bin: string; perf_enabled: boolean | null };
  // X-Forge's in-model timing on a CPU; null / empty: its defaults
  timing: { kernel_warmup: number | null; kernel_iters: number | null; kernel_rounds: number | null; kernel_profile_seconds: number | null; model_events: string };
  agent: { timeout_s: number | null; resumes: number | null; max_turns: number | null; agent_max_turns: number | null; benchmark_timeout_s: number | null; fast_model: string };
  huggingface: { endpoint: string; search_limit: number; pipeline_tag: string };
  targets: Record<string, Target>;
  defaults: Defaults;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export interface WorkloadRow {
  batch: number;
  input_len: number;
  output_len: number;
  weight: number;
}

export interface SizedRow extends WorkloadRow {
  decode_m: number;
  prefill_m: number;
  fit: "fits" | "too big" | "over context" | "unknown";
  detail: string;
  max_batch?: number;
}

export interface ModelFacts {
  model_type: string;
  layers: number | null;
  kv_heads: number | null;
  head_dim: number | null;
  context: number | null;
  dtype: string;
  weights_bytes: number | null;
  quantization: string | null;
  experts: number | null;
  experts_per_token: number | null;
  kv_bytes_per_token: number | null;
  formula: boolean;
  reason: string;
  pipeline_tag?: string | null;
  workload?: "text" | "vision" | "action";
  // a diffusion model (vision)
  kind?: "image" | "video";
  takes_image?: boolean;
  pipeline?: string | null;
  components?: Record<string, number>;
  stored_bytes?: number | null; // a diffusion model's files; weights_bytes is what it holds in bf16
}

export type PrecisionKey = "precision" | "quantization" | "kv_cache";

export interface PrecisionInfo {
  fields: Record<PrecisionKey, { value: string; checkpoint: string | null; label: string }>;
  problems: string[];
  notes: string[];
  choices: Partial<Record<"compute" | "quantization" | "kv_cache", string[]>>;
}

export interface SizingPlan {
  model: ModelFacts | null;
  error: string;
  precision?: PrecisionInfo;
  // kind "host": a CPU target, sized against the host's memory
  card: { key: string; label: string; how: string; memory_bytes: number | null; source?: string; kind?: "host" } | null;
  card_bytes: number | null;
  kv_budget_bytes: number | null;
  rows: SizedRow[];
}

async function request<T>(method: string, url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let msg = res.status === 401 ? "Not signed in. Open the link xe-forge-ui printed in its terminal." : res.statusText;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

const q = (params: Record<string, string | number | undefined | null>) => {
  const s = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null) s.set(k, String(v));
  const out = s.toString();
  return out ? `?${out}` : "";
};

export const api = {
  system: () => request<System>("GET", "/api/system"),
  xeForgeHelp: () =>
    request<{ returncode: number; stdout: string; stderr: string }>("GET", "/api/system/xe-forge-help"),
  kernels: () => request<KernelRow[]>("GET", "/api/kernels"),
  runs: (kernel?: string) => request<RunSummary[]>("GET", `/api/runs${q({ kernel })}`),
  run: (id: string) => request<RunDetail>("GET", `/api/runs/${id}`),
  session: (id: string, offset = 0, log?: string) =>
    request<{ events: SessionEvent[]; offset: number }>("GET", `/api/runs/${id}/session${q({ offset, log })}`),
  source: (id: string, kernel: string, trial?: string | null, workspace?: string) =>
    request<{ name: string; text: string }>(
      "GET",
      `/api/runs/${id}/source${q({ kernel, trial: trial ?? undefined, workspace: workspace || undefined })}`,
    ),
  roofline: (id: string) => request<RooflineModel>("GET", `/api/runs/${id}/roofline`),
  kernel: (id: string, workspace: string) => request<KernelView>("GET", `/api/runs/${id}/kernel${q({ workspace })}`),
  file: (id: string, path: string) =>
    request<{ name: string; text: string }>("GET", `/api/runs/${id}/file${q({ path })}`),
  fileUrl: (id: string, path: string) => `/api/runs/${id}/file${q({ path, download: "true" })}`,
  mediaUrl: (id: string, path: string) => `/api/runs/${id}/media${q({ path })}`,
  outputs: (id: string) => request<RunOutput[]>("GET", `/api/runs/${id}/outputs`),
  review: (id: string, verdict: string, note: string) => request<{ review: Review | null }>("POST", `/api/runs/${id}/review`, { verdict, note }),
  createRun: (job: Partial<JobSpec>) => request<RunDetail>("POST", "/api/runs", job),
  previewRun: (job: Partial<JobSpec>) =>
    request<{ errors: string[]; script: string }>("POST", "/api/runs/preview", job),
  cancelRun: (id: string) => request<RunDetail>("POST", `/api/runs/${id}/cancel`),
  sizing: (body: Record<string, unknown>) => request<SizingPlan>("POST", "/api/sizing", body),
  preflight: (job: Partial<JobSpec>) =>
    request<{ ok: boolean; checks: PreflightCheck[] }>("POST", "/api/runs/preflight", job),
  resumePreview: (id: string, body: { from_step?: string; only?: string[]; redo_kernels?: string[] }) =>
    request<ResumePlan>("POST", `/api/runs/${id}/resume/preview`, body),
  resumeRun: (id: string, body: { from_step?: string; only?: string[]; redo_kernels?: string[] }) =>
    request<RunDetail>("POST", `/api/runs/${id}/resume`, body),
  importRuns: (path: string) => request<{ path: string; found: number }>("POST", "/api/runs/import", { path }),
  detect: () => request<{ changed: boolean; settings: Settings }>("POST", "/api/detect", {}),
  uploadPrompts: async (file: File) => {
    const res = await fetch(`/api/prompts${q({ name: file.name })}`, { method: "POST", body: file });
    if (!res.ok) throw new ApiError(res.status, (await res.json().catch(() => ({}))).detail ?? res.statusText);
    return res.json() as Promise<{ path: string; name: string; size: number }>;
  },
  hfModels: (query: string, tag?: string) => request<HfModel[]>("GET", `/api/hf/models${q(tag ? { q: query, tag } : { q: query })}`),
  uploadInput: async (file: File, kind: "image" | "state" | "video") => {
    const res = await fetch(`/api/inputs${q({ name: file.name, kind })}`, { method: "POST", body: file });
    if (!res.ok) throw new ApiError(res.status, (await res.json().catch(() => ({}))).detail ?? res.statusText);
    return res.json() as Promise<{ path: string; name: string; size: number }>;
  },
  saveRunAsTemplate: (id: string, name: string, description?: string) =>
    request<TemplateFull>("POST", `/api/runs/${id}/save-template`, { name, description }),
  validateSpec: (yaml: string) => request<SpecCheck>("POST", "/api/specs/validate", { yaml }),
  readSpec: (path: string) => request<SpecCheck & { yaml: string }>("GET", `/api/specs/read${q({ path })}`),
  readFile: (path: string) => request<{ name: string; text: string }>("GET", `/api/files/read${q({ path })}`),
  templates: () => request<TemplateInfo[]>("GET", "/api/templates"),
  template: (name: string) => request<TemplateFull>("GET", `/api/templates/${name}`),
  renderTemplate: (name: string, params: Record<string, unknown>) =>
    request<Rendered>("POST", `/api/templates/${name}/render`, { params }),
  createTemplate: (name: string, meta: object, files: Record<string, string>) =>
    request<TemplateFull>("POST", "/api/templates", { name, meta, files }),
  updateTemplate: (name: string, meta: object, files: Record<string, string>) =>
    request<TemplateFull>("PUT", `/api/templates/${name}`, { meta, files }),
  deleteTemplate: (name: string) => request<{ ok: boolean }>("DELETE", `/api/templates/${name}`),
  settings: () => request<Settings>("GET", "/api/settings"),
  saveSettings: (s: Settings) => request<Settings>("PUT", "/api/settings", s),
};

export interface TokensCheck {
  pass: boolean | null;
  worst: number | null;
  reference: string | null;
  worst_step: { block: string; layer: number; step: number; rel_err: number } | null;
  problems: string[];
  quantized: { quantization: string; gated: boolean; worst: number | null; error: string | null } | null;
}

export interface InModel {
  state: "ok" | "fail" | "not run";
  text: string;
  us_a: number | null;
  us_b: number | null;
  speedup: number | null;
  no_difference: boolean;
  tokens_b: TokensCheck | null;
  tokens_a: TokensCheck | null;
}

export interface RunOutput {
  path: string; // relative to the run
  name: string;
  kind: "image" | "video" | "audio" | "array";
  group: string; // input, capture, arm-A, arm-B, result-<kernel>, run
  label: string;
  order: number;
  bytes: number;
}

export interface QualityStage {
  stage: string; // prompt, step1, step1_image, latent, image, actions
  role: string; // gate, guard, report (or "..., promoted to gate")
  metric: "rel" | "psnr";
  verdict: "identical" | "pass" | "warn" | "inconclusive" | "fail";
  why: string;
  ab_worst?: number | null;
  reference: boolean; // judged against a float32 reference
}

export interface PatchRound {
  name: string;
  unsupported: string | null; // model, op, precision
  what: string | null;
  reason: string | null;
  where: string[]; // where the capture found the gap (files, functions)
  built: boolean;
  stacked: boolean; // passed its check
  quality: string | null;
  stages: QualityStage[];
  log: string | null;
}

export interface Review {
  verdict: "acceptable" | "not acceptable";
  note: string;
  by: string;
  at: number;
}
