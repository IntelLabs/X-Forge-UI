import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy, GitBranchPlus, Plus, Rocket, Save, Trash2, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { CodeEditor } from "../components/CodeEditor";
import { Badge, Button, Card, DslBadge, Empty, ErrorBox, Field, Input, Select, Spinner, Tabs } from "../components/ui";
import { api, type TemplateFull, type TemplateParam } from "../lib/api";
import { languageFor } from "../lib/format";
import { SpecStatus } from "./NewRun";

const PARAM_TYPES: TemplateParam["type"][] = ["int", "float", "str", "bool", "choice"];

const NEW_KERNEL = `import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x):
        return x


def get_inputs():
    return [torch.randn({{ M }}, {{ N }}, dtype=torch.{{ dtype }})]


def get_init_inputs():
    return []
`;

/** Block names defined in a Jinja file, so an extending child starts with stubs to fill. */
function blocksOf(text: string): string[] {
  return [...text.matchAll(/{%-?\s*block\s+(\w+)/g)].map((m) => m[1]);
}

function jinjaLanguage(fname: string) {
  return languageFor(fname.replace(/\.j2$/, ""));
}

export function Templates() {
  const { name } = useParams();
  const nav = useNavigate();
  const qc = useQueryClient();
  const list = useQuery({ queryKey: ["templates"], queryFn: api.templates });

  const create = useMutation({
    mutationFn: (a: { name: string; meta: object; files: Record<string, string> }) => api.createTemplate(a.name, a.meta, a.files),
    onSuccess: (t) => {
      qc.invalidateQueries({ queryKey: ["templates"] });
      nav(`/templates/${t.name}`);
    },
  });

  const newBlank = () => {
    const n = prompt("New template name (lowercase, digits, - _ .)");
    if (!n) return;
    create.mutate({
      name: n,
      meta: {
        description: "",
        dsl: "pytorch",
        tags: [],
        params: [
          { name: "M", type: "int", default: 4096 },
          { name: "N", type: "int", default: 4096 },
          { name: "dtype", type: "choice", default: "bfloat16", choices: ["bfloat16", "float16", "float32"] },
        ],
      },
      files: { "kernel.py.j2": NEW_KERNEL },
    });
  };

  return (
    <div className="space-y-4">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-lg font-semibold">Templates</h1>
          <p className="text-sm text-zinc-500">
            Parameterised kernel + spec + hints, rendered into plain files at launch. Extend one to add an epilogue, params or guidance without copying it.
          </p>
        </div>
        <Button variant="primary" onClick={newBlank} loading={create.isPending}>
          <Plus className="h-4 w-4" /> New template
        </Button>
      </div>
      <ErrorBox error={list.error ?? create.error} />
      <div className="grid gap-4 lg:grid-cols-4">
        <Card className="lg:col-span-1">
          {list.isLoading ? (
            <Spinner />
          ) : (
            <ul className="divide-y divide-zinc-100">
              {list.data?.map((t) => (
                <li key={t.name}>
                  <Link to={`/templates/${t.name}`} className={`block px-3 py-2 ${t.name === name ? "bg-indigo-50" : "hover:bg-zinc-50"}`}>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-medium">{t.name}</span>
                      <DslBadge dsl={t.dsl} />
                      {t.builtin && <Badge className="bg-zinc-50 text-zinc-500 ring-zinc-200">built-in</Badge>}
                    </div>
                    {t.extends && <div className="text-[11px] text-zinc-400">extends {t.extends}</div>}
                    {t.error && <div className="text-[11px] text-rose-600">{t.error}</div>}
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Card>
        <div className="lg:col-span-3">{name ? <TemplateEditor key={name} name={name} /> : <Card><Empty>Pick a template, or create one.</Empty></Card>}</div>
      </div>
    </div>
  );
}

type Tab = "files" | "params" | "preview";

function TemplateEditor({ name }: { name: string }) {
  const nav = useNavigate();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["template", name], queryFn: () => api.template(name) });
  const [meta, setMeta] = useState<TemplateFull["meta"] | null>(null);
  const [files, setFiles] = useState<Record<string, string>>({});
  const [file, setFile] = useState<string>("");
  const [tab, setTab] = useState<Tab>("files");

  useEffect(() => {
    if (!q.data) return;
    setMeta(q.data.meta);
    setFiles(q.data.own_files);
    setFile((f) => (f && f in q.data.own_files ? f : Object.keys(q.data.own_files)[0] ?? ""));
  }, [q.data]);

  const dirty = useMemo(() => !!q.data && (JSON.stringify(meta) !== JSON.stringify(q.data.meta) || JSON.stringify(files) !== JSON.stringify(q.data.own_files)), [q.data, meta, files]);
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["templates"] });
    qc.invalidateQueries({ queryKey: ["template"] });
    qc.invalidateQueries({ queryKey: ["tpl-render"] });
  };

  const save = useMutation({ mutationFn: () => api.updateTemplate(name, meta!, files), onSuccess: refresh });
  const create = useMutation({
    mutationFn: (a: { name: string; meta: object; files: Record<string, string> }) => api.createTemplate(a.name, a.meta, a.files),
    onSuccess: (t) => {
      refresh();
      nav(`/templates/${t.name}`);
    },
  });
  const del = useMutation({
    mutationFn: () => api.deleteTemplate(name),
    onSuccess: () => {
      refresh();
      nav("/templates");
    },
  });

  if (q.isLoading || !meta) return <Spinner />;
  if (q.error || !q.data) return <ErrorBox error={q.error} />;
  const t = q.data;
  const ro = t.builtin;

  const duplicate = () => {
    const n = prompt("Name of the copy", `${name}-copy`);
    if (n) create.mutate({ name: n, meta: { ...meta, name: n }, files });
  };
  const extend = () => {
    const n = prompt(`Name of the template extending ${name}`, `${name}-ext`);
    if (!n) return;
    // One child file per inherited Jinja file, extending it with empty stubs for its blocks.
    const child: Record<string, string> = {};
    for (const [role, path] of Object.entries(t.files)) {
      if (role === "hints" || !path.endsWith(".j2")) continue;
      const fname = path.split("/").pop()!;
      const src = path.startsWith(`${name}/`) ? t.own_files[fname] ?? "" : "";
      const stubs = blocksOf(src).map((b) => `{% block ${b} %}\n{{ super() }}\n{% endblock %}`);
      child[fname] = [`{% extends "${path}" %}`, ...stubs].join("\n") + "\n";
    }
    create.mutate({ name: n, meta: { name: n, description: `Extends ${name}.`, dsl: meta.dsl, tags: meta.tags ?? [], extends: name, params: [] }, files: child });
  };

  return (
    <Card
      title={
        <span className="flex items-center gap-2">
          {name}
          {t.extends && (
            <Link to={`/templates/${t.extends}`} className="text-xs font-normal text-indigo-600 hover:underline">
              extends {t.extends}
            </Link>
          )}
          {ro && <Badge className="bg-zinc-50 text-zinc-500 ring-zinc-200">built-in · read-only</Badge>}
        </span>
      }
      actions={
        <div className="flex gap-1.5">
          <Button variant="primary" onClick={() => nav(`/new?template=${name}`)} disabled={dirty} title={dirty ? "Save first" : undefined}>
            <Rocket className="h-3.5 w-3.5" /> Use
          </Button>
          <Button onClick={extend} title="Create a child template that inherits this one">
            <GitBranchPlus className="h-3.5 w-3.5" /> Extend
          </Button>
          <Button onClick={duplicate}>
            <Copy className="h-3.5 w-3.5" /> Duplicate
          </Button>
          {!ro && (
            <>
              <Button variant="primary" disabled={!dirty} loading={save.isPending} onClick={() => save.mutate()}>
                <Save className="h-3.5 w-3.5" /> Save
              </Button>
              <Button variant="danger" loading={del.isPending} onClick={() => confirm(`Delete template ${name}?`) && del.mutate()}>
                <Trash2 className="h-3.5 w-3.5" />
              </Button>
            </>
          )}
        </div>
      }
    >
      <div className="space-y-3 p-3">
        <ErrorBox error={save.error ?? create.error ?? del.error} />
        <div className="grid grid-cols-4 gap-3">
          <Field label="Description" className="col-span-2">
            <Input disabled={ro} value={String(meta.description ?? "")} onChange={(e) => setMeta({ ...meta, description: e.target.value })} />
          </Field>
          <Field label="DSL">
            <Select disabled={ro} value={String(meta.dsl ?? "")} onChange={(e) => setMeta({ ...meta, dsl: e.target.value })} options={["", "pytorch", "triton", "sycl", "cuda"]} />
          </Field>
          <Field label="Kernel name" hint="Jinja allowed, e.g. rmsnorm_{{ H }}">
            <Input disabled={ro} value={String(meta.kernel_name ?? "")} onChange={(e) => setMeta({ ...meta, kernel_name: e.target.value || undefined })} />
          </Field>
        </div>
        <Tabs
          value={tab}
          onChange={setTab}
          tabs={[
            { value: "files", label: `Files (${Object.keys(files).length})` },
            { value: "params", label: `Params (${meta.params.length}${t.params.length > meta.params.length ? ` + ${t.params.length - meta.params.length} inherited` : ""})` },
            { value: "preview", label: "Render preview" },
          ]}
        />
        {tab === "files" && <FilesTab files={files} setFiles={setFiles} file={file} setFile={setFile} readOnly={ro} inherited={t.files} own={name} />}
        {tab === "params" && <ParamsTab params={meta.params} setParams={(params) => setMeta({ ...meta, params })} readOnly={ro} inherited={t.params.filter((p) => !meta.params.some((m) => m.name === p.name))} />}
        {tab === "preview" && (dirty ? <Empty>Save to preview the rendered files.</Empty> : <RenderPreview t={t} />)}
      </div>
    </Card>
  );
}

function FilesTab({
  files,
  setFiles,
  file,
  setFile,
  readOnly,
  inherited,
  own,
}: {
  files: Record<string, string>;
  setFiles: (f: Record<string, string>) => void;
  file: string;
  setFile: (f: string) => void;
  readOnly: boolean;
  inherited: Record<string, string>;
  own: string;
}) {
  const inheritedOnly = Object.entries(inherited).filter(([, p]) => !p.startsWith(`${own}/`));
  const add = () => {
    const n = prompt("File name: kernel.py.j2, kernel.cpp.j2, reference.py.j2, spec.yaml.j2 or hints.md");
    if (!n || n in files) return;
    setFiles({ ...files, [n]: "" });
    setFile(n);
  };
  const remove = (n: string) => {
    const { [n]: _, ...rest } = files;
    void _;
    setFiles(rest);
    setFile(Object.keys(rest)[0] ?? "");
  };
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-1">
        {Object.keys(files).map((f) => (
          <span key={f} className={`inline-flex items-center gap-1 rounded-md px-2 py-1 font-mono text-xs ring-1 ${f === file ? "bg-indigo-50 text-indigo-700 ring-indigo-200" : "bg-white ring-zinc-200"}`}>
            <button onClick={() => setFile(f)}>{f}</button>
            {!readOnly && (
              <button onClick={() => confirm(`Remove ${f}?`) && remove(f)} title="Remove">
                <X className="h-3 w-3 text-zinc-400 hover:text-rose-600" />
              </button>
            )}
          </span>
        ))}
        {!readOnly && (
          <Button variant="ghost" onClick={add}>
            <Plus className="h-3.5 w-3.5" /> File
          </Button>
        )}
        {inheritedOnly.length > 0 && (
          <span className="ml-2 text-[11px] text-zinc-400">
            inherited: {inheritedOnly.map(([r, p]) => `${r} ← ${p}`).join(", ")}
          </span>
        )}
      </div>
      {file ? (
        <CodeEditor key={file} value={files[file] ?? ""} onChange={readOnly ? undefined : (v) => setFiles({ ...files, [file]: v })} language={jinjaLanguage(file)} height={520} />
      ) : (
        <Empty>No files of its own{inheritedOnly.length ? "; everything is inherited" : ""}.</Empty>
      )}
      {!readOnly && <p className="text-[11px] text-zinc-400">Jinja: {"{{ param }}"}, {"{% block name %}"}…; wrap C++ that uses {"{{"} in {"{% raw %}"}. Rendering is sandboxed.</p>}
    </div>
  );
}

function ParamsTab({ params, setParams, readOnly, inherited }: { params: TemplateParam[]; setParams: (p: TemplateParam[]) => void; readOnly: boolean; inherited: TemplateParam[] }) {
  const upd = (i: number, p: Partial<TemplateParam>) => setParams(params.map((x, j) => (j === i ? { ...x, ...p } : x)));
  return (
    <div className="space-y-2">
      <table className="data w-full">
        <thead>
          <tr>
            <th>Name</th>
            <th>Type</th>
            <th>Default</th>
            <th>Choices</th>
            <th>Help</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {params.map((p, i) => (
            <tr key={i}>
              <td>
                <Input disabled={readOnly} value={p.name} onChange={(e) => upd(i, { name: e.target.value })} />
              </td>
              <td>
                <Select disabled={readOnly} value={p.type} onChange={(e) => upd(i, { type: e.target.value as TemplateParam["type"] })} options={PARAM_TYPES} />
              </td>
              <td>
                <Input
                  disabled={readOnly}
                  value={p.default === undefined ? "" : String(p.default)}
                  onChange={(e) => {
                    const v = e.target.value;
                    upd(i, { default: p.type === "int" || p.type === "float" ? (v === "" ? undefined : Number(v)) : p.type === "bool" ? v === "true" : v });
                  }}
                />
              </td>
              <td>
                <Input disabled={readOnly || p.type !== "choice"} value={(p.choices ?? []).join(", ")} onChange={(e) => upd(i, { choices: e.target.value.split(",").map((s) => s.trim()).filter(Boolean) })} />
              </td>
              <td>
                <Input disabled={readOnly} value={p.help ?? ""} onChange={(e) => upd(i, { help: e.target.value || undefined })} />
              </td>
              <td>
                {!readOnly && (
                  <button onClick={() => setParams(params.filter((_, j) => j !== i))}>
                    <Trash2 className="h-3.5 w-3.5 text-zinc-400 hover:text-rose-600" />
                  </button>
                )}
              </td>
            </tr>
          ))}
          {inherited.map((p) => (
            <tr key={`inh-${p.name}`} className="text-zinc-400">
              <td className="font-mono text-xs">{p.name}</td>
              <td className="text-xs">{p.type}</td>
              <td className="text-xs">{String(p.default ?? "")}</td>
              <td className="text-xs">{(p.choices ?? []).join(", ")}</td>
              <td className="text-xs" colSpan={2}>
                inherited
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {!readOnly && (
        <Button variant="ghost" onClick={() => setParams([...params, { name: "", type: "int" }])}>
          <Plus className="h-3.5 w-3.5" /> Param
        </Button>
      )}
    </div>
  );
}

function RenderPreview({ t }: { t: TemplateFull }) {
  const [vals, setVals] = useState<Record<string, unknown>>(() => Object.fromEntries(t.params.map((p) => [p.name, p.default])));
  const [role, setRole] = useState<"kernel" | "reference" | "spec" | "hints">("kernel");
  const r = useQuery({ queryKey: ["tpl-render", t.name, vals], queryFn: () => api.renderTemplate(t.name, vals), retry: false });
  const text = r.data ? (role === "hints" ? r.data.hints : r.data[role]) ?? "" : "";
  const lang = role === "spec" ? "yaml" : role === "hints" ? "markdown" : languageFor(r.data?.kernel_filename);
  return (
    <div className="grid gap-3 lg:grid-cols-4">
      <div className="space-y-2">
        {t.params.map((p) => (
          <Field key={p.name} label={p.name}>
            {p.type === "choice" ? (
              <Select value={String(vals[p.name] ?? "")} onChange={(e) => setVals({ ...vals, [p.name]: e.target.value })} options={p.choices ?? []} />
            ) : (
              <Input value={String(vals[p.name] ?? "")} onChange={(e) => setVals({ ...vals, [p.name]: e.target.value })} />
            )}
          </Field>
        ))}
        {r.data && (
          <div className="text-xs text-zinc-500">
            kernel name <span className="font-mono text-zinc-800">{r.data.kernel_name}</span>
          </div>
        )}
        {r.data?.spec_check && <SpecStatus check={r.data.spec_check} />}
      </div>
      <div className="space-y-2 lg:col-span-3">
        <Tabs
          value={role}
          onChange={setRole}
          tabs={[
            { value: "kernel", label: r.data?.kernel_filename ?? "kernel" },
            { value: "reference", label: "reference" },
            { value: "spec", label: "spec" },
            { value: "hints", label: "hints" },
          ]}
        />
        <ErrorBox error={r.error} />
        {r.isLoading ? <Spinner /> : <CodeEditor value={text || "(none)"} language={lang} height={480} readOnly />}
      </div>
    </div>
  );
}
