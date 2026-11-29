import { useQuery } from "@tanstack/react-query";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { FolderInput, X } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Badge, Button, Card, DslBadge, Empty, ErrorBox, Input, Select, Speedup, Spinner, StatusBadge } from "../components/ui";
import { api } from "../lib/api";
import { fmtDuration, fmtUs, timeAgo } from "../lib/format";

export function Runs() {
  const [params, setParams] = useSearchParams();
  const kernel = params.get("kernel") ?? "";
  const status = params.get("status") ?? "";
  const { data, error, isLoading } = useQuery({ queryKey: ["runs"], queryFn: () => api.runs(), refetchInterval: 5_000 });
  const qc = useQueryClient();
  const [importPath, setImportPath] = useState<string | null>(null);
  const importRuns = useMutation({
    mutationFn: (path: string) => api.importRuns(path),
    onSuccess: () => {
      setImportPath(null);
      qc.invalidateQueries({ queryKey: ["runs"] });
    },
  });

  const rows = useMemo(
    () =>
      (data ?? []).filter(
        (r) =>
          (!kernel || r.name === kernel || r.kernels.includes(kernel)) &&
          (!status || (status === "live" ? r.status === "running" || r.status === "queued" : r.status === status)),
      ),
    [data, kernel, status],
  );

  const set = (k: string, v: string) => {
    const p = new URLSearchParams(params);
    if (v) p.set(k, v);
    else p.delete(k);
    setParams(p);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold">Runs</h1>
          <p className="text-sm text-zinc-500">Runs launched from here, plus any directory you imported, newest first.</p>
        </div>
        <div className="flex items-center gap-2">
          {kernel && (
            <button onClick={() => set("kernel", "")} className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2.5 py-1 text-xs text-indigo-700 ring-1 ring-indigo-200">
              kernel: {kernel} <X className="h-3 w-3" />
            </button>
          )}
          <Button onClick={() => setImportPath(importPath === null ? "" : null)} title="Show runs from another directory here; they stay where they are">
            <FolderInput className="h-3.5 w-3.5" /> Import
          </Button>
          <Select
            className="w-36"
            value={status}
            onChange={(e) => set("status", e.target.value)}
            options={[{ value: "", label: "any status" }, { value: "live", label: "running / queued" }, "finished", "failed", "cancelled", "stopped", "timeout"]}
          />
        </div>
      </div>
      {importPath !== null && (
        <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); if (importPath) importRuns.mutate(importPath); }}>
          <Input autoFocus placeholder="/path/to/directory with runs" value={importPath} onChange={(e) => setImportPath(e.target.value)} />
          <Button type="submit" variant="primary" loading={importRuns.isPending}>Import</Button>
        </form>
      )}
      {importRuns.data && <div className="text-sm text-emerald-700">Found {importRuns.data.found} run(s) in {importRuns.data.path}.</div>}
      <ErrorBox error={error ?? importRuns.error} />
      <Card>
        {isLoading ? (
          <Spinner />
        ) : rows.length === 0 ? (
          <Empty>No runs.</Empty>
        ) : (
          <table className="data w-full">
            <thead>
              <tr>
                <th>Run</th>
                <th>Status</th>
                <th>DSL</th>
                <th>Variant</th>
                <th>Where</th>
                <th className="text-right">Trials</th>
                <th className="text-right">Best</th>
                <th className="text-right">Best / baseline</th>
                <th className="text-right">Duration</th>
                <th>Updated</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td>
                    <Link to={`/runs/${r.id}`} className="font-medium hover:text-indigo-600">
                      {r.name}
                    </Link>
                    {r.kind === "e2e" && <Badge className="ml-1.5 bg-indigo-50 text-indigo-700 ring-indigo-200">model</Badge>}
                    {r.n_attempts > 1 && <Badge className="ml-1.5">attempt {r.attempt}</Badge>}
                    <div className="max-w-sm truncate text-[11px] text-zinc-400" title={r.path}>
                      {r.rel}
                    </div>
                  </td>
                  <td>
                    <StatusBadge status={r.status} />
                    {r.workload === "vision" && r.status === "finished" && (
                      <span title="A person's verdict on what the run generated" className={`ml-1 rounded px-1.5 py-0.5 text-[10px] ${r.review === "acceptable" ? "bg-emerald-50 text-emerald-700" : r.review === "not acceptable" ? "bg-rose-50 text-rose-700" : "bg-amber-50 text-amber-800"}`}>
                        {r.review ?? "not reviewed"}
                      </span>
                    )}
                  </td>
                  <td>
                    <DslBadge dsl={r.dsl} />
                  </td>
                  <td className="text-xs text-zinc-500">{r.variant ?? "—"}</td>
                  <td className="text-xs text-zinc-500">
                    {r.launcher ? <Badge>{r.launcher}</Badge> : "—"}{" "}
                    <span className="font-mono">{r.handle.job_id ?? r.handle.pid ?? ""}</span>
                  </td>
                  <td className="text-right text-xs tabular-nums text-zinc-600">
                    {r.n_pass}/{r.n_trials}
                  </td>
                  <td className="text-right">{r.best ? <Speedup value={r.best.speedup} outcome={r.best.outcome} /> : <span className="text-zinc-300">—</span>}</td>
                  <td className="text-right font-mono text-xs whitespace-nowrap text-zinc-500">{r.best ? `${fmtUs(r.best.best_us)} / ${fmtUs(r.best.baseline_us)}` : "—"}</td>
                  <td className="text-right text-xs text-zinc-500">{fmtDuration(r.duration_ms)}</td>
                  <td className="text-xs text-zinc-500">{timeAgo(r.updated)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}
