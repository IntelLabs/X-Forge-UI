import { useQuery } from "@tanstack/react-query";
import { ArrowUpDown, Rocket, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Badge, Card, DslBadge, Empty, ErrorBox, Select, Speedup, Spinner, StatusBadge } from "../components/ui";
import { api, type KernelRow } from "../lib/api";
import { fmtUs, timeAgo } from "../lib/format";

type SortKey = "name" | "speedup" | "runs" | "updated";

function sourceLabel(s: string) {
  if (s === "test_kernels") return "test kernel";
  if (s.startsWith("manifest:")) return s.slice(9);
  return s;
}

export function Kernels() {
  const { data, error, isLoading } = useQuery({ queryKey: ["kernels"], queryFn: api.kernels, refetchInterval: 15_000 });
  const nav = useNavigate();
  const [search, setSearch] = useState("");
  const [dsl, setDsl] = useState("");
  const [source, setSource] = useState("");
  const [status, setStatus] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean }>({ key: "updated", desc: true });

  const dsls = useMemo(() => [...new Set((data ?? []).map((k) => k.dsl).filter(Boolean) as string[])].sort(), [data]);
  const sources = useMemo(() => [...new Set((data ?? []).flatMap((k) => k.sources))].sort(), [data]);

  const rows = useMemo(() => {
    const s = search.toLowerCase();
    const out = (data ?? []).filter(
      (k) =>
        (!s || k.name.toLowerCase().includes(s)) &&
        (!dsl || k.dsl === dsl) &&
        (!source || k.sources.includes(source)) &&
        (!status || (status === "never" ? !k.last_run : k.last_run?.status === status)),
    );
    const val = (k: KernelRow): number | string => {
      switch (sort.key) {
        case "name":
          return k.name.toLowerCase();
        case "speedup":
          return k.best?.speedup ?? -1;
        case "runs":
          return k.runs;
        case "updated":
          return k.last_run?.updated ?? 0;
      }
    };
    out.sort((a, b) => {
      const x = val(a);
      const y = val(b);
      const c = x < y ? -1 : x > y ? 1 : 0;
      return sort.desc ? -c : c;
    });
    return out;
  }, [data, search, dsl, source, status, sort]);

  const Th = ({ k, children, className }: { k?: SortKey; children: React.ReactNode; className?: string }) => (
    <th className={className}>
      {k ? (
        <button className="inline-flex items-center gap-1 uppercase hover:text-zinc-800" onClick={() => setSort({ key: k, desc: sort.key === k ? !sort.desc : k !== "name" })}>
          {children}
          <ArrowUpDown className="h-3 w-3" />
        </button>
      ) : (
        children
      )}
    </th>
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold">Kernels</h1>
          <p className="text-sm text-zinc-500">Specs in test_kernels/, kernel manifests, and everything that has been optimized before.</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute top-2 left-2 h-4 w-4 text-zinc-400" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search kernels"
              className="w-56 rounded-md bg-white py-1.5 pr-2 pl-8 text-sm ring-1 ring-zinc-300 focus:ring-2 focus:ring-indigo-500 focus:outline-none"
            />
          </div>
          <Select className="w-32" value={dsl} onChange={(e) => setDsl(e.target.value)} options={[{ value: "", label: "any DSL" }, ...dsls]} />
          <Select className="w-40" value={source} onChange={(e) => setSource(e.target.value)} options={[{ value: "", label: "any source" }, ...sources.map((s) => ({ value: s, label: sourceLabel(s) }))]} />
          <Select
            className="w-36"
            value={status}
            onChange={(e) => setStatus(e.target.value)}
            options={[{ value: "", label: "any status" }, "running", "queued", "finished", "failed", "cancelled", "stopped", { value: "never", label: "never run" }]}
          />
        </div>
      </div>
      <ErrorBox error={error} />
      <Card>
        {isLoading ? (
          <Spinner />
        ) : rows.length === 0 ? (
          <Empty>No kernels match. Start one with “New optimization”.</Empty>
        ) : (
          <table className="data w-full">
            <thead>
              <tr>
                <Th k="name">Name</Th>
                <Th>DSL</Th>
                <Th>Source</Th>
                <Th>Variants</Th>
                <Th k="runs" className="text-right">Runs</Th>
                <Th k="speedup" className="text-right">Best speedup</Th>
                <Th className="text-right">Best / baseline</Th>
                <Th k="updated">Last run</Th>
                <th />
              </tr>
            </thead>
            <tbody>
              {rows.map((k) => (
                <tr key={k.name} className="group">
                  <td>
                    <Link to={`/runs?kernel=${encodeURIComponent(k.name)}`} className="font-medium text-zinc-900 hover:text-indigo-600">
                      {k.name}
                    </Link>
                    {k.enabled === false && <Badge className="ml-2 bg-zinc-50 text-zinc-400 ring-zinc-200">disabled</Badge>}
                  </td>
                  <td>
                    <DslBadge dsl={k.dsl} />
                  </td>
                  <td>
                    <div className="flex flex-wrap gap-1">
                      {k.sources.map((s) => (
                        <Badge key={s} title={s === "test_kernels" ? k.spec_file ?? "" : s.startsWith("manifest:") ? k.repo ?? "" : ""}>
                          {sourceLabel(s)}
                        </Badge>
                      ))}
                    </div>
                  </td>
                  <td className="max-w-xs">
                    <div className="truncate text-xs text-zinc-500" title={k.variants.join(", ")}>
                      {k.variants.join(", ") || "—"}
                    </div>
                  </td>
                  <td className="text-right tabular-nums">{k.runs || <span className="text-zinc-300">0</span>}</td>
                  <td className="text-right">
                    {k.best?.run_id ? (
                      <Link to={`/runs/${k.best.run_id}`} className="hover:underline">
                        <Speedup value={k.best.speedup} outcome={k.best.outcome} />
                      </Link>
                    ) : (
                      <span className="text-zinc-300">—</span>
                    )}
                  </td>
                  <td className="text-right font-mono text-xs whitespace-nowrap text-zinc-500">
                    {k.best ? (
                      <>
                        {fmtUs(k.best.best_us)} <span className="text-zinc-300">/</span> {fmtUs(k.best.baseline_us)}
                      </>
                    ) : (
                      "—"
                    )}
                  </td>
                  <td>
                    {k.last_run ? (
                      <Link to={`/runs/${k.last_run.id}`} className="flex items-center gap-2">
                        <StatusBadge status={k.last_run.status} />
                        <span className="text-xs whitespace-nowrap text-zinc-500">{timeAgo(k.last_run.updated)}</span>
                      </Link>
                    ) : (
                      <span className="text-xs text-zinc-300">never</span>
                    )}
                  </td>
                  <td className="text-right">
                    <button
                      onClick={() => nav(`/new?kernel=${encodeURIComponent(k.name)}`)}
                      className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-indigo-600 opacity-60 group-hover:bg-indigo-50 group-hover:opacity-100"
                    >
                      <Rocket className="h-3.5 w-3.5" /> Optimize
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
    </div>
  );
}
