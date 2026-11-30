import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { Cpu, Flame, Plus, Rocket, Server } from "lucide-react";
import { Link, NavLink, Outlet } from "react-router-dom";
import { api } from "../lib/api";

const NAV = [
  { to: "/", label: "Kernels", end: true },
  { to: "/runs", label: "Runs" },
  { to: "/templates", label: "Templates" },
  { to: "/settings", label: "Settings" },
];

function Pill({ ok, label, title, icon: Icon }: { ok: boolean; label: string; title: string; icon: typeof Cpu }) {
  return (
    <span title={title} className={clsx("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] ring-1", ok ? "bg-emerald-50 text-emerald-700 ring-emerald-200" : "bg-zinc-50 text-zinc-400 ring-zinc-200")}>
      <Icon className="h-3 w-3" /> {label}
    </span>
  );
}

export function Layout() {
  const sys = useQuery({ queryKey: ["system"], queryFn: api.system, staleTime: 60_000 });
  const runs = useQuery({ queryKey: ["runs"], queryFn: () => api.runs(), refetchInterval: 10_000 });
  const live = (runs.data ?? []).filter((r) => r.status === "running" || r.status === "queued");
  const localLive = live.filter((r) => r.launcher === "local").length;
  const slurmLive = live.filter((r) => r.launcher === "slurm").length;
  const s = sys.data;

  return (
    <div className="min-h-screen bg-zinc-50">
      <header className="sticky top-0 z-20 border-b border-zinc-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex h-12 max-w-[1500px] items-center gap-6 px-4">
          <Link to="/" className="flex items-center gap-2.5 font-semibold text-zinc-900">
            {/* Intel wordmark in Intel Blue; swap in the official SVG here if you have it. */}
            <span className="text-[22px] leading-none font-bold tracking-tight text-[#0071C5]" aria-label="Intel">
              intel<span className="align-top text-[10px]">.</span>
            </span>
            <span className="h-5 w-px bg-zinc-300" />
            <span className="flex items-center gap-1">
              <Flame className="h-5 w-5 text-[#0071C5]" /> X-Forge
            </span>
          </Link>
          <nav className="flex gap-1">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) => clsx("rounded-md px-2.5 py-1 text-sm", isActive ? "bg-zinc-100 font-medium text-zinc-900" : "text-zinc-500 hover:text-zinc-900")}
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2">
            {s && (
              <>
                <Pill ok={s.xe_forge_root_ok && s.python_ok} icon={Cpu} label="x-forge" title={`${s.xe_forge_root}\n${s.python}`} />
                <Pill ok={s.slurm} icon={Server} label={s.slurm ? "slurm" : "no slurm"} title={s.slurm ? `partitions: ${s.partitions.join(", ")}` : "sbatch/squeue not found"} />
              </>
            )}
            {live.length > 0 && (
              <Link to="/runs?status=live" className="inline-flex items-center gap-1 rounded-full bg-sky-50 px-2 py-0.5 text-[11px] text-sky-700 ring-1 ring-sky-200">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-500" />
                {localLive} local · {slurmLive} slurm
              </Link>
            )}
            <Link to="/new" className="ml-2 inline-flex items-center gap-1 rounded-md bg-white px-3 py-1.5 text-sm font-medium text-zinc-800 ring-1 ring-zinc-300 hover:bg-zinc-50">
              <Plus className="h-4 w-4" /> Single kernel
            </Link>
            <Link to="/model" className="inline-flex items-center gap-1 rounded-md bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-500">
              <Rocket className="h-4 w-4" /> Optimize a model
            </Link>
          </div>
        </div>
      </header>
      {s && !s.xe_forge_root_ok && (
        <div className="bg-amber-50 px-4 py-2 text-center text-sm text-amber-800">
          {s.xe_forge_root_detail ?? `${s.xe_forge_root} does not look like an X-Forge checkout`}. Set the root in <Link className="underline" to="/settings">Settings</Link>.
        </div>
      )}
      <main className="mx-auto max-w-[1500px] px-4 py-5">
        <Outlet />
      </main>
    </div>
  );
}
