import clsx from "clsx";
import { Bot, CheckCircle2, ChevronRight, CircleAlert, Info, ListTodo, Play, Terminal, Wrench } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { SessionEvent } from "../lib/api";
import { fmtDuration } from "../lib/format";

const ICON = {
  init: Play,
  task: ListTodo,
  info: Info,
  text: Bot,
  tool: Wrench,
  result: Terminal,
  done: CheckCircle2,
  raw: Info,
};

type Filter = "all" | "text" | "tools";

/** `claude-session.log` as a timeline: model text, tool calls paired with their results. */
export function SessionTimeline({ events, live }: { events: SessionEvent[]; live: boolean }) {
  const [filter, setFilter] = useState<Filter>("all");
  const [follow, setFollow] = useState(true);
  const bottom = useRef<HTMLDivElement>(null);

  const [results, calls, helpers] = useMemo(() => {
    const m = new Map<string, SessionEvent>();
    const c = new Set<string>();
    const h = new Map<string, SessionEvent[]>(); // a helper agent's own steps, by the call that started it
    for (const e of events) {
      if (e.kind === "result" && e.id) m.set(e.id, e);
      if (e.kind === "tool" && e.id) c.add(e.id);
      if (e.parent) h.set(e.parent, [...(h.get(e.parent) ?? []), e]);
    }
    return [m, c, h] as const;
  }, [events]);

  const shown = events.filter((e) => {
    if (e.parent && calls.has(e.parent)) return false; // folded under the call that started it
    if (e.kind === "result" && e.id && calls.has(e.id)) return false; // shown under its call
    if (filter === "text") return e.kind === "text" || e.kind === "done" || e.kind === "init";
    if (filter === "tools") return e.kind === "tool" || e.kind === "result";
    return true;
  });

  useEffect(() => {
    if (live && follow) bottom.current?.scrollIntoView({ block: "end" });
  }, [shown.length, live, follow]);

  return (
    <div>
      <div className="flex items-center justify-between border-b border-zinc-100 px-4 py-2 text-xs">
        <div className="flex gap-1">
          {(["all", "text", "tools"] as Filter[]).map((f) => (
            <button key={f} onClick={() => setFilter(f)} className={clsx("rounded px-2 py-0.5", filter === f ? "bg-zinc-800 text-white" : "text-zinc-500 hover:bg-zinc-100")}>
              {f}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-3 text-zinc-500">
          <span>{events.length} entries</span>
          {live && (
            <label className="flex items-center gap-1">
              <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> follow
            </label>
          )}
        </div>
      </div>
      <ol className="max-h-[70vh] overflow-y-auto px-4 py-2">
        {shown.map((e, i) => (
          <Entry key={i} e={e} result={e.kind === "tool" && e.id ? results.get(e.id) : undefined}
            steps={e.kind === "tool" && e.id ? helpers.get(e.id) : undefined} results={results} />
        ))}
        {live && (
          <li className="flex items-center gap-2 py-2 text-xs text-sky-600">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-sky-500" /> live
          </li>
        )}
        <div ref={bottom} />
      </ol>
    </div>
  );
}

function Entry({ e, result, steps, results }: { e: SessionEvent; result?: SessionEvent; steps?: SessionEvent[]; results?: Map<string, SessionEvent> }) {
  const [open, setOpen] = useState(false);
  const [showSteps, setShowSteps] = useState(false);
  const own = (steps ?? []).filter((s) => !(s.kind === "result" && s.id && (steps ?? []).some((x) => x.kind === "tool" && x.id === s.id)));
  const Icon = e.kind === "done" && e.error ? CircleAlert : ICON[e.kind];
  const color =
    e.kind === "text" ? "text-indigo-600" : e.kind === "tool" ? "text-zinc-500" : e.kind === "done" ? (e.error ? "text-rose-600" : "text-emerald-600") : "text-zinc-400";
  return (
    <li className="flex gap-2.5 border-b border-zinc-50 py-1.5 last:border-0">
      <Icon className={clsx("mt-0.5 h-3.5 w-3.5 shrink-0", color)} />
      <div className="min-w-0 flex-1 text-xs">
        {e.kind === "tool" ? (
          <>
            <button onClick={() => setOpen(!open)} className="flex w-full items-start gap-1 text-left">
              <ChevronRight className={clsx("mt-0.5 h-3 w-3 shrink-0 text-zinc-400 transition-transform", open && "rotate-90")} />
              <span className="shrink-0 font-semibold text-zinc-700">{e.agent ? `helper: ${e.agent}` : e.tool}</span>
              <span className={clsx("font-mono text-zinc-500", open ? "whitespace-pre-wrap break-all" : "truncate")}>{e.text}</span>
              {result?.error && <span className="ml-auto shrink-0 text-rose-600">error</span>}
            </button>
            {open && result && (
              <pre className={clsx("mt-1 max-h-80 overflow-auto rounded bg-zinc-900 p-2 font-mono text-[11px] whitespace-pre-wrap", result.error ? "text-rose-300" : "text-zinc-200")}>
                {result.text || "(no output)"}
              </pre>
            )}
            {own.length > 0 && (
              <div className="mt-1">
                <button onClick={() => setShowSteps(!showSteps)} className="text-[11px] text-zinc-500 hover:text-zinc-800">
                  {showSteps ? "▾" : "▸"} {e.agent ?? "the helper"} took {own.filter((s) => s.kind === "tool").length} steps
                </button>
                {showSteps && (
                  <ol className="mt-1 border-l-2 border-zinc-200 pl-3">
                    {own.map((s, j) => <Entry key={j} e={s} result={s.kind === "tool" && s.id ? results?.get(s.id) : undefined} />)}
                  </ol>
                )}
              </div>
            )}
          </>
        ) : e.kind === "text" ? (
          <div className="whitespace-pre-wrap text-zinc-800">{e.text}</div>
        ) : e.kind === "done" ? (
          <div>
            <div className={clsx("font-semibold", e.error ? "text-rose-700" : "text-emerald-700")}>
              Session {e.error ? "ended with an error" : "finished"} · {e.num_turns ?? "?"} turns · {fmtDuration(e.duration_ms)}
            </div>
            {e.text && <div className="mt-1 whitespace-pre-wrap text-zinc-700">{e.text}</div>}
          </div>
        ) : e.kind === "result" ? (
          <pre className="max-h-40 overflow-auto font-mono text-[11px] whitespace-pre-wrap text-zinc-500">{e.text}</pre>
        ) : (
          <div className="text-zinc-500">{e.text}</div>
        )}
      </div>
    </li>
  );
}
