import clsx from "clsx";
import { Loader2 } from "lucide-react";
import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from "react";
import type { Outcome, Status } from "../lib/api";
import { STATUS_STYLE, fmtSpeedup, speedupClass } from "../lib/format";

type Variant = "primary" | "secondary" | "ghost" | "danger";

const BTN: Record<Variant, string> = {
  primary: "bg-indigo-600 text-white hover:bg-indigo-500 disabled:bg-indigo-300",
  secondary: "bg-white text-zinc-800 ring-1 ring-zinc-300 hover:bg-zinc-50 disabled:text-zinc-400",
  ghost: "text-zinc-600 hover:bg-zinc-100 disabled:text-zinc-300",
  danger: "bg-white text-rose-700 ring-1 ring-rose-300 hover:bg-rose-50 disabled:text-rose-300",
};

export function Button({
  variant = "secondary",
  size = "md",
  loading,
  className,
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: "sm" | "md"; loading?: boolean }) {
  return (
    <button
      className={clsx(
        "inline-flex items-center justify-center gap-1.5 rounded-md font-medium transition-colors disabled:cursor-not-allowed",
        size === "sm" ? "px-2 py-1 text-xs" : "px-3 py-1.5 text-sm",
        BTN[variant],
        className,
      )}
      disabled={loading || rest.disabled}
      {...rest}
    >
      {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
      {children}
    </button>
  );
}

export function Card({ className, children, title, actions }: { className?: string; children: ReactNode; title?: ReactNode; actions?: ReactNode }) {
  return (
    <section className={clsx("rounded-lg bg-white shadow-sm ring-1 ring-zinc-200", className)}>
      {(title || actions) && (
        <header className="flex items-center justify-between border-b border-zinc-100 px-4 py-2.5">
          <h2 className="text-sm font-semibold text-zinc-800">{title}</h2>
          <div className="flex items-center gap-2">{actions}</div>
        </header>
      )}
      {children}
    </section>
  );
}

export function Badge({ children, className, title }: { children: ReactNode; className?: string; title?: string }) {
  return (
    <span
      title={title}
      className={clsx(
        "inline-flex items-center rounded px-1.5 py-0.5 text-[11px] font-medium ring-1 ring-inset whitespace-nowrap",
        className ?? "bg-zinc-100 text-zinc-700 ring-zinc-200",
      )}
    >
      {children}
    </span>
  );
}

const DSL_STYLE: Record<string, string> = {
  sycl: "bg-violet-50 text-violet-700 ring-violet-200",
  triton: "bg-orange-50 text-orange-700 ring-orange-200",
  gluon: "bg-teal-50 text-teal-700 ring-teal-200",
  cuda: "bg-lime-50 text-lime-700 ring-lime-200",
  pytorch: "bg-rose-50 text-rose-700 ring-rose-200",
};

export function DslBadge({ dsl }: { dsl: string | null | undefined }) {
  if (!dsl) return <span className="text-zinc-300">—</span>;
  return <Badge className={DSL_STYLE[dsl] ?? undefined}>{dsl}</Badge>;
}

export function StatusBadge({ status }: { status: Status }) {
  return (
    <Badge className={STATUS_STYLE[status]}>
      {(status === "running" || status === "queued") && (
        <span className={clsx("mr-1 h-1.5 w-1.5 rounded-full", status === "running" ? "animate-pulse bg-sky-500" : "bg-amber-500")} />
      )}
      {status}
    </Badge>
  );
}

export function Speedup({ value, outcome, className }: { value: number | null | undefined; outcome?: Outcome | null; className?: string }) {
  const label =
    outcome === "incorrect" ? "incorrect" : outcome === "failed" ? "failed" : outcome === "parity" && value == null ? "parity" : fmtSpeedup(value);
  return <span className={clsx("font-mono font-semibold tabular-nums", speedupClass(value, outcome), className)}>{label}</span>;
}

export function Field({ label, hint, children, className }: { label: ReactNode; hint?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <label className={clsx("block", className)}>
      <span className="mb-1 block text-xs font-medium text-zinc-600">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-[11px] text-zinc-400">{hint}</span>}
    </label>
  );
}

const INPUT = "rounded-md border-0 bg-white px-2.5 py-1.5 text-sm text-zinc-900 ring-1 ring-zinc-300 placeholder:text-zinc-400 focus:ring-2 focus:ring-indigo-500 focus:outline-none disabled:bg-zinc-50 disabled:text-zinc-500";

/** Full width unless the caller sets a width (Tailwind would otherwise let w-full win). */
const field = (...extra: (string | undefined)[]) => {
  const cls = clsx(...extra);
  return clsx(INPUT, !/(^|\s)(max-)?w-/.test(cls) && "w-full", cls);
};

export function Input(props: InputHTMLAttributes<HTMLInputElement>) {
  return <input {...props} className={field(props.className)} />;
}

export function Textarea(props: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea {...props} className={field("font-mono text-xs", props.className)} />;
}

export function Select({ options, ...props }: SelectHTMLAttributes<HTMLSelectElement> & { options: (string | { value: string; label: string })[] }) {
  return (
    <select {...props} className={field("pr-8", props.className)}>
      {options.map((o) => {
        const v = typeof o === "string" ? { value: o, label: o } : o;
        return (
          <option key={v.value} value={v.value}>
            {v.label}
          </option>
        );
      })}
    </select>
  );
}

export function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode }) {
  return (
    <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-zinc-700">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={clsx("relative h-5 w-9 rounded-full transition-colors", checked ? "bg-indigo-600" : "bg-zinc-300")}
      >
        <span className={clsx("absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all", checked ? "left-4.5" : "left-0.5")} />
      </button>
      {label}
    </label>
  );
}

export function Segmented<T extends string>({ value, onChange, options }: { value: T; onChange: (v: T) => void; options: { value: T; label: ReactNode; disabled?: boolean; title?: string }[] }) {
  return (
    <div className="inline-flex rounded-md bg-zinc-100 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          title={o.title}
          disabled={o.disabled}
          onClick={() => onChange(o.value)}
          className={clsx(
            "rounded px-3 py-1 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:text-zinc-300",
            value === o.value ? "bg-white text-zinc-900 shadow-sm" : "text-zinc-500 hover:text-zinc-800",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Tabs<T extends string>({ value, onChange, tabs }: { value: T; onChange: (v: T) => void; tabs: { value: T; label: ReactNode }[] }) {
  return (
    <div className="flex gap-1 border-b border-zinc-200">
      {tabs.map((t) => (
        <button
          key={t.value}
          onClick={() => onChange(t.value)}
          className={clsx(
            "-mb-px border-b-2 px-3 py-2 text-sm font-medium",
            value === t.value ? "border-indigo-600 text-indigo-700" : "border-transparent text-zinc-500 hover:text-zinc-800",
          )}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function Stat({ label, children, sub }: { label: string; children: ReactNode; sub?: ReactNode }) {
  return (
    <div className="rounded-lg bg-white px-4 py-3 shadow-sm ring-1 ring-zinc-200">
      <div className="text-[11px] font-medium uppercase tracking-wide text-zinc-500">{label}</div>
      <div className="mt-1 text-xl">{children}</div>
      {sub && <div className="mt-0.5 text-xs text-zinc-500">{sub}</div>}
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  const msg = error instanceof Error ? error.message : String(error);
  return <div className="rounded-md bg-rose-50 px-3 py-2 text-sm text-rose-700 ring-1 ring-rose-200">{msg}</div>;
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 p-6 text-sm text-zinc-500">
      <Loader2 className="h-4 w-4 animate-spin" /> {label ?? "Loading…"}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="p-8 text-center text-sm text-zinc-500">{children}</div>;
}
