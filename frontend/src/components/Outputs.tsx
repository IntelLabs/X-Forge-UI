// What a vision run generated, for a person to look at: a kernel and a patch are kept on numbers
// that say nothing about the picture. The patched arm beside the unpatched one, played together.
import { useMutation, useQuery } from "@tanstack/react-query";
import { Play } from "lucide-react";
import { useRef, useState } from "react";
import { api, type PatchRound, type Review, type RunOutput } from "../lib/api";
import { Button, Empty, Spinner, Textarea } from "./ui";

const kb = (b: number) => (b > 1 << 20 ? `${(b / 2 ** 20).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);

function Media({ runId, o, refEl }: { runId: string; o: RunOutput; refEl?: (v: HTMLVideoElement | null) => void }) {
  const url = api.mediaUrl(runId, o.path);
  if (o.kind === "image") return <a href={url} target="_blank" rel="noreferrer"><img src={url} alt={o.name} className="max-h-80 w-full rounded bg-zinc-100 object-contain ring-1 ring-zinc-200" /></a>;
  if (o.kind === "video") return <video ref={refEl} src={url} controls muted loop playsInline preload="metadata" className="max-h-80 w-full rounded bg-black" />;
  if (o.kind === "audio") return <audio src={url} controls className="w-full" />;
  return <div className="rounded bg-zinc-50 p-3 text-xs text-zinc-500 ring-1 ring-zinc-200">{o.name}: an array, not shown</div>;
}

export function OutputsTab({ runId, patches = [], review = null, onReviewed }: { runId: string; patches?: PatchRound[]; review?: Review | null; onReviewed: () => void }) {
  const q = useQuery({ queryKey: ["outputs", runId], queryFn: () => api.outputs(runId), refetchInterval: 10000 });
  const a = useRef<HTMLVideoElement | null>(null);
  const b = useRef<HTMLVideoElement | null>(null);
  if (q.isLoading) return <Spinner />;
  const all = q.data ?? [];
  if (!all.length) return <Empty>Nothing generated yet. The images and videos the model makes appear here once the capture has run.</Empty>;
  const before = all.find((o) => o.group === "arm-A" && o.kind !== "array") ?? all.find((o) => o.group === "capture" && o.kind !== "array");
  const after = all.find((o) => o.group === "arm-B" && o.kind !== "array");
  const groups = [...new Map(all.map((o) => [o.group, o.label])).entries()];
  const playBoth = () => {
    for (const v of [a.current, b.current]) if (v) { v.currentTime = 0; void v.play(); }
  };
  // keep the patched video on the unpatched one's clock while both play
  const follow = () => {
    if (a.current && b.current && Math.abs(a.current.currentTime - b.current.currentTime) > 0.15) b.current.currentTime = a.current.currentTime;
  };
  return (
    <div className="space-y-5 p-3">
      <p className="text-xs text-zinc-600">
        Look at these before using any patch from this run: kernels and patches are kept on numeric tolerances and timings, which say nothing about the picture.
      </p>
      <ReviewBox runId={runId} review={review} onSaved={onReviewed} />
      {before && after && (
        <div>
          <div className="mb-2 flex items-center gap-3">
            <span className="text-sm font-medium text-zinc-800">Before and after the patches</span>
            {before.kind === "video" && after.kind === "video" && (
              <Button type="button" onClick={playBoth}><Play className="h-3.5 w-3.5" /> Play both from the start</Button>
            )}
          </div>
          <div className="grid gap-3 md:grid-cols-2" onTimeUpdate={follow}>
            {[before, after].map((o, i) => (
              <figure key={o.path} className="space-y-1">
                <Media runId={runId} o={o} refEl={(v) => { if (i === 0) a.current = v; else b.current = v; }} />
                <figcaption className="text-xs text-zinc-600">{i === 0 ? "Without the patches" : "With the patches"} · <span className="font-mono text-zinc-400">{o.name}</span></figcaption>
              </figure>
            ))}
          </div>
        </div>
      )}
      {patches.some((p) => p.stages.length) && (
        <div>
          <div className="mb-2 text-sm font-medium text-zinc-800">Quality, by numbers</div>
          <PatchQuality patches={patches} />
        </div>
      )}
      {groups.map(([key, label]) => (
        <div key={key}>
          <div className="mb-2 text-xs font-medium text-zinc-500">{label}</div>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {all.filter((o) => o.group === key).map((o) => (
              <figure key={o.path} className="space-y-1">
                <Media runId={runId} o={o} />
                <figcaption className="flex items-center gap-2 text-[11px] text-zinc-500">
                  <span className="truncate font-mono">{o.name}</span><span>{kb(o.bytes)}</span>
                  <a className="ml-auto underline" href={api.fileUrl(runId, o.path)}>download</a>
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

/** One line near the top of a vision run's page: what it generated, and where to look. */
export function OutputsPointer({ runId, onOpen, review, finished }: { runId: string; onOpen: () => void; review: Review | null; finished: boolean }) {
  const q = useQuery({ queryKey: ["outputs", runId], queryFn: () => api.outputs(runId), refetchInterval: 10000 });
  const made = (q.data ?? []).filter((o) => o.group !== "input" && (o.kind === "image" || o.kind === "video"));
  if (!made.length) return null;
  const videos = made.filter((o) => o.kind === "video").length;
  const what = videos ? `${videos} video${videos > 1 ? "s" : ""}` : `${made.length} image${made.length > 1 ? "s" : ""}`;
  return (
    <div className="flex items-center gap-3 rounded-md bg-indigo-50 px-3 py-2 text-sm text-indigo-900 ring-1 ring-indigo-200">
      This run generated {what}{made.some((o) => o.group === "arm-B") ? ", with and without the patches" : ""}.
      <Button type="button" onClick={onOpen}>Look at them</Button>
      {finished && !review && <span className="text-xs text-amber-800">Not looked at yet: its patches are not reviewed.</span>}
      {review && <span className={`text-xs ${review.verdict === "acceptable" ? "text-emerald-700" : "text-rose-700"}`}>You said: {review.verdict}{review.note ? ` (${review.note})` : ""}</span>}
    </div>
  );
}

const ROLE_WORDS: Record<string, string> = {
  gate: "decides", guard: "catches disasters only", report: "reported, warns only",
};
const STAGE_WORDS: Record<string, string> = {
  prompt: "Prompt embedding", step1: "Latent after 1 step", step1_image: "Picture after 1 step",
  latent: "Final latent", image: "The picture", actions: "The robot's actions",
};
const VERDICT_TONE: Record<string, string> = {
  identical: "text-emerald-700", pass: "text-emerald-700", warn: "text-amber-700", inconclusive: "text-amber-700", fail: "text-rose-700",
};

/** The patch check's verdict on the output, stage by stage (X-Forge patch-N/quality.json). */
export function PatchQuality({ patches }: { patches: PatchRound[] }) {
  const judged = patches.filter((p) => p.stages.length);
  if (!judged.length) return null;
  return (
    <div className="space-y-3">
      {judged.map((p) => (
        <div key={p.name}>
          <div className="mb-1 text-xs text-zinc-600">
            <span className="font-medium text-zinc-800">{p.name}</span>: the framework lacked {p.what ?? "something"}{p.reason ? ` (${p.reason})` : ""}{p.where?.length ? `, found in ${p.where.join(", ")}` : ""}.
            {" "}Its output, patched against the framework's own path: <span className={`font-medium ${VERDICT_TONE[p.quality ?? ""] ?? "text-zinc-700"}`}>{p.quality ?? "not judged"}</span>
            {p.stacked ? "" : " · not used: it did not pass"}
          </div>
          <table className="data w-full text-xs">
            <thead><tr><th>Stage</th><th>Role</th><th>Verdict</th><th>Why</th></tr></thead>
            <tbody>
              {p.stages.map((s) => (
                <tr key={s.stage}>
                  <td>{STAGE_WORDS[s.stage] ?? s.stage}</td>
                  <td className="text-zinc-500">{ROLE_WORDS[s.role.split(",")[0]] ?? s.role}{s.role.includes("promoted") ? " (promoted: no earlier stage)" : ""}</td>
                  <td className={VERDICT_TONE[s.verdict] ?? ""}>{s.verdict}</td>
                  <td className="text-zinc-600">{s.why}{s.reference ? " · against a float32 reference" : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
      <p className="text-[11px] text-zinc-500">The step-1 latent decides: one denoising step, before rounding is amplified. A defect that needs many steps, or lives in the decoder, cannot show there, which is why the pictures above are for a person to look at.</p>
    </div>
  );
}

/** A person's verdict on the pictures: saved with the run, shown on the run list; never blocks. */
export function ReviewBox({ runId, review, onSaved }: { runId: string; review: Review | null; onSaved: () => void }) {
  const [note, setNote] = useState(review?.note ?? "");
  const save = useMutation({ mutationFn: (verdict: string) => api.review(runId, verdict, note), onSuccess: onSaved });
  const tone = review?.verdict === "acceptable" ? "bg-emerald-50 ring-emerald-200" : review?.verdict === "not acceptable" ? "bg-rose-50 ring-rose-200" : "bg-amber-50 ring-amber-200";
  return (
    <div className={`space-y-2 rounded-md px-3 py-2 ring-1 ${tone}`}>
      <div className="text-sm text-zinc-800">
        {review ? <>You looked at it: <span className="font-medium">{review.verdict}</span>{review.by ? ` (${review.by}, ${new Date(review.at * 1000).toLocaleString()})` : ""}</>
          : <>Not looked at yet. Watch the before and after, then say whether the patches are acceptable.</>}
      </div>
      <Textarea rows={2} value={note} placeholder="What you saw, e.g. the fox's fur flickers from frame 30 with the patches" onChange={(e) => setNote(e.target.value)} />
      <div className="flex items-center gap-2">
        <Button type="button" onClick={() => save.mutate("acceptable")} loading={save.isPending && save.variables === "acceptable"}>Acceptable</Button>
        <Button type="button" onClick={() => save.mutate("not acceptable")} loading={save.isPending && save.variables === "not acceptable"}>Not acceptable</Button>
        {review && <Button type="button" variant="ghost" onClick={() => save.mutate("")}>Clear</Button>}
        <span className="text-[11px] text-zinc-500">Saved with the run and shown on the run list. It warns; it does not block anything.</span>
      </div>
    </div>
  );
}
