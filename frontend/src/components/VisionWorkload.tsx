// The workload of an image or video model (X-Forge --workload vision): what one measured run
// generates, and the image it may start from -- given as an image, or as a frame picked from a
// video in the browser (X-Forge takes images; the video is kept with the run for the record).
import { useMutation } from "@tanstack/react-query";
import { Film, Image as ImageIcon, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, type SizingPlan } from "../lib/api";
import { Button, ErrorBox, Field, Input, Segmented } from "./ui";

export interface VisionFields {
  batch: number;
  steps: number;
  width: number;
  height: number;
  frames: number;
  prompt: string;
  negative: string;
  // the image the model starts from (an upload or a path), with its pixel size when known
  image: { path: string; name: string; url?: string; w?: number; h?: number } | null;
  // the video that image was taken from, and the frame's time
  video: { path: string; name: string; time: number } | null;
}

export const VISION_DEFAULTS: VisionFields = {
  batch: 1, steps: 28, width: 1024, height: 1024, frames: 1, prompt: "", negative: "", image: null, video: null,
};

const IMAGE_SIZES: [number, number, string][] = [[512, 512, "512²"], [768, 768, "768²"], [1024, 1024, "1024²"], [1280, 720, "1280×720"], [720, 1280, "720×1280"]];
const VIDEO_SIZES: [number, number, string][] = [[832, 480, "832×480"], [1280, 704, "1280×704"], [704, 1280, "704×1280"], [1920, 1088, "1920×1088"]];
const gib = (b: number | null | undefined) => (b == null ? "?" : `${(b / 2 ** 30).toFixed(1)} GiB`);
const fitsFrames = (n: number) => n <= 1 || (n - 1) % 4 === 0;

// The transformer's sequence per denoising step -- the M its attention and GEMM kernels run at --
// for the usual latent layout (VAE 8x down, 2x2 patches, 4 frames per latent frame). An
// estimate: the capture records what ran.
function tokensHint(v: VisionFields): string {
  const perFrame = Math.round(v.width / 16) * Math.round(v.height / 16);
  const latentFrames = v.frames > 1 ? Math.floor((v.frames - 1) / 4) + 1 : 1;
  const n = perFrame * latentFrames * (v.frames > 1 ? 1 : v.batch);
  return `About ${n.toLocaleString()} tokens per step through the transformer${v.frames > 1 ? ` (${latentFrames} latent frames)` : ""}: the size its attention and matmuls run at (an estimate for the usual latent layout).`;
}

export function VisionWorkload({ sizing, loading, value, onChange, visionPrompt, cardGib, setCardGib }: {
  sizing?: SizingPlan; loading: boolean; value: VisionFields; onChange: (p: Partial<VisionFields>) => void;
  visionPrompt?: string | null; cardGib: string; setCardGib: (v: string) => void;
}) {
  const m = sizing?.model;
  const video = value.frames > 1;
  const takesImage = !!m?.takes_image;
  const left = sizing?.kv_budget_bytes; // card x usable fraction - weights - the framework's reserve
  // A video model starts as a video once, when the sizing says what the model makes.
  const [kindFor, setKindFor] = useState("");
  useEffect(() => {
    const key = `${m?.pipeline ?? ""}:${m?.kind ?? ""}`;
    if (m?.kind && key !== kindFor) {
      setKindFor(key);
      if (m.kind === "video" && !video) onChange({ frames: 49, width: 832, height: 480 });
    }
  }, [m?.kind, m?.pipeline]); // eslint-disable-line react-hooks/exhaustive-deps
  const custom = ![...IMAGE_SIZES, ...VIDEO_SIZES].some(([w, h]) => w === value.width && h === value.height);
  return (
    <div className="space-y-3">
      <div>
        <div className="mb-1 flex items-center justify-between">
          <span className="text-xs font-medium text-zinc-600">Workload: {video ? "a video model" : "an image model"}</span>
          {loading && <span className="text-[11px] text-zinc-400">checking…</span>}
        </div>
        <div className="space-y-0.5 text-[11px] text-zinc-500">
          {sizing?.error && <div className="text-amber-700">Model: {sizing.error}</div>}
          {m && (
            <div>
              <span className="font-mono">{m.pipeline ?? m.model_type}</span> · weights {gib(m.weights_bytes)} in bf16
              {m.stored_bytes && m.stored_bytes !== m.weights_bytes && <span className="text-zinc-400"> ({gib(m.stored_bytes)} as stored: parts in float32)</span>}
              {m.components && Object.keys(m.components).length > 0 && (
                <span className="text-zinc-400"> ({Object.entries(m.components).map(([k, v]) => `${k} ${gib(v)}`).join(", ")})</span>
              )}
            </div>
          )}
          <div className="flex flex-wrap items-center gap-2">
            {sizing?.card ? <span>{sizing.card.kind === "host" ? "Memory" : "Card"}: {sizing.card.label}, {gib(sizing.card.memory_bytes)}</span> : <span className="text-amber-700">Card not known for this target:</span>}
            <label className="flex items-center gap-1">
              {sizing?.card ? "override" : "memory"}
              <input className="w-16 rounded border border-zinc-200 px-1 py-0.5" type="number" min={1} placeholder="GiB" value={cardGib} onChange={(e) => setCardGib(e.target.value)} />
              GiB
            </label>
            {left != null && (left >= 0
              ? <span className="text-emerald-700">· the weights fit, {gib(left)} left for the activations at this size</span>
              : <span className="text-rose-700">· the weights do not fit: try fp8 quantization, or a framework note to offload</span>)}
          </div>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-4">
        <Field label="Makes" className="sm:col-span-2">
          <Segmented
            value={video ? "video" : "image"}
            onChange={(v) => onChange(v === "video" ? { frames: value.frames > 1 ? value.frames : 49, width: 832, height: 480 } : { frames: 1, width: 1024, height: 1024 })}
            options={[{ value: "image", label: "Image" }, { value: "video", label: "Video" }]}
          />
        </Field>
        <Field label="Steps" hint="Denoising steps; X-Forge's default 28.">
          <Input type="number" min={1} value={value.steps} onChange={(e) => onChange({ steps: Math.max(1, Number(e.target.value) || 1) })} />
        </Field>
        {video ? (
          <Field label="Frames" hint={fitsFrames(value.frames) ? "Video models take 4k+1 frames: 49, 81, 121." : `Video models round this up (e.g. to ${value.frames + (4 - ((value.frames - 1) % 4))}); the run records what it made.`}>
            <Input type="number" min={2} value={value.frames} onChange={(e) => onChange({ frames: Math.max(2, Number(e.target.value) || 2) })} />
          </Field>
        ) : (
          <Field label="Batch" hint="Images per generation.">
            <Input type="number" min={1} value={value.batch} onChange={(e) => onChange({ batch: Math.max(1, Number(e.target.value) || 1) })} />
          </Field>
        )}
        <Field label="Size (width × height)" className="sm:col-span-4" hint={`The size sets the shapes every kernel runs at; another size is another run. ${tokensHint(value)}`}>
          <div className="flex flex-wrap items-center gap-2">
            <Segmented
              value={custom ? "custom" : `${value.width}x${value.height}`}
              onChange={(v) => { if (v !== "custom") { const [w, h] = v.split("x").map(Number); onChange({ width: w, height: h }); } }}
              options={[...(video ? VIDEO_SIZES : IMAGE_SIZES).map(([w, h, label]) => ({ value: `${w}x${h}`, label })), { value: "custom", label: "Custom", disabled: !custom }]}
            />
            <Input className="w-20" type="number" min={16} step={16} value={value.width} onChange={(e) => onChange({ width: Math.max(16, Number(e.target.value) || 16) })} />
            <span className="text-zinc-400">×</span>
            <Input className="w-20" type="number" min={16} step={16} value={value.height} onChange={(e) => onChange({ height: Math.max(16, Number(e.target.value) || 16) })} />
          </div>
        </Field>
        <Field label="Prompt" className="sm:col-span-4" hint="Part of what the run measures. Empty: X-Forge's default prompt, so runs of the same model compare.">
          <Input placeholder={visionPrompt ?? "X-Forge's default prompt"} value={value.prompt} onChange={(e) => onChange({ prompt: e.target.value })} />
        </Field>
        <Field label="Negative prompt" className="sm:col-span-4" hint="Only for a pipeline that takes one; leave empty otherwise.">
          <Input value={value.negative} onChange={(e) => onChange({ negative: e.target.value })} />
        </Field>
      </div>

      <StartFrom value={value} onChange={onChange} required={takesImage} video={video} />
    </div>
  );
}

/** The image the model starts from: an image, or one frame of a video, picked here. */
function StartFrom({ value, onChange, required, video }: {
  value: VisionFields; onChange: (p: Partial<VisionFields>) => void; required: boolean; video: boolean;
}) {
  const [clip, setClip] = useState<{ file: File; url: string } | null>(null);
  const [path, setPath] = useState("");
  const player = useRef<HTMLVideoElement>(null);
  const [at, setAt] = useState(0);
  useEffect(() => () => { if (clip) URL.revokeObjectURL(clip.url); }, [clip]);

  const uploadImage = useMutation({
    mutationFn: async (f: { file: File; w?: number; h?: number; url: string }) => ({ ...(await api.uploadInput(f.file, "image")), ...f }),
    onSuccess: (g) => onChange({ image: { path: g.path, name: g.name, url: g.url, w: g.w, h: g.h } }),
  });
  const uploadVideo = useMutation({ mutationFn: (f: File) => api.uploadInput(f, "video") });

  const pickFile = async (file: File) => {
    if (file.type.startsWith("video/") || /\.(mp4|mov|webm|mkv)$/i.test(file.name)) {
      setClip({ file, url: URL.createObjectURL(file) });
      return;
    }
    const url = URL.createObjectURL(file);
    const img = new window.Image();
    img.onload = () => uploadImage.mutate({ file, w: img.naturalWidth, h: img.naturalHeight, url });
    img.onerror = () => uploadImage.mutate({ file, url });
    img.src = url;
    onChange({ video: null });
  };

  // The frame under the scrubber, drawn at the video's own size, as a PNG the run starts from.
  const useFrame = async () => {
    const v = player.current;
    if (!v || !clip) return;
    const canvas = document.createElement("canvas");
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
    canvas.getContext("2d")!.drawImage(v, 0, 0);
    const blob: Blob | null = await new Promise((r) => canvas.toBlob(r, "image/png"));
    if (!blob) return;
    const stem = clip.file.name.replace(/\.[^.]+$/, "");
    const time = Math.round(v.currentTime * 100) / 100;
    const frame = new File([blob], `${stem}-frame-${time.toFixed(2)}s.png`, { type: "image/png" });
    uploadImage.mutate({ file: frame, w: v.videoWidth, h: v.videoHeight, url: URL.createObjectURL(blob) });
    const kept = await uploadVideo.mutateAsync(clip.file);
    onChange({ video: { path: kept.path, name: kept.name, time } });
  };

  const sizeDiffers = value.image?.w && value.image?.h && (value.image.w !== value.width || value.image.h !== value.height);
  return (
    <div>
      <div className="mb-1 text-xs font-medium text-zinc-600">Start from an image {required ? "" : <span className="font-normal text-zinc-400">(optional)</span>}</div>
      <p className="mb-2 text-[11px] text-zinc-400">
        {required ? "This model edits an image or animates one: give it the image to start from." : video ? "For image-to-video: the first frame." : "For editing models: the image to edit."}
        {" "}An image, or a video: play it, stop at the frame you want, and use that frame. The run keeps the image (and the video it came from).
      </p>
      {required && !value.image && <div className="mb-2 rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-900 ring-1 ring-amber-200">This model needs an image to start from.</div>}

      {value.image ? (
        <div className="flex items-start gap-3 rounded-md p-2 ring-1 ring-zinc-200">
          {value.image.url ? <img src={value.image.url} alt="" className="h-20 w-auto max-w-[10rem] rounded object-contain ring-1 ring-zinc-200" /> : <ImageIcon className="h-8 w-8 text-zinc-300" />}
          <div className="min-w-0 flex-1 text-xs">
            <div className="truncate text-zinc-800">{value.image.name}</div>
            <div className="text-zinc-500">
              {value.image.w && value.image.h ? `${value.image.w}×${value.image.h} px` : "size not read"}
              {value.video && <> · frame at {value.video.time.toFixed(2)} s of {value.video.name}</>}
            </div>
            {sizeDiffers && (
              <div className="mt-1 flex items-center gap-2 text-amber-800">
                Its size sets the shapes the model runs at, and it is not {value.width}×{value.height}.
                <Button type="button" onClick={() => onChange({ width: Math.round(value.image!.w! / 16) * 16, height: Math.round(value.image!.h! / 16) * 16 })}>Use its size</Button>
              </div>
            )}
          </div>
          <button type="button" title="Remove" onClick={() => { onChange({ image: null, video: null }); setClip(null); }} className="text-zinc-400 hover:text-rose-600"><Trash2 className="h-4 w-4" /></button>
        </div>
      ) : clip ? (
        <div className="space-y-2 rounded-md p-2 ring-1 ring-zinc-200">
          <video ref={player} src={clip.url} controls muted className="max-h-72 w-full rounded bg-black" onTimeUpdate={(e) => setAt(e.currentTarget.currentTime)} />
          <div className="flex items-center gap-2 text-xs">
            <Film className="h-3.5 w-3.5 text-zinc-400" /> <span className="text-zinc-700">{clip.file.name}</span>
            <span className="text-zinc-500">· at {at.toFixed(2)} s</span>
            <Button type="button" variant="primary" loading={uploadImage.isPending || uploadVideo.isPending} onClick={useFrame}>Use this frame</Button>
            <Button type="button" variant="ghost" onClick={() => setClip(null)}>Choose another file</Button>
          </div>
        </div>
      ) : (
        <div
          className="flex flex-wrap items-center gap-2 rounded-md border border-dashed border-zinc-300 p-3"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files?.[0]; if (f) pickFile(f); }}
        >
          <span className="text-xs text-zinc-500">Drop an image or a video here, or</span>
          <input type="file" accept="image/png,image/jpeg,image/webp,image/bmp,video/mp4,video/quicktime,video/webm" className="text-xs"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) pickFile(f); e.target.value = ""; }} />
          <span className="text-[11px] text-zinc-400">or an image path on this machine:</span>
          <Input className="w-60" placeholder="/data/images/start.png" value={path} onChange={(e) => setPath(e.target.value)} />
          <Button type="button" disabled={!path.trim()} onClick={() => { onChange({ image: { path: path.trim(), name: path.trim().split("/").pop() || path.trim() }, video: null }); setPath(""); }}>Use</Button>
        </div>
      )}
      <div className="mt-1 empty:hidden"><ErrorBox error={uploadImage.error ?? uploadVideo.error} /></div>
    </div>
  );
}
