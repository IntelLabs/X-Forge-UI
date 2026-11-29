// What a run executes on, in words a person picks by: X-Forge's --device (xpu, cpu, cuda, :N)
// and the kernel languages that fit each.

export type DeviceKind = "xpu" | "cpu" | "cuda";

export const DEVICE_KINDS: { value: DeviceKind; label: string; hint: string }[] = [
  { value: "xpu", label: "Intel GPU", hint: "Arc / Data Center GPU; profiled with unitrace" },
  { value: "cpu", label: "CPU", hint: "the host's cores; profiled with perf" },
  { value: "cuda", label: "NVIDIA GPU", hint: "kernels only" },
];

export const kindOf = (device: string | null | undefined): DeviceKind =>
  ((device || "xpu").split(":")[0] as DeviceKind) || "xpu";

export const isHost = (device: string | null | undefined) => kindOf(device) === "cpu";

/** "Intel GPU", "Intel GPU 1", "CPU". */
export function deviceLabel(device: string | null | undefined): string {
  const [kind, index] = (device || "xpu").split(":");
  const label = DEVICE_KINDS.find((d) => d.value === kind)?.label ?? kind;
  return index ? `${label} ${index}` : label;
}

// The kernel languages each device runs (X-Forge's support matrix: CPU takes C++ and SYCL).
export const DSLS: { value: string; label: string; devices: DeviceKind[] }[] = [
  { value: "sycl", label: "SYCL", devices: ["xpu", "cpu"] },
  { value: "triton", label: "Triton", devices: ["xpu", "cuda"] },
  { value: "cpp", label: "C++ (CPU)", devices: ["cpu"] },
  { value: "cuda", label: "CUDA", devices: ["cuda"] },
];

export const dslsFor = (device: string | null | undefined) => DSLS.filter((d) => d.devices.includes(kindOf(device)));

/** The language a device starts with: C++ on a CPU, else the given default when it fits. */
export function defaultDsl(device: string | null | undefined, fallback: string): string {
  const fits = dslsFor(device);
  if (isHost(device)) return "cpp";
  return fits.some((d) => d.value === fallback) ? fallback : fits[0]?.value ?? fallback;
}
