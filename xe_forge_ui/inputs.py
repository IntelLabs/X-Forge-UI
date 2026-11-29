"""The files a non-text run acts on: camera images, a robot state, and the arrays it returns.

A policy's capture is identified by the resolved paths of its inputs (X-Forge
``frontend/cli.py`` ``workload``), so the UI copies them into the run directory once, at
launch, and every attempt points X-Forge at those copies. The copies are named by the order
the policy takes them (``NN-<name>``): X-Forge sorts the paths for identity but hands them to
the agent in the order given, and the prefix keeps the two the same.

Nothing here imports numpy or PIL: images are recognised by their signature, and ``.npy``
files are read from their header, which is all a check and a small plot need.
"""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import struct
from pathlib import Path

IMAGES_DIR = Path("inputs") / "images"
VIDEOS_DIR = Path("inputs") / "videos"
STATE_STEM = Path("inputs") / "state"
STATE_SUFFIXES = (".npy", ".json")

_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"BM", "bmp"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
)


def image_kind(path: Path) -> str | None:
    """``png``, ``jpeg``, ``bmp``, ``gif`` or ``webp`` when the file starts like one."""
    try:
        with open(path, "rb") as f:
            head = f.read(16)
    except OSError:
        return None
    for sig, kind in _SIGNATURES:
        if head.startswith(sig):
            return kind
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def image_problem(path: str) -> str | None:
    p = Path(path).expanduser()
    if not p.is_file():
        return f"not found: {path}"
    if image_kind(p) is None:
        return f"{p.name}: not an image (PNG, JPEG, WebP, BMP or GIF)"
    return None


def video_kind(path: Path) -> str | None:
    """``mp4`` (an ISO media file: ``ftyp`` at offset 4), ``webm``/``mkv`` (EBML), or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError:
        return None
    if head[4:8] == b"ftyp":
        return "mp4"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    return None


def video_problem(path: str) -> str | None:
    p = Path(path).expanduser()
    if not p.is_file():
        return f"not found: {path}"
    if video_kind(p) is None:
        return f"{p.name}: not a video (MP4, MOV or WebM)"
    return None


def run_video(video: str | None, run_dir: Path) -> str | None:
    """Where the video a frame was taken from is kept in the run (for the record)."""
    if not video:
        return None
    return str(run_dir / VIDEOS_DIR / re.sub(r"^[0-9a-f]{12}-", "", Path(video).name))


def copy_video_into_run(video: str | None, run_dir: Path) -> None:
    dst = run_video(video, run_dir)
    if video and dst and not Path(dst).exists():
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(video).expanduser(), dst)


# --- .npy -----------------------------------------------------------------------------------

_DTYPES = {"f4": ("f", 4), "f8": ("d", 8), "f2": ("e", 2), "i4": ("i", 4), "i8": ("q", 8),
           "i2": ("h", 2), "i1": ("b", 1), "u1": ("B", 1), "u2": ("H", 2), "u4": ("I", 4),
           "u8": ("Q", 8), "b1": ("?", 1)}


def npy_header(path: Path) -> dict:
    """``{descr, fortran_order, shape, offset}`` of a ``.npy`` file; ValueError otherwise."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic[:6] != b"\x93NUMPY":
            raise ValueError("not a .npy file")
        major = magic[6]
        size_bytes = 2 if major == 1 else 4
        raw = f.read(size_bytes)
        if len(raw) != size_bytes:
            raise ValueError("truncated .npy header")
        n = struct.unpack("<H" if size_bytes == 2 else "<I", raw)[0]
        text = f.read(n).decode("latin1")
    try:
        h = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        raise ValueError("unreadable .npy header") from None
    if not isinstance(h, dict) or not {"descr", "fortran_order", "shape"} <= set(h):
        raise ValueError("unreadable .npy header")
    h["offset"] = 8 + size_bytes + n
    return h


def read_npy(path: Path, limit: int = 1 << 16) -> dict:
    """``{dtype, shape, values}``: a C-order numeric array, values flattened, at most
    ``limit`` of them (``truncated`` says so). ValueError for anything else."""
    h = npy_header(path)
    descr = str(h["descr"])
    order, code = descr[0], descr[1:]
    if code not in _DTYPES or order not in "<>|=":
        raise ValueError(f"dtype {descr} is not read here")
    if h["fortran_order"]:
        raise ValueError("Fortran-order arrays are not read here")
    shape = tuple(int(d) for d in h["shape"])
    count = math.prod(shape) if shape else 1
    fmt, width = _DTYPES[code]
    take = min(count, limit)
    with open(path, "rb") as f:
        f.seek(h["offset"])
        data = f.read(take * width)
    if len(data) < take * width:
        raise ValueError("the file is shorter than its header says")
    endian = ">" if order == ">" else "<"
    values = [float(v) for v in struct.unpack(f"{endian}{take}{fmt}", data)]
    return {"dtype": descr, "shape": list(shape), "values": values, "truncated": take < count}


def _numbers(v) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    return isinstance(v, list) and bool(v) and all(_numbers(x) for x in v)


def state_problem(path: str) -> str | None:
    """Why the robot state would not load as ``.npy`` or a JSON list of numbers, or None."""
    p = Path(path).expanduser()
    if not p.is_file():
        return f"not found: {path}"
    if p.suffix.lower() == ".npy":
        try:
            read_npy(p, limit=1)
        except (OSError, ValueError) as e:
            return f"{p.name}: {e}"
        return None
    if p.suffix.lower() == ".json":
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            return f"{p.name}: not valid JSON"
        if isinstance(data, dict):  # {"state": [...]} or named parts, each a list of numbers
            ok = bool(data) and all(_numbers(v) for v in data.values())
        else:
            ok = _numbers(data)
        return None if ok else f"{p.name}: a list of numbers, or an object of such lists"
    return f"{p.name}: a .npy or .json file"


# --- the copies in the run --------------------------------------------------------------------

def shown_name(path: str) -> str:
    """A file's name as a person gave it: an upload is kept as <sha12>-<name>."""
    return re.sub(r"^[0-9a-f]{12}-", "", Path(path).name)


def run_images(images: list[str], run_dir: Path) -> list[str]:
    """Where each image lives in the run: ``inputs/images/NN-<name>``, in the order given."""
    # an upload is kept as <sha12>-<name>; the run's copy is named by its order and its own name
    return [str(run_dir / IMAGES_DIR / f"{i:02d}-{re.sub(r'^[0-9a-f]{12}-', '', Path(p).name)}")
            for i, p in enumerate(images, 1)]


def run_state(state: str | None, run_dir: Path) -> str | None:
    if not state:
        return None
    suffix = Path(state).suffix.lower()
    return str(run_dir / STATE_STEM.with_suffix(suffix if suffix in STATE_SUFFIXES else ".npy"))


def copy_into_run(images: list[str], state: str | None, run_dir: Path) -> None:
    """Copy the inputs to where ``run_images`` / ``run_state`` say. An existing copy is kept:
    a resume must find the very files the capture was made with."""
    for src, dst in zip(images, run_images(images, run_dir)):
        d = Path(dst)
        if not d.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(src).expanduser(), d)
    dst = run_state(state, run_dir)
    if state and dst and not Path(dst).exists():
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(state).expanduser(), dst)
