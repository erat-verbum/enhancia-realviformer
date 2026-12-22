#!/usr/bin/env python3
"""Upscale a DVD MKV with RealViformer and encode the result as AV1.

The input video's square-pixel display geometry is detected, static black bars
are removed from model computation, and the active picture is streamed through
the fastest validated raw RealViformer path (no pre-cleaning): active-area crop,
streaming recurrent inference with chunked SPyNet flow batches, fp16 autocast,
and torch.compile on the per-frame step.  By default (`--input-pixels native`),
non-square-SAR sources feed their native storage active pixels directly to
RealViformer and resize the 4x model output to the square-pixel display canvas,
avoiding any pre-model SAR resample.  Use `--input-pixels square` for the
previous square-pixel pre-normalization path.  The output restores the
original bars to black in a full source-derived canvas scaled by the selected
mode.  Interlaced sources are
deinterlaced with bwdif before scaling/cropping.  The model output is piped
directly into libsvtav1 (preset 3, crf 32, tune=0:enable-variance-boost=1) as
10-bit yuv420p10le.  All non-video streams, chapters, attachments, and tags
from the original MKV are copied into the final output with mkvmerge.

Film grain synthesis (AV1 FGS) is enabled by default using the fixed authored
grav1synth preset "Classic35" (Fujifilm Eterna 250D).  Select another preset
via --grain-preset NAME, or disable grain with --grain-preset None.

Usage:
    .venv/bin/python dvd_upscale.py INPUT.mkv --mode 4x
    .venv/bin/python dvd_upscale.py INPUT.mkv --mode 4x --grain-preset Classic35-1
    .venv/bin/python dvd_upscale.py INPUT.mkv --mode 4x --grain-preset None
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Automatically use a repository/sibling virtualenv when invoked with another
# Python interpreter, before importing the heavy ML dependencies.
if __name__ == "__main__" and not os.environ.get("_REALVIFORMER_DVD_UPSCALE_VENV"):
    _script = Path(__file__).resolve()
    for _venv in (ROOT / ".venv/bin/python"):
        if _venv.is_file() and Path(sys.executable).resolve() != _venv.resolve():
            os.environ["_REALVIFORMER_DVD_UPSCALE_VENV"] = "1"
            os.execv(str(_venv), [str(_venv), str(_script), *sys.argv[1:]])

os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".cache/inductor"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from archs.arch_util import flow_warp  # noqa: E402
from archs.realviformer_arch import RealViformer, scale_qk_convs  # noqa: E402
from archs.triton_ops import (  # noqa: E402
    finalize_output,
    make_base_tables,
    set_prefer_channels_last,
    triton_available,
)

MODE_SUFFIX = {
    "4x": "_realviformer_upscale_4x",
    "4x-2x": "_realviformer_upscale_4x-2x",
    "4x-3x": "_realviformer_upscale_4x-3x",
}
MODE_SCALE = {
    "4x": 4,
    "4x-2x": 2,
    "4x-3x": 3,
}
FLOW_CHUNK_FRAMES = 16
DEFAULT_WEIGHTS = ROOT / "weights" / "weights.pth"
GRAIN_PRESET_DIR = ROOT / "grain_presets" / "grav1synth"
DEFAULT_GRAIN_PRESET = "Classic35"
# Canonical grav1synth preset names -> unmodified grain table files (MIT).
GRAIN_PRESETS = {
    "Classic35": "Classic35_FJ_8543_VD.txt",
    "Classic35-1": "Classic35_FJ_8553_ET.txt",
    "Classic35-2": "Classic35_KD_5207_Vis3.txt",
    "Classic35-3": "Classic35_KD_5213_Vis3.txt",
    "Modern35": "Modern35_FJ_8543_VD.txt",
    "Modern35-1": "Modern35_FJ_8553_ET.txt",
    "Modern35-2": "Modern35_KD_5207_Vis3.txt",
    "Modern35-3": "Modern35_KD_5213_Vis3.txt",
    "16mm": "16mm_FJ_8543_VD.txt",
    "16mm-1": "16mm_FJ_8553_ET.txt",
    "16mm-2": "16mm_KD_5207_Vis3.txt",
    "16mm-3": "16mm_KD_5213_Vis3.txt",
    "Super8": "Super8.txt",
    "MaxMid": "M_MaxMid.txt",
}
GRAIN_PRESET_LOOKUP = {name.lower(): name for name in GRAIN_PRESETS}
STAGES = [
    "Analyze",
    "Geometry",
    "Load model",
    "Upscale + AV1",
    "Mux MKV",
    "Verify",
]
STANDARD_FPS = [
    Fraction(24000, 1001),
    Fraction(24, 1),
    Fraction(25, 1),
    Fraction(30000, 1001),
    Fraction(30, 1),
    Fraction(50, 1),
    Fraction(60000, 1001),
    Fraction(60, 1),
]


# ---------------------------------------------------------------------------
# Film grain presets (grav1synth format)
# ---------------------------------------------------------------------------

def parse_grain_preset_arg(value: str) -> str | None:
    """Parse --grain-preset NAME (case-insensitive) or None/off to disable."""
    raw = str(value).strip()
    if raw.lower() in ("none", "off", ""):
        return None
    canonical = GRAIN_PRESET_LOOKUP.get(raw.lower())
    if canonical is None:
        choices = ", ".join(GRAIN_PRESETS)
        raise argparse.ArgumentTypeError(
            f"unknown grain preset {value!r}; choose one of: {choices}, None"
        )
    return canonical


def grain_preset_path(name: str) -> Path:
    filename = GRAIN_PRESETS.get(name)
    if filename is None:
        raise RuntimeError(f"Unknown grain preset: {name}")
    return GRAIN_PRESET_DIR / filename


def parse_film_grain_table(path: Path) -> list[dict]:
    """Parse a filmgrn1 table into time segments with their text model lines."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Could not read film grain preset {path}: {exc}") from exc
    if not lines or lines[0].strip() != "filmgrn1":
        raise RuntimeError(f"Invalid film grain table header: {path}")
    segments: list[dict] = []
    model: dict[str, str] = {}
    current: dict | None = None
    tags = ("p", "sY", "sCb", "sCr", "cY", "cCb", "cCr")
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("E "):
            toks = line.split()
            if len(toks) < 6:
                raise RuntimeError(f"Malformed table entry in {path}: {line!r}")
            start, end = int(toks[1]), int(toks[2])
            apply_flag, seed, update = int(toks[3]), int(toks[4]), int(toks[5])
            if update:
                model = {}
            current = {
                "start": start, "end": end, "apply": apply_flag,
                "seed": seed, "update": update, "lines": dict(model),
            }
            segments.append(current)
        elif current is not None:
            tag = line.split(None, 1)[0]
            if tag in tags:
                current["lines"][tag] = line
                if current["update"]:
                    model[tag] = line
    if not segments:
        raise RuntimeError(f"Empty film grain table: {path}")
    return segments


def write_chunk_grain_table(
    preset_name: str, chunk_start_frame: int, output_path: Path,
) -> int:
    """Write a single-segment steady-state grain table for one chunk.

    grav1synth presets are multi-segment tables sampled over ~10 seconds; when
    applied to a feature film, the final infinite segment is what covers
    essentially the entire runtime.  Resumable chunk encoding starts a fresh
    encoder per chunk, so we use that final steady-state segment for every
    chunk (no time-segment restarts or zero-seed transitions at chunk starts).
    The initial seed advances by the same 3381-frame step SVT-AV1 uses, so the
    grain sequence continues smoothly across chunk boundaries.
    """
    source = grain_preset_path(preset_name)
    segments = parse_film_grain_table(source)
    last = segments[-1]
    if int(last["end"]) < 10**15:
        raise RuntimeError(f"Grain preset {preset_name} has no infinite final segment")
    base_seed = int(segments[0]["seed"]) & 0xffff
    if base_seed == 0:
        base_seed = 10956
    seed = base_seed
    for _ in range(max(int(chunk_start_frame), 0)):
        seed = (seed + 3381) & 0xffff
        if seed == 0:
            seed = (seed + 7391) & 0xffff
    if seed == 0:
        seed = 1
    tags = ("p", "sY", "sCb", "sCr", "cY", "cCb", "cCr")
    for tag in tags:
        if tag not in last["lines"]:
            raise RuntimeError(f"Grain preset {preset_name} is missing {tag} line")
    text = "\n".join([
        "filmgrn1",
        f"E 0 9223372036854775807 1 {seed} 1",
        *("  " + last["lines"][tag] for tag in tags),
    ]) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return seed


# ---------------------------------------------------------------------------
# Terminal timeline / progress display
# ---------------------------------------------------------------------------

class TimelineUI:
    def __init__(self) -> None:
        self.tty = sys.stdout.isatty()
        self.lock = threading.Lock()
        self.stage_index = -1
        self.stage_label = ""
        self.stage_start = 0.0
        self.total_start = time.monotonic()
        self.frames = 0
        self.start_frames = 0
        self.total_frames = 0
        self.extra = ""
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.last_non_tty = 0.0
        self.current_line_len = 0

    def start(self) -> None:
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _timeline_text(self) -> str:
        parts = []
        for i, name in enumerate(STAGES):
            if i < self.stage_index:
                parts.append(f"[{i + 1}✓ {name}]")
            elif i == self.stage_index:
                parts.append(f"[{i + 1}▶ {name}]")
            else:
                parts.append(f"[{i + 1} {name}]")
        return "Timeline: " + " → ".join(parts)

    def _clear_line(self) -> None:
        if self.tty and self.current_line_len:
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()
            self.current_line_len = 0

    def stage(self, index: int, label: str, total_frames: int = 0,
              start_frames: int = 0) -> None:
        with self.lock:
            self._clear_line()
            self.stage_index = index
            self.stage_label = label
            self.stage_start = time.monotonic()
            self.frames = start_frames
            self.start_frames = start_frames
            self.total_frames = total_frames
            self.extra = ""
            print(self._timeline_text(), flush=True)
            print(f"Stage {index + 1}/{len(STAGES)}: {label}", flush=True)

    def update(self, frames: int | None = None, total_frames: int | None = None,
               extra: str | None = None) -> None:
        with self.lock:
            if frames is not None:
                self.frames = max(self.frames, frames)
            if total_frames is not None:
                self.total_frames = total_frames
            if extra is not None:
                self.extra = extra

    def finish_stage(self, message: str = "") -> None:
        with self.lock:
            self._clear_line()
            elapsed = time.monotonic() - self.stage_start
            suffix = f" — {message}" if message else ""
            print(f"✓ {self.stage_label} ({format_duration(elapsed)}){suffix}", flush=True)

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
            self.thread = None
        self._clear_line()

    def _loop(self) -> None:
        while not self.stop_event.wait(0.5):
            self._render()

    def _render(self) -> None:
        with self.lock:
            if self.stage_index < 0:
                return
            now = time.monotonic()
            elapsed = now - self.stage_start
            total_elapsed = now - self.total_start
            if self.total_frames > 0:
                frames = min(self.frames, self.total_frames)
                frac = frames / self.total_frames if self.total_frames else 0.0
                done_this_run = frames - self.start_frames
                fps = (
                    done_this_run / elapsed
                    if elapsed > 0.5 and done_this_run > 0
                    else 0.0
                )
                eta = ((self.total_frames - frames) / fps) if fps > 0 else None
                bar_width = 28
                filled = int(max(0.0, min(1.0, frac)) * bar_width)
                bar = "█" * filled + "░" * (bar_width - filled)
                eta_text = format_duration(eta) if eta is not None else "--:--:--"
                fps_text = f"{fps:.2f}" if fps > 0 else "--"
                progress = (
                    f"Progress: [{bar}] {frac * 100:5.1f}% | "
                    f"{frames}/{self.total_frames} frames | "
                    f"Stage FPS: {fps_text} | Elapsed: {format_duration(total_elapsed)} | "
                    f"ETA: {eta_text}"
                )
            else:
                spinner = "|/-\\"[int(now * 4) % 4]
                progress = (
                    f"Progress: [{spinner}] {self.stage_label} | "
                    f"Elapsed: {format_duration(total_elapsed)} | Stage FPS: n/a"
                )
            if self.extra:
                progress += f" | {self.extra}"
            if self.tty:
                sys.stdout.write("\r\x1b[2K" + progress)
                sys.stdout.flush()
                self.current_line_len = len(progress)
            elif now - self.last_non_tty >= 15.0:
                print(progress, flush=True)
                self.last_non_tty = now


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "--:--:--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Probing and geometry
# ---------------------------------------------------------------------------

@dataclass
class MediaInfo:
    path: Path
    width: int
    height: int
    sar: Fraction
    disp_width: int
    disp_height: int
    fps: Fraction
    fps_source: str
    packets: int
    video_duration: float
    video_start: float
    duration: float
    size: int
    codec: str
    pix_fmt: str
    field_order: str
    color_range: str
    color_space: str
    video_index: int
    streams: list[dict]
    format_tags: dict


def _needs_deinterlace(media: MediaInfo) -> bool:
    order = media.field_order.strip().lower()
    return order in {"tt", "bb", "tb", "bt"} or "interlac" in order


@dataclass
class Geometry:
    display_w: int
    display_h: int
    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    active_aspect: float
    note: str


def _parse_fraction(value: str | None) -> Fraction | None:
    if not value or value in ("N/A", "0/0", "0:1"):
        return None
    try:
        return Fraction(value.replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return None


def _parse_tag_duration(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parts = value.split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        return float(value)
    except ValueError:
        return None


def _probe_json(path: Path, count_packets: bool) -> dict:
    cmd = ["ffprobe", "-v", "error"]
    if count_packets:
        cmd.append("-count_packets")
    cmd += [
        "-show_entries",
        "stream=index,codec_type,codec_name,width,height,sample_aspect_ratio,"
        "display_aspect_ratio,r_frame_rate,avg_frame_rate,pix_fmt,field_order,"
        "start_time,duration,nb_read_packets,nb_frames,color_range,color_space,"
        "color_transfer,color_primaries,"
        "channels,channel_layout:stream_tags=DURATION,DURATION-eng,"
        "NUMBER_OF_FRAMES,NUMBER_OF_FRAMES-eng:format=duration,start_time,size,"
        "bit_rate:format_tags=title,creation_time,encoder",
        "-of", "json", str(path),
    ]
    return json.loads(subprocess.check_output(cmd, text=True))


def probe_media(path: Path) -> MediaInfo:
    data = _probe_json(path, count_packets=True)
    streams = data.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise RuntimeError(f"No video stream found in {path}")
    v = video_streams[0]
    width, height = int(v["width"]), int(v["height"])
    sar = _parse_fraction(v.get("sample_aspect_ratio")) or Fraction(1, 1)
    disp_w = int(round(width * sar))
    if disp_w % 2:
        disp_w += 1 if disp_w > width else -1
    disp_h = height

    tags = v.get("tags", {})
    packets = int(v.get("nb_read_packets") or v.get("nb_frames") or 0)
    vdur = _parse_tag_duration(v.get("duration"))
    for key, value in tags.items():
        if key.startswith("DURATION"):
            vdur = _parse_tag_duration(str(value))
            break
    fmt_duration = float(data.get("format", {}).get("duration") or 0.0)
    vstart = float(v.get("start_time") or 0.0)
    if vdur:
        # MKV DURATION tags include the track start delay; use content span.
        vdur = max(vdur - max(vstart, 0.0), 0.001)
    elif fmt_duration:
        vdur = max(fmt_duration - max(vstart, 0.0), 0.001)
    if not packets:
        packets = int(round((vdur or fmt_duration) * 25.0))

    fps_candidates: list[tuple[Fraction, str]] = []
    if packets and vdur and vdur > 0:
        fps_candidates.append((
            Fraction(packets, 1) / Fraction(str(vdur)).limit_denominator(10**6),
            f"packets/video-duration ({packets}/{vdur:.3f}s)",
        ))
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = v.get(key)
        if raw:
            try:
                num, den = raw.split("/")
                if float(den) != 0:
                    fps_candidates.append((Fraction(int(num), int(den)), key))
            except (ValueError, ZeroDivisionError):
                pass
    fps = None
    fps_source = ""
    for candidate, source in fps_candidates:
        best = min(STANDARD_FPS, key=lambda item: abs(float(item) - float(candidate)) / float(item))
        if abs(float(best) - float(candidate)) / float(best) <= 0.02:
            fps = best
            fps_source = f"{source} effective={float(candidate):.6f} snapped={best}"
            break
        if fps is None:
            fps = candidate.limit_denominator(1001)
            fps_source = f"{source} effective={float(candidate):.6f}"
    if fps is None:
        fps = Fraction(25, 1)
        fps_source = "fallback"

    return MediaInfo(
        path=path,
        width=width,
        height=height,
        sar=sar,
        disp_width=disp_w,
        disp_height=disp_h,
        fps=fps,
        fps_source=fps_source,
        packets=packets,
        video_duration=float(vdur or fmt_duration),
        video_start=vstart,
        duration=fmt_duration,
        size=int(data.get("format", {}).get("size") or path.stat().st_size),
        codec=str(v.get("codec_name", "")),
        pix_fmt=str(v.get("pix_fmt", "")),
        field_order=str(v.get("field_order", "")),
        color_range=str(v.get("color_range", "")),
        color_space=str(v.get("color_space", "")),
        video_index=int(v.get("index", 0)),
        streams=streams,
        format_tags=dict(data.get("format", {}).get("tags", {})),
    )


def _round_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def _sample_luma(path: Path, media: MediaInfo) -> tuple[list[float], list[float]]:
    """Decode a few seek samples at normalized display size and average luma."""
    rows_acc: list[list[float]] = []
    cols_acc: list[list[float]] = []
    # Seek to several positions across the feature; avoid the very first/last
    # frames which are often a black fade or credit card.
    span = max(media.video_duration - 1.0, 0.1)
    positions = [media.video_start + span * f for f in (0.12, 0.28, 0.5, 0.72, 0.88)]
    frame_bytes = media.disp_width * media.disp_height
    sample_filters = []
    if _needs_deinterlace(media):
        sample_filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
    sample_filters.append(
        f"scale={media.disp_width}:{media.disp_height}:flags=bicubic,format=gray"
    )
    sample_vf = ",".join(sample_filters)
    for t in positions:
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(t, 0.0):.3f}",
            "-i", str(path), "-map", "0:v:0", "-frames:v", "1",
            "-vf", sample_vf,
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
        try:
            raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            continue
        if len(raw) < frame_bytes:
            continue
        gray = np.frombuffer(raw[:frame_bytes], dtype=np.uint8).reshape(
            media.disp_height, media.disp_width
        ).astype(np.float32)
        rows_acc.append(gray.mean(axis=1).tolist())
        cols_acc.append(gray.mean(axis=0).tolist())
    if not rows_acc:
        return [], []

    # Median across samples keeps static black bars at zero while real picture
    # rows/columns stay visible even if one sample is a dark scene.  This
    # mirrors the exact active-box detection used by scripts/fast_4x.py.
    rows = np.median(np.asarray(rows_acc, dtype=np.float32), axis=0).tolist()
    cols = np.median(np.asarray(cols_acc, dtype=np.float32), axis=0).tolist()
    return rows, cols


def detect_geometry(path: Path, media: MediaInfo) -> Geometry:
    rows, cols = _sample_luma(path, media)
    disp_w, disp_h = media.disp_width, media.disp_height
    threshold = 0.5
    if rows:
        ys = [i for i, value in enumerate(rows) if value > threshold]
        xs = [i for i, value in enumerate(cols) if value > threshold]
    else:
        ys, xs = [], []
    if not ys or not xs:
        return Geometry(disp_w, disp_h, 0, 0, disp_w, disp_h,
                        disp_w / max(disp_h, 1), "no-sample/full frame")

    ay0, ay1 = ys[0], ys[-1] + 1
    ax0, ax1 = xs[0], xs[-1] + 1
    crop_w = max(1, min(ax1, disp_w) - max(ax0, 0))
    crop_h = max(1, min(ay1, disp_h) - max(ay0, 0))
    crop_x = max(0, min(ax0, disp_w - 1))
    crop_y = max(0, min(ay0, disp_h - 1))
    crop_w = min(crop_w, disp_w - crop_x)
    crop_h = min(crop_h, disp_h - crop_y)
    note = (
        f"active picture cols {crop_x}-{crop_x + crop_w} ({crop_w}px), "
        f"rows {crop_y}-{crop_y + crop_h} ({crop_h}px); "
        f"bars left/right/top/bottom="
        f"{crop_x}/{disp_w - (crop_x + crop_w)}/"
        f"{crop_y}/{disp_h - (crop_y + crop_h)}"
    )
    return Geometry(
        display_w=disp_w, display_h=disp_h,
        crop_x=crop_x, crop_y=crop_y, crop_w=crop_w, crop_h=crop_h,
        active_aspect=crop_w / max(crop_h, 1), note=note,
    )


@dataclass
class Layout:
    mode: str
    mode_scale: int
    input_w: int          # decoded active crop width (storage pixels if native-anamorphic)
    input_h: int          # decoded active crop height (storage pixels if native-anamorphic)
    pad_w: int            # reflect padding added to make model input divide by 4
    pad_h: int
    model_w: int          # padded RealViformer input width (divisible by 4)
    model_h: int          # padded RealViformer input height
    model_out_w: int      # cropped 4x model output width (writer input width)
    model_out_h: int      # cropped 4x model output height (writer input height)
    output_w: int         # full source-derived canvas width for this mode
    output_h: int         # full source-derived canvas height for this mode
    active_w: int         # final canvas active width for this mode
    active_h: int         # final canvas active height for this mode
    pad_x: int            # final canvas active left offset (crop_x * mode_scale)
    pad_y: int            # final canvas active top offset (crop_y * mode_scale)
    vf_chain: str
    input_pixels: str = "square"
    decode_native: bool = False
    decode_crop_x: int = 0
    decode_crop_y: int = 0
    decode_crop_w: int = 0
    decode_crop_h: int = 0


def _map_display_span_to_storage(start: int, size: int,
                                 storage_dim: int, display_dim: int) -> tuple[int, int]:
    if storage_dim == display_dim:
        return start, size
    x0 = int(round(start * storage_dim / display_dim))
    x1 = int(round((start + size) * storage_dim / display_dim))
    x0 = max(0, min(storage_dim - 1, x0))
    x1 = max(x0 + 1, min(storage_dim, x1))
    return x0, x1 - x0


def build_layout(mode: str, geom: Geometry,
                 media: MediaInfo | None = None,
                 input_pixels: str = "square") -> Layout:
    """Choose RealViformer raster geometry and source-derived full-canvas scaling.

    ``input_pixels="native"`` feeds native storage active pixels for any
    non-square-SAR input and resizes the 4x result to the square-pixel display
    active target before canvas padding.  ``"square"`` pre-normalizes to
    square-pixel display pixels before the model.
    """
    if mode not in MODE_SCALE:
        raise ValueError(f"Unknown mode: {mode}")
    if input_pixels not in ("native", "square"):
        raise ValueError(f"Unknown input pixels mode: {input_pixels}")
    mode_scale = MODE_SCALE[mode]
    if geom.crop_w <= 0 or geom.crop_h <= 0:
        raise RuntimeError("Active crop geometry must be positive")

    use_native = bool(
        input_pixels == "native" and media is not None
        and (media.width != media.disp_width or media.height != media.disp_height)
    )
    if use_native:
        decode_x, decode_w = _map_display_span_to_storage(
            geom.crop_x, geom.crop_w, media.width, media.disp_width
        )
        decode_y, decode_h = _map_display_span_to_storage(
            geom.crop_y, geom.crop_h, media.height, media.disp_height
        )
        input_w, input_h = decode_w, decode_h
    else:
        decode_x, decode_y = geom.crop_x, geom.crop_y
        decode_w, decode_h = geom.crop_w, geom.crop_h
        input_w, input_h = geom.crop_w, geom.crop_h
    if input_w <= 0 or input_h <= 0:
        raise RuntimeError("Active crop geometry must be positive")

    # RealViformer has two 2x downsample stages, so the network raster must
    # divide by 4.  Pad the active crop reflectively (like fast_4x.py) instead
    # of resampling it; the padded border is removed from the output.
    pad_w = 0 if input_w % 4 == 0 else 4 - (input_w % 4)
    pad_h = 0 if input_h % 4 == 0 else 4 - (input_h % 4)
    model_w = input_w + pad_w
    model_h = input_h + pad_h

    # Every mode runs the native 4x model on the active source raster; 4x-2x
    # and 4x-3x Lanczos-downscale the model output to their final canvas.
    model_out_w = input_w * 4
    model_out_h = input_h * 4
    # The final canvas geometry is always the square-pixel display geometry.
    active_w = geom.crop_w * mode_scale
    active_h = geom.crop_h * mode_scale
    output_w = geom.display_w * mode_scale
    output_h = geom.display_h * mode_scale
    pad_x = geom.crop_x * mode_scale
    pad_y = geom.crop_y * mode_scale
    if output_w % 2 or output_h % 2:
        raise RuntimeError("Output canvas dimensions must be even")

    chain = ""
    if (active_w, active_h) != (model_out_w, model_out_h):
        chain += f"scale={active_w}:{active_h}:flags=lanczos,"
    if (active_w, active_h) != (output_w, output_h):
        chain += f"pad={output_w}:{output_h}:{pad_x}:{pad_y}:color=black,"
    chain += (
        "zscale=matrixin=gbr:matrix=709:range=limited,"
        "format=yuv420p10le,"
        "setparams=color_primaries=bt709:color_trc=bt709:"
        "colorspace=bt709:range=tv"
    )

    if pad_x < 0 or pad_y < 0:
        raise RuntimeError("invalid layout padding")
    if pad_x + active_w > output_w or pad_y + active_h > output_h:
        raise RuntimeError("invalid layout padding")

    return Layout(
        mode=mode, mode_scale=mode_scale,
        input_w=input_w, input_h=input_h,
        pad_w=pad_w, pad_h=pad_h,
        model_w=model_w, model_h=model_h,
        model_out_w=model_out_w, model_out_h=model_out_h,
        output_w=output_w, output_h=output_h,
        active_w=active_w, active_h=active_h,
        pad_x=pad_x, pad_y=pad_y,
        vf_chain=chain,
        input_pixels="native" if use_native else "square",
        decode_native=use_native,
        decode_crop_x=decode_x,
        decode_crop_y=decode_y,
        decode_crop_w=decode_w,
        decode_crop_h=decode_h,
    )


# ---------------------------------------------------------------------------
# Streaming input from ffmpeg (model-input RGB raster, compact uint8 batches)
# ---------------------------------------------------------------------------

def _decode_stderr_text(log_path: Path) -> str:
    try:
        return log_path.read_text(errors="replace")[-4000:]
    except OSError:
        return ""


def ffmpeg_frame_chunks(
    input_path: Path,
    media: MediaInfo,
    geom: Geometry,
    layout: Layout,
    temp_dir: Path,
    chunk_frames: int = FLOW_CHUNK_FRAMES,
    on_decode_error=None,
    start_frame: int = 0,
    max_frames: int | None = None,
    seek_time: float | None = None,
):
    """Yield compact [1,F,3,H,W] uint8 RGB tensors at the native active size."""
    fps_text = f"{media.fps.numerator}/{media.fps.denominator}"
    filters = [f"fps={fps_text}"]
    # bwdif must run before trim/setpts: those filters drop the interlaced frame
    # metadata, after which bwdif becomes a no-op even with deint=all.
    if _needs_deinterlace(media):
        filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
    if start_frame > 0 or max_frames is not None:
        trim_end = (
            f":end_frame={start_frame + max_frames}"
            if max_frames is not None else ""
        )
        filters.append(f"trim=start_frame={start_frame}{trim_end}")
        filters.append("setpts=PTS-STARTPTS")
    if layout.decode_native:
        # Feed native anamorphic storage pixels to the model; the writer later
        # resizes the 4x model output to the square-pixel display target.
        filters.append("format=rgb24")
        filters.append(
            f"crop={layout.decode_crop_w}:{layout.decode_crop_h}:"
            f"{layout.decode_crop_x}:{layout.decode_crop_y}"
        )
    else:
        filters.append(f"scale={media.disp_width}:{media.disp_height}:flags=bicubic")
        # Convert to RGB before cropping so exact (possibly odd) active-box edges
        # are preserved without yuv420 chroma-alignment constraints.
        filters.append("format=rgb24")
        filters.append(f"crop={geom.crop_w}:{geom.crop_h}:{geom.crop_x}:{geom.crop_y}")
    vf = ",".join(filters)
    err_log = temp_dir / (
        f"ffmpeg_decode_{start_frame}.log"
        if seek_time is None else f"ffmpeg_decode_seek_{seek_time:.3f}.log"
    )
    cmd = ["ffmpeg", "-y", "-v", "error", "-nostdin"]
    if seek_time is not None:
        cmd += ["-ss", f"{seek_time:.6f}"]
    cmd += [
        "-i", str(input_path),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    err_file = open(err_log, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=err_file)
    frame_bytes = layout.input_w * layout.input_h * 3
    stream = proc.stdout
    assert stream is not None
    frames_read = 0

    try:
        while True:
            if max_frames is not None and frames_read >= max_frames:
                break
            take = chunk_frames
            if max_frames is not None:
                take = min(take, max_frames - frames_read)
            raw_frames: list[bytes] = []
            for _ in range(take):
                data = stream.read(frame_bytes)
                if not data:
                    break
                while len(data) < frame_bytes:
                    more = stream.read(frame_bytes - len(data))
                    if not more:
                        break
                    data += more
                if len(data) < frame_bytes:
                    break
                raw_frames.append(data)
            if not raw_frames:
                break
            frames_read += len(raw_frames)
            array = np.stack([
                np.frombuffer(raw, dtype=np.uint8).reshape(
                    layout.input_h, layout.input_w, 3
                )
                for raw in raw_frames
            ], axis=0)
            # [F,H,W,3] -> [1,F,3,H,W]
            tensor = (
                torch.from_numpy(array)
                .permute(0, 3, 1, 2)
                .contiguous()
                .unsqueeze(0)
            )
            yield tensor
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        proc.wait()
        err_file.close()
        if proc.returncode not in (0, None) and on_decode_error is not None:
            on_decode_error(_decode_stderr_text(err_log))


_KEYFRAME_CACHE: dict[tuple[str, int], list[tuple[int, float]]] = {}


def _video_keyframes(input_path: Path) -> list[tuple[int, float]]:
    key = (str(input_path), input_path.stat().st_size)
    cached = _KEYFRAME_CACHE.get(key)
    if cached is not None:
        return cached
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags", "-of", "json",
        str(input_path),
    ], text=True)
    packets = json.loads(raw).get("packets", [])
    result: list[tuple[int, float]] = []
    for index, packet in enumerate(packets):
        if "K" in str(packet.get("flags", "")):
            try:
                result.append((index, float(packet.get("pts_time"))))
            except (TypeError, ValueError):
                pass
    _KEYFRAME_CACHE[key] = result
    return result


def _keyframe_seek_time(input_path: Path, target_frame: int,
                        min_pre_roll: int = 16) -> float | None:
    """Choose an input-seek timestamp at or before target_frame pre-roll."""
    if target_frame <= 0:
        return None
    keyframes = _video_keyframes(input_path)
    if not keyframes:
        return None
    cutoff = max(0, target_frame - min_pre_roll)
    before_cutoff = [kf for kf in keyframes if kf[0] <= cutoff]
    if before_cutoff:
        idx, pts = before_cutoff[-1]
    else:
        before_target = [kf for kf in keyframes if kf[0] <= target_frame]
        if not before_target:
            return None
        idx, pts = before_target[-1]
    if idx <= 0 or idx >= target_frame:
        return None
    return pts


def _open_aligned_seek_stream(
    input_path: Path,
    media: MediaInfo,
    geom: Geometry,
    layout: Layout,
    temp_dir: Path,
    key_time: float,
    prev_active_u8: torch.Tensor,
    on_decode_error=None,
    max_scan_frames: int = 256,
):
    """Open ffmpeg at a keyframe and drop frames through prev_active_u8.

    This aligns the remainder of the stream to the exact saved frame boundary
    despite container/fps/bwdif seek behavior.  The next yielded frame is the
    first frame after ``prev_active_u8``.
    """
    raw = ffmpeg_frame_chunks(
        input_path, media, geom, layout, temp_dir,
        chunk_frames=FLOW_CHUNK_FRAMES,
        on_decode_error=on_decode_error,
        start_frame=0,
        max_frames=None,
        seek_time=key_time,
    )
    buffered = []
    found = False
    seen = 0
    try:
        for batch in raw:
            n = int(batch.shape[1])
            for j in range(n):
                seen += 1
                if torch.equal(batch[0, j], prev_active_u8):
                    tail = batch[:, j + 1:]
                    if int(tail.shape[1]) > 0:
                        buffered.append(tail)
                    found = True
                    break
            if found or seen >= max_scan_frames:
                break
    except BaseException:
        try:
            raw.close()
        except Exception:
            pass
        raise
    if not found:
        try:
            raw.close()
        except Exception:
            pass
        raise RuntimeError("seek alignment failed")

    def aligned_gen():
        try:
            for item in buffered:
                yield item
            yield from raw
        finally:
            try:
                raw.close()
            except Exception:
                pass

    return aligned_gen()


class _PrefetchChunks:
    """Bounded background prefetch for the ffmpeg input batch iterator."""

    def __init__(self, source, maxsize: int = 2) -> None:
        self.source = source
        self.queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        self._closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        sentinel = object()
        try:
            for item in self.source:
                while not self.stop_event.is_set():
                    try:
                        self.queue.put(("item", item), timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if self.stop_event.is_set():
                    break
            kind = sentinel
        except BaseException as exc:
            self.error = exc
            kind = ("error", exc)
        finally:
            try:
                self.source.close()
            except Exception:
                pass
        if kind is sentinel:
            kind = ("done", None)
        while not self.stop_event.is_set():
            try:
                self.queue.put(kind, timeout=0.1)
                break
            except queue.Full:
                continue

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            try:
                kind, value = self.queue.get(timeout=0.1)
            except queue.Empty:
                if self.thread.is_alive():
                    continue
                if self.error is not None:
                    raise self.error
                raise StopIteration
            if kind == "item":
                return value
            if kind == "error":
                raise value
            raise StopIteration

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.queue.put_nowait(("done", None))
        except queue.Full:
            pass
        self.thread.join(timeout=10.0)


# ---------------------------------------------------------------------------
# Direct model -> streaming AV1 writer
# ---------------------------------------------------------------------------

class AV1Writer:
    """Pipe one resumable chunk's model frames into AV1 asynchronously.

    With no grain table this preserves the direct ffmpeg/libsvtav1 command.
    With a fixed FGS grain table, ffmpeg preprocesses RGB48 to 10-bit YUV Y4M,
    SvtAv1EncApp encodes with --fgs-table, and ffmpeg remuxes the IVF stream
    into the chunk Matroska.
    """

    accepts_cuda_chunks = True

    def __init__(
        self,
        output_path: Path,
        layout: Layout,
        fps: Fraction,
        ui: TimelineUI,
        *,
        skip_frames: int = 0,
        progress_base: int = 0,
        label: str = "",
        grain_table: Path | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.layout = layout
        self.fps = fps
        self.fps_text = f"{fps.numerator}/{fps.denominator}"
        self.ui = ui
        self.grain_table = Path(grain_table) if grain_table is not None else None
        self.proc: subprocess.Popen | None = None
        self.procs: list[subprocess.Popen] = []
        self.stderr_logs: list[tuple[str, object]] = []
        self.seen_frames = 0
        self.total_frames = 0
        self.skip_frames = max(int(skip_frames), 0)
        self.progress_base = int(progress_base)
        self.label = label
        self.queue: queue.Queue = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        self._aborted = False
        self._closed = False
        self._ring_size = 4
        self._free_slots: queue.Queue = queue.Queue()
        self._ring_ready = False
        self.thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.thread.start()

    def _new_stderr(self, label: str):
        handle = tempfile.TemporaryFile()
        self.stderr_logs.append((label, handle))
        return handle

    def _start(self) -> None:
        if self.grain_table is None:
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-f", "rawvideo", "-pix_fmt", "rgb48le",
                "-s", f"{self.layout.model_out_w}x{self.layout.model_out_h}",
                "-r", self.fps_text, "-i", "-", "-an",
                "-vf", self.layout.vf_chain,
                "-c:v", "libsvtav1", "-preset", "3", "-crf", "32",
                "-svtav1-params", "tune=0:enable-variance-boost=1",
                "-pix_fmt", "yuv420p10le",
                str(self.output_path),
            ]
            # SVT-AV1 logs informational banners to stdout even with low ffmpeg
            # verbosity; keep stdout quiet and retain stderr only for failures.
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=self._new_stderr("ffmpeg/libsvtav1"),
            )
            self.proc = proc
            self.procs = [proc]
            return

        prep_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "rgb48le",
            "-s", f"{self.layout.model_out_w}x{self.layout.model_out_h}",
            "-r", self.fps_text, "-i", "-", "-an",
            "-vf", self.layout.vf_chain,
            "-pix_fmt", "yuv420p10le",
            "-f", "yuv4mpegpipe", "-strict", "-1", "-",
        ]
        svt_cmd = [
            "SvtAv1EncApp", "-i", "stdin",
            "--input-depth", "10", "--color-format", "1",
            "--preset", "3", "--crf", "32", "--tune", "0",
            "--enable-variance-boost", "1",
            "--fps-num", str(self.fps.numerator),
            "--fps-denom", str(self.fps.denominator),
            "--color-primaries", "1", "--transfer-characteristics", "1",
            "--matrix-coefficients", "1", "--color-range", "0",
            "--film-grain", "1", "--fgs-table", str(self.grain_table),
            "--progress", "0", "-b", "-",
        ]
        mux_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "ivf", "-i", "-", "-c", "copy", "-f", "matroska",
            str(self.output_path),
        ]
        prep = subprocess.Popen(
            prep_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._new_stderr("ffmpeg/prep"),
        )
        enc = subprocess.Popen(
            svt_cmd, stdin=prep.stdout, stdout=subprocess.PIPE,
            stderr=self._new_stderr("SvtAv1EncApp"),
        )
        if prep.stdout is not None:
            prep.stdout.close()
        mux = subprocess.Popen(
            mux_cmd, stdin=enc.stdout, stdout=subprocess.DEVNULL,
            stderr=self._new_stderr("ffmpeg/mux"),
        )
        if enc.stdout is not None:
            enc.stdout.close()
        self.proc = prep
        self.procs = [prep, enc, mux]

    def _stderr_text(self) -> str:
        parts: list[str] = []
        for label, handle in self.stderr_logs:
            try:
                handle.seek(0)
                text = handle.read().decode(errors="replace")[-3000:]
                if text.strip():
                    parts.append(f"[{label}]\n{text}")
            except Exception:
                pass
        return "\n".join(parts)[-4000:]

    def _close_logs(self) -> None:
        for _, handle in self.stderr_logs:
            try:
                handle.close()
            except Exception:
                pass
        self.stderr_logs = []

    def _set_error(self, exc: BaseException) -> None:
        if self.error is None:
            self.error = exc

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    break
                if self.stop_event.is_set():
                    break
                if len(item) == 4:
                    payload, frames, event, slot = item
                else:
                    payload, frames = item
                    event, slot = None, None
                if event is not None:
                    event.synchronize()
                if self.proc is None:
                    self._start()
                try:
                    if hasattr(payload, "numpy"):
                        arr = payload.numpy()
                        if arr.dtype.byteorder == ">":
                            arr = arr.byteswap()
                        data = arr.view(np.uint8).reshape(-1)
                    else:
                        data = payload
                    assert self.proc is not None and self.proc.stdin is not None
                    self.proc.stdin.write(data)
                except BrokenPipeError as exc:
                    raise RuntimeError(
                        f"AV1 encoder pipe closed: {self._stderr_text()}"
                    ) from exc
                except Exception as exc:
                    if isinstance(exc, (BrokenPipeError, OSError)):
                        raise RuntimeError(
                            f"AV1 encoder pipe closed: {self._stderr_text()}"
                        ) from exc
                    raise
                if slot is not None:
                    try:
                        self._free_slots.put_nowait(slot)
                    except queue.Full:
                        pass
                self.total_frames += frames
                self.ui.update(
                    frames=self.progress_base + self.total_frames,
                    extra=self.label,
                )
        except BaseException as exc:
            if not self._aborted:
                self._set_error(
                    exc if isinstance(exc, RuntimeError) else RuntimeError(str(exc))
                )

    def _enqueue(self, payload, frames: int, event=None, slot=None) -> None:
        if self._closed:
            raise RuntimeError("AV1 writer is closed")
        while True:
            if self.error is not None:
                if slot is not None:
                    self._free_slots.put_nowait(slot)
                raise self.error
            if self.stop_event.is_set():
                if slot is not None:
                    self._free_slots.put_nowait(slot)
                raise RuntimeError("AV1 writer is aborted")
            try:
                self.queue.put((payload, int(frames), event, slot), timeout=0.1)
                return
            except queue.Full:
                continue

    def _ensure_ring(self, device: torch.device) -> None:
        if self._ring_ready:
            return
        self._ring_ready = True
        shape = (self.layout.model_out_h, self.layout.model_out_w, 3)
        for _ in range(self._ring_size):
            slot = torch.empty(shape, dtype=torch.uint16, pin_memory=True)
            self._free_slots.put(slot)

    def _acquire_slot(self):
        while True:
            if self.error is not None:
                raise self.error
            if self.stop_event.is_set():
                raise RuntimeError("AV1 writer is aborted")
            try:
                return self._free_slots.get(timeout=0.1)
            except queue.Empty:
                continue

    def append_quantized_gpu(self, frame) -> None:
        """Queue an already quantized uint16 NHWC [H,W,3] GPU frame."""
        if (frame.shape[0], frame.shape[1], frame.shape[2]) != (
            self.layout.model_out_h, self.layout.model_out_w, 3
        ):
            raise ValueError(
                f"Unexpected quantized output shape {tuple(frame.shape)}"
            )
        if frame.dtype != torch.uint16:
            raise ValueError(f"Expected uint16 quantized frame, got {frame.dtype}")
        start = self.seen_frames
        self.seen_frames += 1
        if start < self.skip_frames:
            return
        if not frame.is_cuda:
            cpu = frame.contiguous().to(device="cpu")
            self._enqueue(cpu, 1)
            return
        self._ensure_ring(frame.device)
        slot = self._acquire_slot()
        try:
            slot.copy_(frame, non_blocking=True)
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(frame.device))
            self._enqueue(slot, 1, event=event, slot=slot)
        except BaseException:
            try:
                self._free_slots.put_nowait(slot)
            except queue.Full:
                pass
            raise

    def append_frame_gpu(self, frame) -> None:
        """Convert one GPU/CPU [1,3,H,W] or [3,H,W] RGB [0,1] frame to RGB48."""
        if frame.ndim == 4:
            if frame.shape[0] != 1:
                raise RuntimeError(f"Unexpected writer frame shape: {tuple(frame.shape)}")
            value = frame[0]
        elif frame.ndim == 3:
            value = frame
        else:
            raise ValueError(f"Expected [3,H,W] frame, got {tuple(frame.shape)}")
        if value.shape[0] != 3:
            raise ValueError(f"Expected 3 colour channels, got {tuple(value.shape)}")
        if (value.shape[1], value.shape[2]) != (self.layout.model_out_h, self.layout.model_out_w):
            raise ValueError(
                f"Unexpected output raster {value.shape[1]}x{value.shape[2]} "
                f"(expected {self.layout.model_out_h}x{self.layout.model_out_w})"
            )
        start = self.seen_frames
        self.seen_frames += 1
        if start < self.skip_frames:
            return
        value = value.detach().to(torch.float32)
        q = (
            value.clamp(0.0, 1.0)
            .mul(65535.0)
            .round()
            .to(torch.uint16)
            .permute(1, 2, 0)
            .contiguous()
        )
        if q.is_cuda:
            self.append_quantized_gpu_after_seen(q)
        else:
            self._enqueue(q, 1)

    def append_quantized_gpu_after_seen(self, frame) -> None:
        """Like append_quantized_gpu but without advancing seen_frames."""
        if not frame.is_cuda:
            self._enqueue(frame.contiguous().to(device="cpu"), 1)
            return
        self._ensure_ring(frame.device)
        slot = self._acquire_slot()
        try:
            slot.copy_(frame, non_blocking=True)
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(frame.device))
            self._enqueue(slot, 1, event=event, slot=slot)
        except BaseException:
            try:
                self._free_slots.put_nowait(slot)
            except queue.Full:
                pass
            raise

    def _finish_procs(self, *, terminate: bool) -> list[int | None]:
        procs = list(self.procs)
        self.procs = []
        self.proc = None
        if not procs:
            return []
        try:
            if procs[0].stdin is not None and not procs[0].stdin.closed:
                procs[0].stdin.close()
        except Exception:
            pass
        if terminate:
            for proc in procs:
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            for proc in procs:
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
            return [proc.poll() for proc in procs]
        rcs: list[int | None] = []
        for proc in procs:
            try:
                rcs.append(proc.wait())
            except Exception:
                try:
                    proc.kill()
                    proc.wait()
                except Exception:
                    pass
                rcs.append(proc.poll())
        return rcs

    def abort(self) -> None:
        """Terminate an in-progress encoder and remove its partial file."""
        if self._aborted:
            return
        self._aborted = True
        self.stop_event.set()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        for proc in list(self.procs):
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        self.thread.join(timeout=10.0)
        self._finish_procs(terminate=True)
        self._close_logs()
        try:
            self.output_path.unlink(missing_ok=True)
        except Exception:
            pass

    def close(self) -> tuple[Path, int]:
        if self._closed:
            raise RuntimeError("AV1 writer is already closed")
        self._closed = True
        if self.error is not None:
            error = self.error
            self.abort()
            raise error
        # Wake the writer thread and wait for queued chunks to drain, while
        # checking for a producer-side encoder error so a full queue cannot
        # deadlock shutdown.
        while True:
            if self.error is not None:
                error = self.error
                self.abort()
                raise error
            try:
                self.queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join()
        if self.error is not None:
            error = self.error
            self.abort()
            raise error
        rcs = self._finish_procs(terminate=False)
        stderr = self._stderr_text()
        labels = [label for label, _ in self.stderr_logs]
        self._close_logs()
        failures = [
            f"{labels[i] if i < len(labels) else i}={rc}"
            for i, rc in enumerate(rcs) if rc not in (0, None)
        ]
        if failures:
            raise RuntimeError(
                f"AV1 encoder failed (exit {', '.join(failures)}): {stderr}"
            )
        if rcs and (
            not self.output_path.exists() or self.output_path.stat().st_size == 0
        ):
            raise RuntimeError("AV1 encoder produced no output file")
        return self.output_path, self.total_frames


# ---------------------------------------------------------------------------
# RealViformer model and streaming recurrent inference
# ---------------------------------------------------------------------------

def load_model(weights_path: Path, device: torch.device,
               fp16: bool = True) -> RealViformer:
    if not weights_path.is_file():
        raise FileNotFoundError(f"RealViformer weights not found: {weights_path}")
    model = RealViformer(
        num_feat=48,
        num_blocks=[2, 3, 4, 1],
        spynet_path=None,
        heads=[1, 2, 4],
        ffn_expansion_factor=2.66,
        merge_head=2,
        bias=False,
        LayerNorm_type="BiasFree",
        ch_compress=True,
        squeeze_factor=[4, 4, 4],
        masked=True,
    )
    checkpoint = torch.load(str(weights_path), map_location="cpu")
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    if fp16:
        model.half()
        # Keep SPyNet's image normalization constants in fp32 to match the
        # reference preprocessing without extra casts in the model convs.
        model.spynet.mean = model.spynet.mean.float()
        model.spynet.std = model.spynet.std.float()
        scale_qk_convs(model, 0.015625)
    return model


def _reduce_concat_conv(module: torch.nn.Conv2d, a: torch.Tensor,
                        b: torch.Tensor) -> torch.Tensor:
    """Apply a 1x1 conv to cat([a,b]) without materializing the concat."""
    w = module.weight
    ca = a.shape[1]
    out = F.conv2d(a, w[:, :ca], module.bias)
    out2 = F.conv2d(b, w[:, ca:])
    out.add_(out2)
    return out


def step_frame(model: RealViformer, x_i: torch.Tensor, feat_prop: torch.Tensor | None,
               flow: torch.Tensor | None, return_prebase: bool = False):
    b, c, h, w = x_i.shape
    if feat_prop is None:
        feat_prop = x_i.new_zeros(b, model.num_feat, h, w)
    feat_shallow = model.shallow_extraction(x_i)
    if flow is not None:
        feat_prop = flow_warp(feat_prop, flow.permute(0, 2, 3, 1))
    feat_prop = model.attn_merge(feat_shallow, feat_prop)

    out_enc_level1 = model.encoder_level1(feat_prop)
    out_enc_level2 = model.encoder_level2(model.down1_2(out_enc_level1))
    latent = model.latent(model.down2_3(out_enc_level2))

    inp_dec_level2 = _reduce_concat_conv(
        model.reduce_chan_level2, model.up3_2(latent), out_enc_level2
    )
    out_dec_level2 = model.decoder_level2(inp_dec_level2)

    inp_dec_level1 = model.up2_1(out_dec_level2)
    inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
    out_dec_level1 = model.decoder_level1(inp_dec_level1)

    out = model.refinement(out_dec_level1)
    feat_prop = model.compress(out)
    out = model.lrelu(model.pixel_shuffle(model.upconv1(out)))
    out = model.lrelu(model.pixel_shuffle(model.upconv2(out)))
    out = model.lrelu(model.conv_hr(out))
    out = model.conv_last(out)
    if return_prebase:
        return out, feat_prop
    out = out + F.interpolate(x_i, scale_factor=4, mode="bilinear", align_corners=False)
    return out, feat_prop


class _CompiledStep(torch.nn.Module):
    def __init__(self, model: RealViformer):
        super().__init__()
        self.model = model

    def forward(self, x_i: torch.Tensor, feat_prop: torch.Tensor, flow: torch.Tensor):
        return step_frame(self.model, x_i, feat_prop, flow, return_prebase=True)


def _warmup_compile_step(
    model: RealViformer,
    device: torch.device,
    in_h: int,
    in_w: int,
    fp16: bool,
    compile_mode: str = "default",
) -> tuple[float, torch.nn.Module]:
    wrapper = _CompiledStep(model).to(device).eval()
    set_prefer_channels_last(compile_mode != "default")
    compiled = torch.compile(wrapper, mode=compile_mode)
    autocast_dtype = torch.float16 if fp16 else None
    ctx_enabled = autocast_dtype is not None
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=ctx_enabled):
            xw = torch.zeros(1, 3, in_h, in_w, device=device)
            seq = torch.zeros(1, 2, 3, in_h, in_w, device=device)
            flow = model.get_flow(seq)[:, 0].clone(memory_format=torch.contiguous_format)
            _, feat = step_frame(model, xw, None, None)
            feat = feat.contiguous()
            torch.cuda.synchronize(device)
            t0 = time.time()
            compiled(xw, feat, flow)
            for _ in range(2):
                compiled(xw, feat, flow)
            torch.cuda.synchronize(device)
            compile_seconds = time.time() - t0
    del xw, seq, flow, feat
    torch.cuda.empty_cache()
    return compile_seconds, compiled


def _try_capture_cuda_graph(
    compiled: torch.nn.Module,
    model: RealViformer,
    layout: Layout,
    device: torch.device,
    fp16: bool,
):
    """Capture the compiled per-frame step with static buffers, if available."""
    if device.type != "cuda":
        return None
    in_h, in_w = layout.model_h, layout.model_w
    feat_dtype = torch.float16 if fp16 else torch.float32
    static_x = torch.zeros(1, 3, in_h, in_w, device=device, dtype=torch.float32)
    static_feat = torch.zeros(1, model.num_feat, in_h, in_w, device=device, dtype=feat_dtype)
    static_flow = torch.zeros(1, 2, in_h, in_w, device=device, dtype=torch.float32)
    autocast_dtype = torch.float16 if fp16 else torch.float32
    stream = torch.cuda.Stream(device=device)
    try:
        torch.cuda.synchronize(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=autocast_dtype, enabled=fp16
            ):
                for _ in range(3):
                    compiled(static_x, static_feat, static_flow)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=autocast_dtype, enabled=fp16
            ):
                static_out, static_feat_out = compiled(
                    static_x, static_feat, static_flow
                )
        torch.cuda.synchronize(device)
        return _GraphRunner(
            graph, static_x, static_feat, static_flow,
            static_out, static_feat_out, fp16,
        )
    except Exception as exc:
        print(f"CUDA graph capture unavailable, using compiled step: {exc}",
              flush=True)
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass
        return None


class _GraphRunner:
    def __init__(self, graph, static_x, static_feat, static_flow,
                 static_out, static_feat_out, fp16: bool):
        self.graph = graph
        self.static_x = static_x
        self.static_feat = static_feat
        self.static_flow = static_flow
        self.static_out = static_out
        self.static_feat_out = static_feat_out
        self.fp16 = fp16

    def __call__(self, x_i: torch.Tensor, feat_prop: torch.Tensor,
                 flow: torch.Tensor):
        self.static_x.copy_(x_i)
        self.static_feat.copy_(feat_prop)
        self.static_flow.copy_(flow)
        self.graph.replay()
        return self.static_out, self.static_feat_out


class _SpyNetSequence(torch.nn.Module):
    def __init__(self, spynet):
        super().__init__()
        self.spynet = spynet

    def forward(self, x: torch.Tensor):
        return self.spynet.forward_sequence(x)


@dataclass
class ModelRuntime:
    model: RealViformer
    compiled_step: torch.nn.Module | None
    device: torch.device
    fp16: bool
    graph_step: object | None = None
    base_tables: tuple[torch.Tensor, ...] | None = None
    compiled_spynet: torch.nn.Module | None = None


def _compute_flows(runtime: ModelRuntime, x: torch.Tensor) -> torch.Tensor:
    """Estimate flows for consecutive frames, using compiled SPyNet if set."""
    n = int(x.shape[1])
    if n < 2:
        return runtime.model.get_flow(x)
    compiled = runtime.compiled_spynet
    if compiled is None or n > FLOW_CHUNK_FRAMES + 1:
        return runtime.model.get_flow(x)
    if n < FLOW_CHUNK_FRAMES + 1:
        pad_n = FLOW_CHUNK_FRAMES + 1 - n
        pad = x[:, -1:].expand(-1, pad_n, -1, -1, -1)
        x_in = torch.cat([x, pad], dim=1)
    else:
        x_in = x
    flows = compiled(x_in)
    return flows[:, : n - 1]


@torch.inference_mode()
def run_chunk_inference(
    runtime: ModelRuntime,
    layout: Layout,
    batches,
    writer: AV1Writer,
    leadin_frames: int,
    feat_prop: torch.Tensor | None = None,
    prev_frame: torch.Tensor | None = None,
) -> tuple[int, int, torch.Tensor | None, torch.Tensor | None]:
    """Stream one resumable chunk through RealViformer.

    `batches` yields [1,F,3,H,W] uint8 RGB tensors.  Flow estimation runs on
    chunks of F frames (plus the previous frame for continuity) while the
    recurrent feature state carries continuously across the whole chunk and
    across chunk boundaries when carried in by the caller.
    Returns (frames_processed_including_leadin, frames_emitted_to_writer,
    feat_prop, prev_frame).
    """
    model = runtime.model
    compiled_step = runtime.compiled_step
    graph_step = runtime.graph_step
    device = runtime.device
    autocast_dtype = torch.float16 if runtime.fp16 else torch.float32
    ctx_enabled = runtime.fp16
    processed = 0
    emitted = 0
    out_h, out_w = layout.model_out_h, layout.model_out_w
    crop_y, crop_x = layout.pad_h * 4, layout.pad_w * 4
    with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                        enabled=ctx_enabled):
        for batch_uint8 in batches:
            if (batch_uint8.ndim != 5 or batch_uint8.shape[0] != 1
                    or batch_uint8.shape[2] != 3
                    or tuple(batch_uint8.shape[-2:]) != (layout.input_h, layout.input_w)):
                raise RuntimeError(
                    f"Unexpected input batch shape: {tuple(batch_uint8.shape)}"
                )
            batch = batch_uint8.to(device, non_blocking=True).float().div_(255.0)
            n = int(batch.shape[1])
            if n == 0:
                continue
            if layout.pad_w or layout.pad_h:
                b, n2, c, h, w = batch.shape
                batch = F.pad(
                    batch.reshape(b * n2, c, h, w),
                    (layout.pad_w, 0, layout.pad_h, 0),
                    mode="reflect",
                ).reshape(b, n2, c, layout.model_h, layout.model_w)
            flows = None
            seq = None
            if prev_frame is None:
                if n > 1:
                    flows = _compute_flows(runtime, batch)
            else:
                seq = torch.cat([prev_frame, batch], dim=1)
                flows = _compute_flows(runtime, seq)
            had_prev = prev_frame is not None
            for j in range(n):
                x_i = batch[0, j].unsqueeze(0)
                if not x_i.is_contiguous():
                    x_i = x_i.contiguous()
                if not had_prev:
                    flow = None if j == 0 else flows[:, j - 1]
                else:
                    flow = flows[:, j]
                if compiled_step is not None and flow is not None:
                    if feat_prop is None:
                        raise RuntimeError("compiled step called before initial frame")
                    if not flow.is_contiguous():
                        flow = flow.contiguous()
                    if graph_step is not None:
                        conv_out, feat_prop = graph_step(x_i, feat_prop, flow)
                    else:
                        conv_out, feat_prop = compiled_step(
                            x_i, feat_prop.contiguous(), flow
                        )
                else:
                    conv_out, feat_prop = step_frame(
                        model, x_i, feat_prop, flow, return_prebase=True
                    )
                processed += 1
                if processed > leadin_frames:
                    out_q = None
                    if runtime.base_tables is not None and conv_out.is_cuda:
                        out_q = finalize_output(
                            conv_out, x_i, runtime.base_tables,
                            crop_y, crop_x, out_h, out_w,
                        )
                    if out_q is not None:
                        writer.append_quantized_gpu(out_q)
                    else:
                        out = conv_out + F.interpolate(
                            x_i, scale_factor=4, mode="bilinear",
                            align_corners=False,
                        )
                        if layout.pad_w or layout.pad_h:
                            out = out[..., crop_y:, crop_x:]
                        if (out.shape[-2], out.shape[-1]) != (out_h, out_w):
                            raise RuntimeError(
                                f"Unexpected model output shape {tuple(out.shape)}; "
                                f"expected 1x3x{out_h}x{out_w}"
                            )
                        writer.append_frame_gpu(out)
                    emitted += 1
            prev_frame = batch[:, -1:].contiguous()
            del batch, flows, seq
    return processed, emitted, feat_prop, prev_frame

# ---------------------------------------------------------------------------
# Main pipeline run
# ---------------------------------------------------------------------------

def _run_silent(cmd: list[str], description: str, log_path: Path | None = None) -> str:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        if log_path is not None:
            log_path.write_text(proc.stdout)
        raise RuntimeError(f"{description} failed (exit {proc.returncode}):\n{proc.stdout[-4000:]}")
    return proc.stdout


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(data, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def prepare_work_dir(
    work_dir: Path,
    identity: dict,
    restart: bool,
) -> tuple[dict, Path]:
    """Load/resume or create a persistent chunk work directory + manifest."""
    manifest_path = work_dir / "manifest.json"
    if restart and work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text())
        except Exception as exc:
            raise RuntimeError(
                f"Resume manifest is unreadable: {manifest_path} ({exc}); "
                "use --restart to discard it"
            ) from exc
        for key, value in identity.items():
            if data.get(key) != value:
                raise RuntimeError(
                    f"Cannot resume {work_dir}: saved {key}={data.get(key)!r} "
                    f"does not match current {key}={value!r}. "
                    "Use --restart to discard the saved chunks."
                )
        chunks = data.get("chunks", [])
        valid: list[dict] = []
        expected_start = 0
        valid_names: set[str] = set()
        for idx, entry in enumerate(chunks):
            file_name = entry.get("file") or f"chunk_{idx:05d}.mkv"
            path = work_dir / file_name
            frames = entry.get("frames")
            ok = (
                entry.get("index") == idx
                and entry.get("start") == expected_start
                and isinstance(frames, int) and frames > 0
                and entry.get("end") == expected_start + frames
                and path.is_file()
                and path.stat().st_size == entry.get("size")
            )
            if not ok:
                break
            cleaned = dict(entry)
            cleaned["file"] = file_name
            valid.append(cleaned)
            valid_names.add(file_name)
            expected_start = cleaned["end"]
        if len(valid) != len(chunks):
            data["chunks"] = valid
            data["source_complete"] = False
            data["total_frames"] = valid[-1]["end"] if valid else 0
            _atomic_write_json(manifest_path, data)
        # Drop partial/uncommitted files; committed chunks stay in manifest.
        for path in work_dir.glob("chunk_*.partial.mkv"):
            path.unlink(missing_ok=True)
        for path in work_dir.glob(".grain_chunk_*.tbl"):
            path.unlink(missing_ok=True)
        for path in work_dir.glob("chunk_*.mkv"):
            if path.name not in valid_names:
                path.unlink(missing_ok=True)
        data.setdefault("chunks", valid)
        data.setdefault("source_complete", False)
        data.setdefault("total_frames", valid[-1]["end"] if valid else 0)
        return data, manifest_path

    # Fresh work directory.
    for path in work_dir.glob("chunk_*"):
        path.unlink(missing_ok=True)
    for path in work_dir.glob(".grain_chunk_*"):
        path.unlink(missing_ok=True)
    (work_dir / "state.pt").unlink(missing_ok=True)
    (work_dir / "state.pt.tmp").unlink(missing_ok=True)
    data = dict(identity)
    data.update({
        "version": 1,
        "chunks": [],
        "source_complete": False,
        "total_frames": 0,
    })
    _atomic_write_json(manifest_path, data)
    return data, manifest_path


def _save_state_atomic(path: Path, frame: int, feat_prop: torch.Tensor,
                       prev_frame: torch.Tensor) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "frame": int(frame),
        "feat_prop": feat_prop,
        "prev_frame": prev_frame,
    }, tmp)
    os.replace(tmp, path)


def _load_chunk_state(work_dir: Path, frame: int, layout: Layout,
                      model: RealViformer, fp16: bool):
    path = work_dir / "state.pt"
    if frame <= 0 or not path.is_file():
        return None
    try:
        data = torch.load(path, map_location="cpu")
    except Exception:
        return None
    if int(data.get("frame", -1)) != int(frame):
        return None
    feat = data.get("feat_prop")
    prev = data.get("prev_frame")
    if not isinstance(feat, torch.Tensor) or not isinstance(prev, torch.Tensor):
        return None
    feat_dtype = torch.float16 if fp16 else torch.float32
    if tuple(feat.shape) != (1, model.num_feat, layout.model_h, layout.model_w):
        return None
    if tuple(prev.shape) != (1, 1, 3, layout.model_h, layout.model_w):
        return None
    if feat.dtype != feat_dtype or prev.dtype != torch.float32:
        return None
    return feat, prev


class _ChunkFrameReader:
    """Take exact per-chunk frame counts from a continuous batch stream."""

    def __init__(self, batches) -> None:
        self._batches = iter(batches)
        self._leftover = None
        self._exhausted = False

    def take(self, max_frames: int):
        produced = 0
        while produced < max_frames:
            if self._leftover is not None:
                b = self._leftover
                self._leftover = None
            else:
                if self._exhausted:
                    break
                try:
                    b = next(self._batches)
                except StopIteration:
                    self._exhausted = True
                    break
            n = int(b.shape[1])
            if n <= 0:
                continue
            take = min(n, max_frames - produced)
            if take < n:
                piece = b[:, :take]
                self._leftover = b[:, take:]
            else:
                piece = b
            produced += take
            yield piece


def mux_output(
    chunk_paths: list[Path],
    source: Path,
    media: MediaInfo,
    temp_dir: Path,
    final_path: Path,
    ui: TimelineUI,
) -> None:
    ui.stage(4, "Mux MKV (stitch chunks + preserve original streams)")
    if not chunk_paths:
        raise RuntimeError("No completed chunks to mux")
    if len(chunk_paths) == 1:
        joined = chunk_paths[0]
    else:
        joined = temp_dir / "video_joined.mkv"
        joined.unlink(missing_ok=True)
        cmd = ["mkvmerge", "-q", "-o", str(joined)]
        for index, chunk in enumerate(chunk_paths):
            if index:
                cmd.append("+")
            cmd.append(str(chunk))
        _run_silent(cmd, "mkvmerge chunk stitching")
    # The new video track starts at 0; delay it by the original video stream's
    # container start offset so relative audio/subtitle timing matches source.
    delay_ms = int(round(max(media.video_start, 0.0) * 1000.0))
    tmp_final = temp_dir / "final_remux.mkv"
    tmp_final.unlink(missing_ok=True)
    cmd = ["mkvmerge", "-q", "-o", str(tmp_final), "--no-video", str(source)]
    if delay_ms:
        cmd += ["--sync", f"0:{delay_ms}"]
    cmd.append(str(joined))
    _run_silent(cmd, "mkvmerge final remux")
    os.replace(tmp_final, final_path)
    ui.finish_stage(
        f"mkvmerge remux complete ({len(chunk_paths)} chunk(s)), "
        f"video delay {delay_ms} ms, "
        f"size {final_path.stat().st_size / (1024 ** 3):.2f} GiB"
    )


def verify_output(
    output: Path,
    media: MediaInfo,
    layout: Layout,
    expected_frames: int,
    ui: TimelineUI,
    grain_preset: str | None = None,
) -> None:
    ui.stage(5, "Verify output")
    data = _probe_json(output, count_packets=True)
    streams = data.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    if len(videos) != 1:
        raise RuntimeError(f"Expected one video stream in output, found {len(videos)}")
    v = videos[0]
    problems = []
    if v.get("codec_name") != "av1":
        problems.append(f"codec={v.get('codec_name')} (expected av1)")
    if (int(v.get("width", 0)), int(v.get("height", 0))) != (layout.output_w, layout.output_h):
        problems.append(
            f"size={v.get('width')}x{v.get('height')} "
            f"(expected {layout.output_w}x{layout.output_h})"
        )
    if v.get("pix_fmt") != "yuv420p10le":
        problems.append(f"pix_fmt={v.get('pix_fmt')} (expected yuv420p10le)")
    if v.get("color_range") != "tv":
        problems.append(f"color_range={v.get('color_range')} (expected tv)")
    if v.get("color_space") != "bt709":
        problems.append(f"color_space={v.get('color_space')} (expected bt709)")
    if v.get("color_transfer") != "bt709":
        problems.append(f"color_transfer={v.get('color_transfer')} (expected bt709)")
    if v.get("color_primaries") != "bt709":
        problems.append(f"color_primaries={v.get('color_primaries')} (expected bt709)")
    fps = _parse_fraction(v.get("avg_frame_rate")) or _parse_fraction(v.get("r_frame_rate"))
    if fps != media.fps:
        problems.append(f"fps={fps} (expected {media.fps})")
    packets = int(v.get("nb_read_packets") or 0)
    if packets and expected_frames and packets != expected_frames:
        problems.append(f"frames={packets} (written {expected_frames})")

    # Non-video streams copied from source: compare by type/codec in order.
    def non_video_sig(stream_list: list[dict]) -> list[tuple[str, str]]:
        return [
            (str(s.get("codec_type")), str(s.get("codec_name")))
            for s in stream_list if s.get("codec_type") != "video"
        ]

    out_sig = non_video_sig(streams)
    src_sig = non_video_sig(media.streams)
    if out_sig != src_sig:
        problems.append(f"non-video streams {out_sig} != source {src_sig}")
    if grain_preset is not None:
        try:
            trace = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(output),
                 "-map", "0:v:0", "-c", "copy", "-bsf:v", "trace_headers",
                 "-frames:v", "1", "-f", "null", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=60,
            )
            headers = trace.stderr
        except Exception as exc:
            headers = ""
            problems.append(f"could not inspect film grain headers: {exc}")
        if headers:
            present = any(
                "film_grain_params_present" in line and line.rstrip().endswith("= 1")
                for line in headers.splitlines()
            )
            applies = any(
                "apply_grain" in line and line.rstrip().endswith("= 1")
                for line in headers.splitlines()
            )
            if not (present and applies):
                problems.append(
                    f"expected AV1 FGS preset {grain_preset}, but film grain "
                    "parameters are missing/not applied in the output"
                )
    if problems:
        raise RuntimeError("Output verification failed: " + "; ".join(problems))

    ui.update(frames=1, total_frames=1,
              extra=f"codec av1 10-bit · {layout.output_w}×{layout.output_h} · "
                    f"fps {media.fps} · frames {packets or expected_frames} · "
                    f"colour bt709/tv")
    ui.finish_stage(
        f"AV1 10-bit yuv420p10le {layout.output_w}×{layout.output_h}, "
        f"{packets or expected_frames} frames, "
        f"{media.fps.numerator}/{media.fps.denominator} fps, "
        f"BT.709 limited-range tagged, {len(out_sig)} source non-video stream(s) preserved"
    )


def run(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit(f"Input MKV not found: {input_path}")
    suffix = MODE_SUFFIX[args.mode]
    default_name = input_path.stem + suffix + ".mkv"
    if args.output:
        output = Path(args.output).expanduser().resolve()
        if args.output.endswith(os.sep) or output.is_dir():
            output_dir = output
            output = output / default_name
        else:
            output_dir = output.parent
    else:
        output_dir = input_path.parent
        output = output_dir / default_name
    if output.suffix.lower() != ".mkv":
        raise SystemExit("Output filename must end in .mkv")
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output already exists: {output} (use --overwrite to replace)")
    output_dir.mkdir(parents=True, exist_ok=True)

    grain_name = getattr(args, "grain_preset", DEFAULT_GRAIN_PRESET)
    if isinstance(grain_name, str):
        try:
            grain_name = parse_grain_preset_arg(grain_name)
        except argparse.ArgumentTypeError as exc:
            raise SystemExit(str(exc)) from exc
    grain_hash = ""
    if grain_name is not None:
        grain_source = grain_preset_path(grain_name)
        if not grain_source.is_file():
            raise SystemExit(
                f"Grain preset file missing: {grain_source} "
                "(expected grav1synth files in grain_presets/grav1synth)"
            )
        grain_hash = hashlib.sha256(grain_source.read_bytes()).hexdigest()
        if shutil.which("SvtAv1EncApp") is None:
            raise SystemExit(
                "--grain-preset requires SvtAv1EncApp on PATH (needed to pass "
                "SVT-AV1 --fgs-table); install SVT-AV1 or pass --grain-preset None"
            )
    work_dir = output_dir / f".{output.stem}.realviformer_work"

    ui = TimelineUI()
    ui.start()
    started = time.monotonic()
    keep_temp = bool(args.keep_temp)
    writer = None
    ok = False
    manifest = None
    manifest_path = None
    prepared = False
    try:
        # 1. Analyze input media
        ui.stage(0, f"Analyze input MKV · {input_path.name}")
        media = probe_media(input_path)
        deinterlace = _needs_deinterlace(media)
        audio_streams = [s for s in media.streams if s.get("codec_type") == "audio"]
        sub_streams = [s for s in media.streams if s.get("codec_type") == "subtitle"]
        deint_text = "bwdif deinterlace" if deinterlace else "no deinterlace"
        ui.update(frames=1, total_frames=1,
                  extra=f"{media.codec} {media.width}×{media.height} SAR {media.sar} → "
                        f"display {media.disp_width}×{media.disp_height} · "
                        f"fps {media.fps} ({media.fps_source}) · "
                        f"field_order {media.field_order} ({deint_text}) · "
                        f"{media.packets} video packets · "
                        f"{len(audio_streams)} audio / {len(sub_streams)} subtitle stream(s)")
        ui.finish_stage(
            f"{media.codec} {media.width}×{media.height} SAR {media.sar}, "
            f"{media.packets} packets, fps {media.fps.numerator}/{media.fps.denominator} "
            f"(effective from {media.fps_source}), field_order {media.field_order} "
            f"({deint_text}), "
            f"{len(audio_streams)} audio + {len(sub_streams)} subtitle streams"
        )

        # 2. Geometry
        ui.stage(1, "Detect active picture geometry")
        geom = detect_geometry(input_path, media)
        layout = build_layout(args.mode, geom, media, args.input_pixels)
        raster_text = (
            "input pixels native (output resize)" if layout.decode_native
            else "input pixels square (pre-normalize)"
        )
        ui.update(frames=1, total_frames=1,
                  extra=f"active source {geom.crop_w}×{geom.crop_h} at "
                        f"({geom.crop_x},{geom.crop_y}) · {raster_text} · "
                        f"model in {layout.input_w}×{layout.input_h}"
                        + (f" (pad +{layout.pad_w}/+{layout.pad_h} → "
                           f"{layout.model_w}×{layout.model_h})"
                           if layout.pad_w or layout.pad_h else "")
                        + f" · model out {layout.model_out_w}×{layout.model_out_h} "
                          f"· output {layout.output_w}×{layout.output_h}")
        ui.finish_stage(
            f"active {geom.crop_w}×{geom.crop_h} @({geom.crop_x},{geom.crop_y}) "
            f"[{geom.note}]; {raster_text}; model {layout.input_w}×{layout.input_h}"
            + (f" (+pad {layout.pad_w}×{layout.pad_h} → "
               f"{layout.model_w}×{layout.model_h})"
               if layout.pad_w or layout.pad_h else "")
            + f" → {layout.model_out_w}×{layout.model_out_h}; "
              f"output {layout.output_w}×{layout.output_h} "
              f"(mode active {layout.active_w}×{layout.active_h}, "
              f"offset x{layout.pad_x}/y{layout.pad_y}); "
              f"display {geom.display_w}×{geom.display_h}, "
              f"active aspect {geom.active_aspect:.4f}"
        )

        # Resumable chunk geometry: whole-millisecond chunk durations avoid
        # accumulation drift when chunks are appended by mkvmerge.
        quantum = media.fps.numerator // gcd(
            media.fps.numerator, 1000 * media.fps.denominator
        )
        chunk_multiple = lcm(quantum, FLOW_CHUNK_FRAMES)
        requested_frames = max(1, int(round(args.chunk_seconds * float(media.fps))))
        chunk_frames = max(
            chunk_multiple,
            int(round(requested_frames / chunk_multiple)) * chunk_multiple,
        )
        leadin_frames = max(0, int(args.lead_in_frames))
        fp16 = not args.fp32
        compile_step = not args.no_compile
        compile_mode = args.compile_mode
        if compile_mode == "auto":
            compile_mode = (
                "max-autotune-no-cudagraphs"
                if media.packets >= 9000 else "default"
            )
        weights_path = DEFAULT_WEIGHTS
        identity = {
            "input": str(input_path),
            "input_size": input_path.stat().st_size,
            "output": str(output),
            "mode": args.mode,
            "fps": f"{media.fps.numerator}/{media.fps.denominator}",
            "field_order": media.field_order,
            "deinterlace": deinterlace,
            "input_pixels": args.input_pixels,
            "decode_native": layout.decode_native,
            "decode_crop": [
                layout.decode_crop_x, layout.decode_crop_y,
                layout.decode_crop_w, layout.decode_crop_h,
            ],
            "input_w": layout.input_w,
            "input_h": layout.input_h,
            "pad_w": layout.pad_w,
            "pad_h": layout.pad_h,
            "model_w": layout.model_w,
            "model_h": layout.model_h,
            "model_out_w": layout.model_out_w,
            "model_out_h": layout.model_out_h,
            "active_w": layout.active_w,
            "active_h": layout.active_h,
            "output_w": layout.output_w,
            "output_h": layout.output_h,
            "pad_x": layout.pad_x,
            "pad_y": layout.pad_y,
            "vf_chain": layout.vf_chain,
            "chunk_frames": chunk_frames,
            "lead_in_frames": leadin_frames,
            "flow_chunk_frames": FLOW_CHUNK_FRAMES,
            "weights": str(weights_path),
            "weights_size": weights_path.stat().st_size if weights_path.is_file() else 0,
            "fp16": fp16,
            "compile_step": compile_step,
            "compile_mode": compile_mode if compile_step else "none",
            "grain_preset": grain_name if grain_name is not None else "None",
            "grain_table_sha256": grain_hash,
            "grain_table_mode": "grav1synth-final-segment-v1",
        }
        manifest, manifest_path = prepare_work_dir(work_dir, identity, args.restart)
        prepared = True
        resumed_chunks = manifest.get("chunks", [])
        resumed_frames = int(
            manifest.get("total_frames")
            or (resumed_chunks[-1]["end"] if resumed_chunks else 0)
        )
        source_complete = bool(manifest.get("source_complete", False))
        total_hint = max(int(media.packets), 1)
        if resumed_chunks:
            print(
                f"Resume: {len(resumed_chunks)} saved chunk(s), "
                f"{resumed_frames} frames already complete in {work_dir}",
                flush=True,
            )
        if source_complete:
            print("Resume: all source chunks are already complete; "
                  "skipping model inference and re-running stitch/mux/verify.", flush=True)

        # 3. Load RealViformer model
        ui.stage(2, "Load RealViformer weights" +
                 (" + compile per-frame step" if compile_step else ""))
        runtime: ModelRuntime | None = None
        if source_complete:
            ui.finish_stage("all source chunks already complete; skipping model load")
        else:
            t0 = time.monotonic()
            device = torch.device(args.device)
            model = load_model(weights_path, device, fp16=fp16)
            compiled_step = None
            compile_s = 0.0
            if compile_step:
                compile_s, compiled_step = _warmup_compile_step(
                    model, device, layout.model_h, layout.model_w, fp16,
                    compile_mode=compile_mode,
                )
            graph_step = None
            if (compiled_step is not None and device.type == "cuda"
                    and not args.no_cuda_graph):
                graph_step = _try_capture_cuda_graph(
                    compiled_step, model, layout, device, fp16
                )
            compiled_spynet = None
            if (compile_step and device.type == "cuda"
                    and not args.no_spynet_compile):
                spynet_mod = _SpyNetSequence(model.spynet).to(device).eval()
                compiled_spynet = torch.compile(spynet_mod, mode="default")
                autocast_dtype = torch.float16 if fp16 else torch.float32
                with torch.inference_mode(), torch.autocast(
                    "cuda", dtype=autocast_dtype, enabled=fp16
                ):
                    warm_seq = torch.zeros(
                        1, FLOW_CHUNK_FRAMES + 1, 3,
                        layout.model_h, layout.model_w, device=device,
                    )
                    compiled_spynet(warm_seq)
                    compiled_spynet(warm_seq)
                torch.cuda.synchronize(device)
                del warm_seq
            base_tables = None
            if device.type == "cuda" and triton_available():
                base_tables = make_base_tables(
                    layout.model_h, layout.model_w,
                    layout.pad_h * 4, layout.pad_w * 4,
                    layout.model_out_h, layout.model_out_w,
                    device,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            load_s = time.monotonic() - t0
            runtime = ModelRuntime(
                model=model, compiled_step=compiled_step,
                device=device, fp16=fp16,
                graph_step=graph_step, base_tables=base_tables,
                compiled_spynet=compiled_spynet,
            )
            ui.update(frames=1, total_frames=1,
                      extra=f"device {args.device} · raw RealViformer 4× · "
                            f"raster {layout.model_w}×{layout.model_h} · "
                            f"{'fp16' if fp16 else 'fp32'} · "
                            f"stream flow chunks {FLOW_CHUNK_FRAMES} · "
                            f"{'torch.compile ' + compile_mode if compile_step else 'eager'}")
            ui.finish_stage(
                f"loaded in {load_s:.2f}s; weights {weights_path.name}, "
                f"{'fp16 autocast' if fp16 else 'fp32'}, "
                + (f"compile ({compile_mode}) warmup {compile_s:.2f}s"
                   if compile_step else "eager step")
            )

        # 4. Resumable chunked upscale + streaming AV1 encoding
        ui.stage(3, "Upscale + AV1 encode", total_frames=total_hint,
                 start_frames=resumed_frames if resumed_chunks else 0)
        chunks_list = manifest.get("chunks", [])
        if resumed_chunks:
            ui.update(
                frames=resumed_frames,
                extra=f"resumed {len(resumed_chunks)} chunk(s), "
                      f"{resumed_frames} frames saved · raster "
                      f"{layout.model_w}×{layout.model_h}",
            )

        infer_s = 0.0
        processed_this_run = 0
        finalizer = None
        prefetched_chunks = None
        chunks_iter = None
        finalize_futures: list = []
        try:
            if not source_complete:
                if runtime is None:
                    raise RuntimeError("RealViformer model runtime is not loaded")
                state_path = work_dir / "state.pt"
                loaded = _load_chunk_state(
                    work_dir, resumed_frames, layout, runtime.model, fp16
                )
                decode_error: list[str] = []
                if loaded is not None:
                    feat_cpu, prev_cpu = loaded
                    initial_leadin = 0
                    decode_start = resumed_frames
                    chunks_iter = None
                    if resumed_frames > 0:
                        seek_time = _keyframe_seek_time(input_path, resumed_frames)
                        if seek_time is not None:
                            try:
                                prev_active = prev_cpu[
                                    0, 0, :, layout.pad_h:, layout.pad_w:
                                ]
                                prev_active_u8 = (
                                    prev_active * 255.0
                                ).round().clamp_(0, 255).to(torch.uint8)
                                chunks_iter = _open_aligned_seek_stream(
                                    input_path, media, geom, layout, work_dir,
                                    seek_time, prev_active_u8,
                                    on_decode_error=decode_error.append,
                                )
                                print(
                                    f"Resume: input seeking to keyframe at "
                                    f"{seek_time:.3f}s for frame {resumed_frames}",
                                    flush=True,
                                )
                            except Exception as exc:
                                print(
                                    f"Resume: keyframe seek unavailable ({exc}); "
                                    "falling back to prefix decode",
                                    flush=True,
                                )
                                chunks_iter = None
                    if chunks_iter is None:
                        chunks_iter = ffmpeg_frame_chunks(
                            input_path, media, geom, layout, work_dir,
                            chunk_frames=FLOW_CHUNK_FRAMES,
                            on_decode_error=decode_error.append,
                            start_frame=decode_start,
                            max_frames=None,
                        )
                    feat_prop = feat_cpu.to(runtime.device)
                    prev_frame = prev_cpu.to(runtime.device)
                else:
                    feat_prop = None
                    prev_frame = None
                    initial_leadin = min(leadin_frames, resumed_frames)
                    decode_start = resumed_frames - initial_leadin
                    chunks_iter = ffmpeg_frame_chunks(
                        input_path, media, geom, layout, work_dir,
                        chunk_frames=FLOW_CHUNK_FRAMES,
                        on_decode_error=decode_error.append,
                        start_frame=decode_start,
                        max_frames=None,
                    )
                prefetched_chunks = _PrefetchChunks(chunks_iter, maxsize=2)
                reader = _ChunkFrameReader(prefetched_chunks)
                finalizer = ThreadPoolExecutor(max_workers=1)
                completed_frames = resumed_frames
                chunk_index = len(manifest.get("chunks", []))
                first_chunk = True

                def finalize_chunk(writer_obj, partial_path, final_path,
                                   this_index, start_frame, emitted,
                                   state_snapshot, is_source_end,
                                   grain_table_path=None):
                    try:
                        partial_video, written_chunk = writer_obj.close()
                    finally:
                        if grain_table_path is not None:
                            grain_table_path.unlink(missing_ok=True)
                    if written_chunk == 0:
                        partial_path.unlink(missing_ok=True)
                        with finalize_lock:
                            manifest["source_complete"] = True
                            manifest["total_frames"] = completed_frames_local[0]
                            _atomic_write_json(manifest_path, manifest)
                        return {"frames": 0, "size": 0, "index": this_index}
                    if written_chunk != emitted:
                        raise RuntimeError(
                            f"Chunk wrote {written_chunk} frames, expected {emitted}"
                        )
                    os.replace(partial_video, final_path)
                    size = final_path.stat().st_size
                    end_frame = start_frame + written_chunk
                    if state_snapshot is not None:
                        _save_state_atomic(
                            state_path, end_frame,
                            state_snapshot[0], state_snapshot[1],
                        )
                    entry = {
                        "index": this_index,
                        "start": start_frame,
                        "end": end_frame,
                        "frames": written_chunk,
                        "file": final_path.name,
                        "size": size,
                    }
                    with finalize_lock:
                        manifest["chunks"].append(entry)
                        manifest["total_frames"] = end_frame
                        if state_snapshot is not None:
                            manifest["state"] = {
                                "file": "state.pt", "frame": end_frame
                            }
                        if is_source_end or written_chunk < chunk_frames:
                            manifest["source_complete"] = True
                        _atomic_write_json(manifest_path, manifest)
                    ui.update(
                        frames=end_frame,
                        extra=f"saved chunk {this_index + 1} "
                              f"({written_chunk} frames, "
                              f"{size / 1e6:.1f} MB) · raster "
                              f"{layout.model_w}×{layout.model_h}",
                    )
                    return {"frames": written_chunk, "size": size, "index": this_index}

                finalize_lock = threading.Lock()
                completed_frames_local = [completed_frames]

                while not source_complete:
                    for fut in list(finalize_futures):
                        if fut.done():
                            fut.result()
                            finalize_futures.remove(fut)
                    leadin_actual = initial_leadin if first_chunk else 0
                    total_needed = leadin_actual + chunk_frames
                    chunk_batches = reader.take(total_needed)
                    partial_path = work_dir / f"chunk_{chunk_index:05d}.partial.mkv"
                    final_path = work_dir / f"chunk_{chunk_index:05d}.mkv"
                    partial_path.unlink(missing_ok=True)
                    final_path.unlink(missing_ok=True)
                    label = (
                        f"chunk {chunk_index + 1} · raster "
                        f"{layout.model_w}×{layout.model_h} · out "
                        f"{layout.output_w}×{layout.output_h}"
                    )
                    chunk_grain_table = None
                    if grain_name is not None:
                        chunk_grain_table = work_dir / f".grain_chunk_{chunk_index:05d}.tbl"
                        write_chunk_grain_table(
                            grain_name, completed_frames, chunk_grain_table
                        )
                    writer = AV1Writer(
                        partial_path, layout, media.fps, ui,
                        skip_frames=0,
                        progress_base=completed_frames,
                        label=label,
                        grain_table=chunk_grain_table,
                    )
                    t_chunk = time.monotonic()
                    try:
                        _processed, emitted, feat_prop_end, prev_frame_end = (
                            run_chunk_inference(
                                runtime, layout, chunk_batches, writer,
                                leadin_actual,
                                feat_prop=feat_prop, prev_frame=prev_frame,
                            )
                        )
                    except BaseException:
                        writer.abort()
                        if chunk_grain_table is not None:
                            chunk_grain_table.unlink(missing_ok=True)
                        raise
                    if emitted == 0:
                        if completed_frames == 0:
                            writer.abort()
                            if chunk_grain_table is not None:
                                chunk_grain_table.unlink(missing_ok=True)
                            raise RuntimeError("RealViformer produced no frames")
                        fut = finalizer.submit(
                            finalize_chunk, writer, partial_path, final_path,
                            chunk_index, completed_frames, emitted, None,
                            True, chunk_grain_table,
                        )
                        finalize_futures.append(fut)
                        source_complete = True
                        break
                    state_snapshot = None
                    if feat_prop_end is not None and prev_frame_end is not None:
                        state_snapshot = (
                            feat_prop_end.detach().to("cpu", copy=True),
                            prev_frame_end.detach().to("cpu", copy=True),
                        )
                    feat_prop = feat_prop_end
                    prev_frame = prev_frame_end
                    completed_frames += emitted
                    completed_frames_local[0] = completed_frames
                    first_chunk = False
                    infer_s += time.monotonic() - t_chunk
                    processed_this_run += emitted
                    is_source_end = emitted < chunk_frames
                    fut = finalizer.submit(
                        finalize_chunk, writer, partial_path, final_path,
                        chunk_index, completed_frames - emitted, emitted,
                        state_snapshot, is_source_end, chunk_grain_table,
                    )
                    finalize_futures.append(fut)
                    chunk_index += 1
                    if is_source_end:
                        source_complete = True
                        break

                for fut in finalize_futures:
                    fut.result()
                finalize_futures.clear()
                if decode_error:
                    raise RuntimeError(f"Input decode failed: {decode_error[-1]}")
        finally:
            if prefetched_chunks is not None:
                try:
                    prefetched_chunks.close()
                except Exception:
                    pass
            if chunks_iter is not None:
                try:
                    chunks_iter.close()
                except Exception:
                    pass
            if finalizer is not None:
                try:
                    finalizer.shutdown(wait=True)
                except Exception:
                    pass

        chunks_list = manifest["chunks"]
        written_frames = int(
            manifest.get("total_frames")
            or (chunks_list[-1]["end"] if chunks_list else 0)
        )
        if written_frames <= 0:
            raise RuntimeError("RealViformer produced no frames")
        ui.update(frames=written_frames, total_frames=written_frames)
        extra_resume = (
            f"; {processed_this_run} frames processed this run"
            if processed_this_run else "; resumed from completed chunks"
        )
        ui.finish_stage(
            f"{written_frames} frames across {len(chunks_list)} resumable chunk(s), "
            f"inference wall this run {format_duration(infer_s)}"
            f"{extra_resume}"
        )

        # 5. Stitch completed chunks and preserve all original non-video streams.
        chunk_paths = [work_dir / entry["file"] for entry in chunks_list]
        mux_output(chunk_paths, input_path, media, work_dir, output, ui)

        # 6. Verify container/video properties.
        verify_output(output, media, layout, written_frames, ui,
                      grain_preset=grain_name)

        ok = True
        total_elapsed = time.monotonic() - started
        print(
            f"\nDone: {output}\n"
            f"  video: AV1 10-bit yuv420p10le BT.709 limited, "
            f"{layout.output_w}×{layout.output_h}, "
            f"{written_frames} frames at {media.fps.numerator}/{media.fps.denominator} fps, "
            f"libsvtav1 preset 3 crf 32 tune=0:enable-variance-boost=1\n"
            f"  film grain: " + (
                f"AV1 FGS preset {grain_name} (grav1synth, final steady-state segment)"
                if grain_name is not None else "disabled (None)"
            ) + "\n"
            f"  model: raw RealViformer 4× ({'fp16' if fp16 else 'fp32'}, "
            f"{'torch.compile ' + compile_mode if compile_step else 'eager'}), "
            f"input pixels {'native' if layout.decode_native else 'square'}, "
            f"active raster {layout.input_w}×{layout.input_h}, stream flow chunks "
            f"{FLOW_CHUNK_FRAMES}\n"
            f"  chunks: {len(chunks_list)} resumable chunk(s) of up to {chunk_frames} frames "
            f"(state carried across chunks; lead-in warm-up {leadin_frames} frames on restart)\n"
            f"  all original non-video streams/metadata preserved via mkvmerge; "
            f"total elapsed {format_duration(total_elapsed)}",
            flush=True,
        )
        return 0
    finally:
        ui.close()
        if ok:
            if keep_temp:
                print(f"Kept work directory: {work_dir}")
            else:
                shutil.rmtree(work_dir, ignore_errors=True)
        elif prepared and work_dir.exists():
            print(f"\nWork directory kept for resume: {work_dir}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RealViformer DVD MKV upscaler with streaming AV1 encoding and stream-preserving MKV remux. "
                    "Interlaced sources (field_order tt/bb/tb/bt) are automatically deinterlaced with bwdif.",
    )
    parser.add_argument("input", help="Input MKV containing a ripped DVD or clip of one")
    parser.add_argument(
        "--mode", "-m", choices=sorted(MODE_SUFFIX), required=True,
        help="4x (native 4x model on the active source raster), "
             "4x-2x (4x model then Lanczos downscale to 2x canvas), "
             "or 4x-3x (4x model then Lanczos downscale to 3x canvas); "
             "outputs use the full source display geometry x mode scale",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output MKV path or destination directory (default: next to input with mode suffix)",
    )
    parser.add_argument(
        "--input-pixels",
        choices=["native", "square"],
        default="native",
        help="Pixels fed to RealViformer: 'native' uses native storage active "
             "pixels for non-square SAR inputs and resizes the 4x output to "
             "the square-pixel display canvas; 'square' pre-normalizes to "
             "square-pixel display pixels before the model (default: native)",
    )
    parser.add_argument("--device", default="cuda:0", help="CUDA device (default: cuda:0)")
    parser.add_argument(
        "--chunk-seconds", type=float, default=600.0,
        help="Resumable chunk duration in seconds; completed chunks are saved "
             "and reused after interruption (default: 600)",
    )
    parser.add_argument(
        "--lead-in-frames", type=int, default=128,
        help="Warm-up source frames before each resumed chunk boundary to refill "
             "model recurrent context (default: 128)",
    )
    parser.add_argument(
        "--grain-preset", default=DEFAULT_GRAIN_PRESET, type=parse_grain_preset_arg,
        metavar="NAME|None",
        help="Fixed grav1synth AV1 FGS preset to embed in the final output "
             f"(default: {DEFAULT_GRAIN_PRESET}, Fujifilm Eterna 250D). "
             "Pass None to disable film grain synthesis. Choices: "
             + ", ".join(GRAIN_PRESETS) + ", None",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing final output")
    parser.add_argument(
        "--restart", action="store_true",
        help="Discard any existing resume work directory for this output and start over",
    )
    parser.add_argument(
        "--keep-temp", action="store_true",
        help="Keep the work/chunk directory (including after success)",
    )
    parser.add_argument(
        "--fp32", action="store_true",
        help="Disable fp16 autocast (slower; debugging only)",
    )
    parser.add_argument(
        "--no-compile", action="store_true",
        help="Disable torch.compile on the per-frame step (slower; debugging only)",
    )
    parser.add_argument(
        "--no-cuda-graph", action="store_true",
        help="Disable CUDA graph capture of the compiled per-frame step",
    )
    parser.add_argument(
        "--no-spynet-compile", action="store_true",
        help="Disable torch.compile for SPyNet flow estimation",
    )
    parser.add_argument(
        "--compile-mode", default="auto",
        choices=["auto", "default", "max-autotune", "max-autotune-no-cudagraphs"],
        help="torch.compile mode for the per-frame step; auto uses "
             "max-autotune-no-cudagraphs for long videos and default for short clips (default: auto)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.chunk_seconds <= 0:
        raise SystemExit("--chunk-seconds must be positive")
    if args.lead_in_frames < 0:
        raise SystemExit("--lead-in-frames must be non-negative")
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
