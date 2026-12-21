#!/usr/bin/env python3
"""Upscale a DVD MKV with RealViformer and encode the result as AV1.

The input video is normalized to square-pixel display geometry, static black
bars are detected and removed from model computation, and the active picture is
streamed through the fastest validated raw RealViformer path (no pre-cleaning):
active-area crop, streaming recurrent inference with chunked SPyNet flow batches,
fp16 autocast, and torch.compile on the per-frame step.  The model runs at the
native active-source raster; the output restores the original bars to black in a
full source-derived canvas scaled by the selected mode.  Interlaced sources are
deinterlaced with bwdif before scaling/cropping.  The model output is piped
directly into libsvtav1 (preset 3, crf 32, tune=0:enable-variance-boost=1) as
10-bit yuv420p10le.  All non-video streams, chapters, attachments, and tags
from the original MKV are copied into the final output with mkvmerge.

Usage:
    .venv/bin/python dvd_upscale.py INPUT.mkv --mode 4x
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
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
from archs.realviformer_arch import RealViformer  # noqa: E402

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
    input_w: int          # decoded native active crop width (display pixels)
    input_h: int          # decoded native active crop height (display pixels)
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


def build_layout(mode: str, geom: Geometry) -> Layout:
    """Choose native RealViformer geometry and source-derived full-canvas scaling."""
    if mode not in MODE_SCALE:
        raise ValueError(f"Unknown mode: {mode}")
    mode_scale = MODE_SCALE[mode]
    input_w, input_h = geom.crop_w, geom.crop_h
    if input_w <= 0 or input_h <= 0:
        raise RuntimeError("Active crop geometry must be positive")

    # RealViformer has two 2x downsample stages, so the network raster must
    # divide by 4.  Pad the native active crop reflectively (like fast_4x.py)
    # instead of resampling it; the padded border is removed from the output.
    pad_w = 0 if input_w % 4 == 0 else 4 - (input_w % 4)
    pad_h = 0 if input_h % 4 == 0 else 4 - (input_h % 4)
    model_w = input_w + pad_w
    model_h = input_h + pad_h

    # Every mode runs the native 4x model on the active source raster; 4x-2x
    # and 4x-3x Lanczos-downscale the model output to their final canvas.
    model_out_w = input_w * 4
    model_out_h = input_h * 4
    active_w = input_w * mode_scale
    active_h = input_h * mode_scale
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
    filters.append(f"scale={media.disp_width}:{media.disp_height}:flags=bicubic")
    # Convert to RGB before cropping so exact (possibly odd) active-box edges
    # are preserved without yuv420 chroma-alignment constraints.
    filters.append("format=rgb24")
    filters.append(f"crop={geom.crop_w}:{geom.crop_h}:{geom.crop_x}:{geom.crop_y}")
    vf = ",".join(filters)
    err_log = temp_dir / f"ffmpeg_decode_{start_frame}.log"
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin", "-i", str(input_path),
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
    """Pipe one resumable chunk's model frames into libsvtav1 asynchronously."""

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
    ) -> None:
        self.output_path = Path(output_path)
        self.layout = layout
        self.fps = fps
        self.fps_text = f"{fps.numerator}/{fps.denominator}"
        self.ui = ui
        self.proc: subprocess.Popen | None = None
        self.proc_stderr = None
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
        self.thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.thread.start()

    def _start(self) -> None:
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
        self.proc_stderr = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=self.proc_stderr,
        )

    def _stderr_text(self) -> str:
        if self.proc_stderr is None:
            return ""
        try:
            self.proc_stderr.seek(0)
            return self.proc_stderr.read().decode(errors="replace")[-4000:]
        except Exception:
            return ""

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
                payload, frames = item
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

    def _enqueue(self, payload, frames: int) -> None:
        if self._closed:
            raise RuntimeError("AV1 writer is closed")
        while True:
            if self.error is not None:
                raise self.error
            if self.stop_event.is_set():
                raise RuntimeError("AV1 writer is aborted")
            try:
                self.queue.put((payload, int(frames)), timeout=0.1)
                return
            except queue.Full:
                continue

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
        value = (
            value.clamp_(0.0, 1.0)
            .mul_(65535.0)
            .round_()
            .clamp_(0.0, 65535.0)
            .to(torch.uint16)
            .permute(1, 2, 0)
            .contiguous()
        )
        cpu = value.to(device="cpu", non_blocking=False)
        self._enqueue(cpu, 1)

    def _cleanup_proc(self, *, terminate: bool = False) -> int | None:
        proc = self.proc
        self.proc = None
        rc = None
        if proc is not None:
            if terminate and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            if terminate and proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            try:
                rc = proc.wait(timeout=5 if terminate else None)
            except Exception:
                try:
                    proc.kill()
                    rc = proc.wait()
                except Exception:
                    rc = proc.poll()
        if self.proc_stderr is not None:
            try:
                self.proc_stderr.close()
            except Exception:
                pass
            self.proc_stderr = None
        return rc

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
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        self.thread.join(timeout=10.0)
        self._cleanup_proc(terminate=True)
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
        proc = self.proc
        rc = None
        stderr = ""
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            rc = proc.wait()
            stderr = self._stderr_text()
            self.proc = None
        if self.proc_stderr is not None:
            try:
                self.proc_stderr.close()
            except Exception:
                pass
            self.proc_stderr = None
        if rc is not None and rc != 0:
            raise RuntimeError(f"AV1 encoder failed (exit {rc}): {stderr}")
        if rc is not None and (
            not self.output_path.exists() or self.output_path.stat().st_size == 0
        ):
            raise RuntimeError("AV1 encoder produced no output file")
        return self.output_path, self.total_frames


# ---------------------------------------------------------------------------
# RealViformer model and streaming recurrent inference
# ---------------------------------------------------------------------------

def load_model(weights_path: Path, device: torch.device) -> RealViformer:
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
    return model


def step_frame(model: RealViformer, x_i: torch.Tensor, feat_prop: torch.Tensor | None,
               flow: torch.Tensor | None):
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

    inp_dec_level2 = model.up3_2(latent)
    inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
    inp_dec_level2 = model.reduce_chan_level2(inp_dec_level2)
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
    out = out + F.interpolate(x_i, scale_factor=4, mode="bilinear", align_corners=False)
    return out, feat_prop


class _CompiledStep(torch.nn.Module):
    def __init__(self, model: RealViformer):
        super().__init__()
        self.model = model

    def forward(self, x_i: torch.Tensor, feat_prop: torch.Tensor, flow: torch.Tensor):
        out, feat = step_frame(self.model, x_i, feat_prop, flow)
        return out, feat


def _warmup_compile_step(
    model: RealViformer,
    device: torch.device,
    in_h: int,
    in_w: int,
    fp16: bool,
) -> tuple[float, torch.nn.Module]:
    wrapper = _CompiledStep(model).to(device).eval()
    compiled = torch.compile(wrapper, mode="default")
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
            torch.cuda.synchronize(device)
            compile_seconds = time.time() - t0
    del xw, seq, flow, feat
    torch.cuda.empty_cache()
    return compile_seconds, compiled


@dataclass
class ModelRuntime:
    model: RealViformer
    compiled_step: torch.nn.Module | None
    device: torch.device
    fp16: bool


@torch.inference_mode()
def run_chunk_inference(
    runtime: ModelRuntime,
    layout: Layout,
    batches,
    writer: AV1Writer,
    leadin_frames: int,
) -> tuple[int, int]:
    """Stream one resumable chunk through RealViformer.

    `batches` yields [1,F,3,H,W] uint8 RGB tensors.  Flow estimation runs on
    chunks of F frames (plus the previous frame for continuity) while the
    recurrent feature state carries continuously across the whole chunk.
    Returns (frames_processed_including_leadin, frames_emitted_to_writer).
    """
    model = runtime.model
    compiled_step = runtime.compiled_step
    device = runtime.device
    autocast_dtype = torch.float16 if runtime.fp16 else torch.float32
    ctx_enabled = runtime.fp16
    feat_prop = None
    prev_frame = None
    processed = 0
    emitted = 0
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
                    flows = model.get_flow(batch)
            else:
                seq = torch.cat([prev_frame, batch], dim=1)
                flows = model.get_flow(seq)
            had_prev = prev_frame is not None
            for j in range(n):
                x_i = batch[:, j]
                if not had_prev:
                    flow = None if j == 0 else flows[:, j - 1]
                else:
                    flow = flows[:, j]
                if compiled_step is not None and flow is not None:
                    if feat_prop is None:
                        raise RuntimeError("compiled step called before initial frame")
                    out, feat_prop = compiled_step(
                        x_i.clone(memory_format=torch.contiguous_format),
                        feat_prop.contiguous(),
                        flow.clone(memory_format=torch.contiguous_format),
                    )
                else:
                    out, feat_prop = step_frame(model, x_i, feat_prop, flow)
                processed += 1
                if processed > leadin_frames:
                    if layout.pad_w or layout.pad_h:
                        out = out[..., layout.pad_h * 4:, layout.pad_w * 4:]
                    if (out.shape[-2], out.shape[-1]) != (
                            layout.model_out_h, layout.model_out_w):
                        raise RuntimeError(
                            f"Unexpected model output shape {tuple(out.shape)}; "
                            f"expected 1x3x{layout.model_out_h}x{layout.model_out_w}"
                        )
                    writer.append_frame_gpu(out)
                    emitted += 1
            prev_frame = batch[:, -1:].contiguous()
            del batch, flows, seq
    return processed, emitted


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
    data = dict(identity)
    data.update({
        "version": 1,
        "chunks": [],
        "source_complete": False,
        "total_frames": 0,
    })
    _atomic_write_json(manifest_path, data)
    return data, manifest_path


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
        layout = build_layout(args.mode, geom)
        ui.update(frames=1, total_frames=1,
                  extra=f"active source {geom.crop_w}×{geom.crop_h} at "
                        f"({geom.crop_x},{geom.crop_y}) · model in "
                        f"{layout.input_w}×{layout.input_h}"
                        + (f" (pad +{layout.pad_w}/+{layout.pad_h} → "
                           f"{layout.model_w}×{layout.model_h})"
                           if layout.pad_w or layout.pad_h else "")
                        + f" · model out {layout.model_out_w}×{layout.model_out_h} "
                          f"· output {layout.output_w}×{layout.output_h}")
        ui.finish_stage(
            f"active {geom.crop_w}×{geom.crop_h} @({geom.crop_x},{geom.crop_y}) "
            f"[{geom.note}]; model {layout.input_w}×{layout.input_h}"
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
        chunk_multiple = lcm(quantum, 4)
        requested_frames = max(1, int(round(args.chunk_seconds * float(media.fps))))
        chunk_frames = max(
            chunk_multiple,
            int(round(requested_frames / chunk_multiple)) * chunk_multiple,
        )
        leadin_frames = max(0, int(args.lead_in_frames))
        fp16 = not args.fp32
        compile_step = not args.no_compile
        weights_path = DEFAULT_WEIGHTS
        identity = {
            "input": str(input_path),
            "input_size": input_path.stat().st_size,
            "output": str(output),
            "mode": args.mode,
            "fps": f"{media.fps.numerator}/{media.fps.denominator}",
            "field_order": media.field_order,
            "deinterlace": deinterlace,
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
            model = load_model(weights_path, device)
            compiled_step = None
            compile_s = 0.0
            if compile_step:
                compile_s, compiled_step = _warmup_compile_step(
                    model, device, layout.model_h, layout.model_w, fp16
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            load_s = time.monotonic() - t0
            runtime = ModelRuntime(
                model=model, compiled_step=compiled_step,
                device=device, fp16=fp16,
            )
            ui.update(frames=1, total_frames=1,
                      extra=f"device {args.device} · raw RealViformer 4× · "
                            f"raster {layout.model_w}×{layout.model_h} · "
                            f"{'fp16' if fp16 else 'fp32'} · "
                            f"stream flow chunks {FLOW_CHUNK_FRAMES} · "
                            f"{'torch.compile' if compile_step else 'eager'}")
            ui.finish_stage(
                f"loaded in {load_s:.2f}s; weights {weights_path.name}, "
                f"{'fp16 autocast' if fp16 else 'fp32'}, "
                + (f"compile warmup {compile_s:.2f}s" if compile_step else "eager step")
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
        while not source_complete:
            chunks_list = manifest["chunks"]
            completed = int(chunks_list[-1]["end"]) if chunks_list else 0
            if completed >= total_hint:
                source_complete = True
                manifest["source_complete"] = True
                manifest["total_frames"] = completed
                _atomic_write_json(manifest_path, manifest)
                break
            leadin_actual = min(leadin_frames, completed)
            decode_start = completed - leadin_actual
            chunk_index = len(chunks_list)
            partial_path = work_dir / f"chunk_{chunk_index:05d}.partial.mkv"
            final_path = work_dir / f"chunk_{chunk_index:05d}.mkv"
            partial_path.unlink(missing_ok=True)
            final_path.unlink(missing_ok=True)
            decode_error: list[str] = []
            chunks_iter = ffmpeg_frame_chunks(
                input_path, media, geom, layout, work_dir,
                chunk_frames=FLOW_CHUNK_FRAMES,
                on_decode_error=decode_error.append,
                start_frame=decode_start,
                max_frames=leadin_actual + chunk_frames,
            )
            prefetched_chunks = _PrefetchChunks(chunks_iter, maxsize=2)
            label = (
                f"chunk {chunk_index + 1} · raster "
                f"{layout.model_w}×{layout.model_h} · out "
                f"{layout.output_w}×{layout.output_h}"
            )
            writer = AV1Writer(
                partial_path, layout, media.fps, ui,
                skip_frames=0,
                progress_base=completed,
                label=label,
            )
            t_chunk = time.monotonic()
            try:
                if runtime is None:
                    raise RuntimeError("RealViformer model runtime is not loaded")
                _processed, _emitted = run_chunk_inference(
                    runtime, layout, prefetched_chunks, writer, leadin_actual
                )
                partial_video, written_chunk = writer.close()
            except BaseException:
                writer.abort()
                raise
            finally:
                try:
                    prefetched_chunks.close()
                except Exception:
                    pass
                try:
                    chunks_iter.close()
                except Exception:
                    pass
            infer_s += time.monotonic() - t_chunk
            writer = None
            if decode_error:
                raise RuntimeError(f"Input decode failed: {decode_error[-1]}")
            if written_chunk == 0:
                partial_path.unlink(missing_ok=True)
                if completed == 0:
                    raise RuntimeError("RealViformer produced no frames")
                source_complete = True
                manifest["source_complete"] = True
                manifest["total_frames"] = completed
                _atomic_write_json(manifest_path, manifest)
                break
            os.replace(partial_video, final_path)
            size = final_path.stat().st_size
            entry = {
                "index": chunk_index,
                "start": completed,
                "end": completed + written_chunk,
                "frames": written_chunk,
                "file": final_path.name,
                "size": size,
            }
            chunks_list.append(entry)
            manifest["chunks"] = chunks_list
            manifest["total_frames"] = entry["end"]
            if written_chunk < chunk_frames:
                source_complete = True
                manifest["source_complete"] = True
            _atomic_write_json(manifest_path, manifest)
            processed_this_run += written_chunk
            ui.update(
                frames=entry["end"],
                extra=f"saved chunk {chunk_index + 1} "
                      f"({written_chunk} frames, {size / 1e6:.1f} MB) · raster "
                      f"{layout.model_w}×{layout.model_h}",
            )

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
        verify_output(output, media, layout, written_frames, ui)

        ok = True
        total_elapsed = time.monotonic() - started
        print(
            f"\nDone: {output}\n"
            f"  video: AV1 10-bit yuv420p10le BT.709 limited, "
            f"{layout.output_w}×{layout.output_h}, "
            f"{written_frames} frames at {media.fps.numerator}/{media.fps.denominator} fps, "
            f"libsvtav1 preset 3 crf 32 tune=0:enable-variance-boost=1\n"
            f"  model: raw RealViformer 4× ({'fp16' if fp16 else 'fp32'}, "
            f"{'torch.compile' if compile_step else 'eager'}), active raster "
            f"{layout.input_w}×{layout.input_h}, stream flow chunks "
            f"{FLOW_CHUNK_FRAMES}\n"
            f"  chunks: {len(chunks_list)} resumable chunk(s) of up to {chunk_frames} frames "
            f"(lead-in warm-up {leadin_frames} frames)\n"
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
    parser.add_argument("--device", default="cuda:0", help="CUDA device (default: cuda:0)")
    parser.add_argument(
        "--chunk-seconds", type=float, default=300.0,
        help="Resumable chunk duration in seconds; completed chunks are saved "
             "and reused after interruption (default: 300)",
    )
    parser.add_argument(
        "--lead-in-frames", type=int, default=128,
        help="Warm-up source frames before each resumed chunk boundary to refill "
             "model recurrent context (default: 128)",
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
