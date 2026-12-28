"""Media probing, active-picture geometry and model layout."""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .errors import ChunkAborted

MODE_SCALE = {"4x": 4, "4x-2x": 2, "4x-3x": 3}
INPUT_PIXELS = ("native", "square")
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
    color_transfer: str
    color_primaries: str
    video_index: int
    streams: list[dict]
    format_tags: dict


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


@dataclass
class Layout:
    mode: str
    mode_scale: int
    input_w: int
    input_h: int
    pad_w: int
    pad_h: int
    model_w: int
    model_h: int
    model_out_w: int
    model_out_h: int
    output_w: int
    output_h: int
    active_w: int
    active_h: int
    pad_x: int
    pad_y: int
    vf_chain: str
    input_pixels: str = "native"
    decode_native: bool = False
    decode_crop_x: int = 0
    decode_crop_y: int = 0
    decode_crop_w: int = 0
    decode_crop_h: int = 0


def needs_deinterlace(media: MediaInfo) -> bool:
    order = media.field_order.strip().lower()
    return order in {"tt", "bb", "tb", "bt"} or "interlac" in order


_UNKNOWN_COLOR_TAGS = {"", "unknown", "unspecified", "reserved"}
_ZSCALE_PRIMARIES = frozenset({
    "bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "film",
    "bt2020", "smpte428", "smpte431", "smpte432", "jedec-p22", "ebu3213",
})
_ZSCALE_TRANSFERS = frozenset({
    "bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "linear",
    "log100", "log316", "iec61966-2-4", "iec61966-2-1", "bt2020-10",
    "bt2020-12", "smpte2084", "arib-std-b67",
})
_HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67"})
_TONE_MAP_ALGORITHM = "hable"


def source_color_conversion(media: MediaInfo) -> tuple[str, str] | None:
    """Return explicit (primaries, transfer) zscale can convert to BT.709."""
    primaries = media.color_primaries.strip().lower()
    transfer = media.color_transfer.strip().lower()
    if primaries in _UNKNOWN_COLOR_TAGS or transfer in _UNKNOWN_COLOR_TAGS:
        return None
    if primaries not in _ZSCALE_PRIMARIES or transfer not in _ZSCALE_TRANSFERS:
        return None
    if primaries == "bt709" and transfer == "bt709":
        return None
    return primaries, transfer


def source_color_tone_map(media: MediaInfo) -> str | None:
    """Return the HDR-to-SDR tone-mapping algorithm, if conversion needs it."""
    conversion = source_color_conversion(media)
    if conversion is None or conversion[1] not in _HDR_TRANSFERS:
        return None
    return _TONE_MAP_ALGORITHM


def parse_fraction(value: str | None) -> Fraction | None:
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


def probe_json(path: Path, count_packets: bool = False, control=None) -> dict:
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
    if control is None:
        return json.loads(subprocess.check_output(cmd, text=True))
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err)
        while proc.poll() is None:
            if control.abort_requested:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise ChunkAborted()
            time.sleep(0.05)
        out.seek(0)
        err.seek(0)
        stdout = out.read().decode(errors="replace")
        stderr = err.read().decode(errors="replace")
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(
            proc.returncode, cmd, output=stdout, stderr=stderr
        )
    return json.loads(stdout)


def probe_media(path: Path) -> MediaInfo:
    path = Path(path)
    data = probe_json(path, count_packets=True)
    streams = data.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise RuntimeError(f"No video stream found in {path}")
    if len(video_streams) > 1:
        raise RuntimeError(
            f"Expected one video stream in {path}, found {len(video_streams)}"
        )
    v = video_streams[0]
    width, height = int(v["width"]), int(v["height"])
    sar = parse_fraction(v.get("sample_aspect_ratio")) or Fraction(1, 1)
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
    if vdur is not None and vdur <= 0:
        vdur = None
    if not vdur and fmt_duration:
        # Without a track DURATION tag, the container duration includes the
        # video start offset.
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
        best = min(
            STANDARD_FPS,
            key=lambda item: abs(float(item) - float(candidate)) / float(item),
        )
        if abs(float(best) - float(candidate)) / float(best) <= 0.02:
            fps = best
            fps_source = (
                f"{source} effective={float(candidate):.6f} snapped={best}"
            )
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
        color_transfer=str(v.get("color_transfer", "") or ""),
        color_primaries=str(v.get("color_primaries", "") or ""),
        video_index=int(v.get("index", 0)),
        streams=streams,
        format_tags=dict(data.get("format", {}).get("tags", {})),
    )


def _sample_luma(path: Path, media: MediaInfo) -> tuple[list[float], list[float]]:
    """Decode a few seek samples at normalized display size and average luma."""
    import numpy as np

    rows_acc: list[list[float]] = []
    cols_acc: list[list[float]] = []
    span = max(media.video_duration - 1.0, 0.1)
    positions = [
        media.video_start + span * fraction
        for fraction in (0.12, 0.28, 0.5, 0.72, 0.88)
    ]
    frame_bytes = media.disp_width * media.disp_height
    sample_filters = []
    if needs_deinterlace(media):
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
    rows = np.median(np.asarray(rows_acc, dtype=np.float32), axis=0).tolist()
    cols = np.median(np.asarray(cols_acc, dtype=np.float32), axis=0).tolist()
    return rows, cols


def geometry_from_luma(
    rows: list[float],
    cols: list[float],
    display_w: int,
    display_h: int,
    threshold: float = 0.5,
) -> Geometry:
    if rows:
        ys = [i for i, value in enumerate(rows) if value > threshold]
        xs = [i for i, value in enumerate(cols) if value > threshold]
    else:
        ys, xs = [], []
    if not ys or not xs:
        return Geometry(
            display_w, display_h, 0, 0, display_w, display_h,
            display_w / max(display_h, 1), "no-sample/full frame",
        )
    ay0, ay1 = ys[0], ys[-1] + 1
    ax0, ax1 = xs[0], xs[-1] + 1
    crop_w = max(1, min(ax1, display_w) - max(ax0, 0))
    crop_h = max(1, min(ay1, display_h) - max(ay0, 0))
    crop_x = max(0, min(ax0, display_w - 1))
    crop_y = max(0, min(ay0, display_h - 1))
    crop_w = min(crop_w, display_w - crop_x)
    crop_h = min(crop_h, display_h - crop_y)
    note = (
        f"active picture cols {crop_x}-{crop_x + crop_w} ({crop_w}px), "
        f"rows {crop_y}-{crop_y + crop_h} ({crop_h}px); "
        f"bars left/right/top/bottom="
        f"{crop_x}/{display_w - (crop_x + crop_w)}/"
        f"{crop_y}/{display_h - (crop_y + crop_h)}"
    )
    return Geometry(
        display_w=display_w,
        display_h=display_h,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
        active_aspect=crop_w / max(crop_h, 1),
        note=note,
    )


def detect_geometry(path: Path, media: MediaInfo) -> Geometry:
    rows, cols = _sample_luma(path, media)
    return geometry_from_luma(rows, cols, media.disp_width, media.disp_height)


def map_display_span_to_storage(
    start: int, size: int, storage_dim: int, display_dim: int
) -> tuple[int, int]:
    if storage_dim == display_dim:
        return start, size
    x0 = int(round(start * storage_dim / display_dim))
    x1 = int(round((start + size) * storage_dim / display_dim))
    x0 = max(0, min(storage_dim - 1, x0))
    x1 = max(x0 + 1, min(storage_dim, x1))
    return x0, x1 - x0


def build_layout(
    mode: str,
    geom: Geometry,
    media: MediaInfo | None = None,
    input_pixels: str = "native",
) -> Layout:
    """Choose RealViformer raster geometry and source-derived full-canvas scaling."""
    if mode not in MODE_SCALE:
        raise ValueError(f"Unknown mode: {mode}")
    if input_pixels not in INPUT_PIXELS:
        raise ValueError(f"Unknown input pixels mode: {input_pixels}")
    mode_scale = MODE_SCALE[mode]
    if geom.crop_w <= 0 or geom.crop_h <= 0:
        raise RuntimeError("Active crop geometry must be positive")

    use_native = bool(
        input_pixels == "native" and media is not None
        and (media.width != media.disp_width or media.height != media.disp_height)
    )
    if use_native:
        decode_x, decode_w = map_display_span_to_storage(
            geom.crop_x, geom.crop_w, media.width, media.disp_width
        )
        decode_y, decode_h = map_display_span_to_storage(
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
    # divide by 4.  Pad the active crop reflectively instead of resampling it;
    # the padded border is removed from the output.
    pad_w = 0 if input_w % 4 == 0 else 4 - (input_w % 4)
    pad_h = 0 if input_h % 4 == 0 else 4 - (input_h % 4)
    model_w = input_w + pad_w
    model_h = input_h + pad_h

    # Every mode runs the native 4x model on the active source raster; 4x-2x
    # and 4x-3x Lanczos-downscale the model output to their final canvas.
    model_out_w = input_w * 4
    model_out_h = input_h * 4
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
        mode=mode,
        mode_scale=mode_scale,
        input_w=input_w,
        input_h=input_h,
        pad_w=pad_w,
        pad_h=pad_h,
        model_w=model_w,
        model_h=model_h,
        model_out_w=model_out_w,
        model_out_h=model_out_h,
        output_w=output_w,
        output_h=output_h,
        active_w=active_w,
        active_h=active_h,
        pad_x=pad_x,
        pad_y=pad_y,
        vf_chain=chain,
        input_pixels="native" if use_native else "square",
        decode_native=use_native,
        decode_crop_x=decode_x,
        decode_crop_y=decode_y,
        decode_crop_w=decode_w,
        decode_crop_h=decode_h,
    )


def decode_filter(
    media: MediaInfo,
    geom: Geometry,
    layout: Layout,
    start_frame: int = 0,
    max_frames: int | None = None,
) -> str:
    fps_text = f"{media.fps.numerator}/{media.fps.denominator}"
    filters = [f"fps={fps_text}"]
    # bwdif must run before trim/setpts: those filters drop the interlaced frame
    # metadata, after which bwdif becomes a no-op even with deint=all.
    if needs_deinterlace(media):
        filters.append("bwdif=mode=send_frame:parity=auto:deint=all")
    if start_frame > 0 or max_frames is not None:
        trim_end = (
            f":end_frame={start_frame + max_frames}"
            if max_frames is not None else ""
        )
        filters.append(f"trim=start_frame={start_frame}{trim_end}")
        filters.append("setpts=PTS-STARTPTS")
    if layout.decode_native:
        filters.append("format=rgb24")
        filters.append(
            f"crop={layout.decode_crop_w}:{layout.decode_crop_h}:"
            f"{layout.decode_crop_x}:{layout.decode_crop_y}"
        )
    else:
        filters.append(
            f"scale={media.disp_width}:{media.disp_height}:flags=bicubic"
        )
        filters.append("format=rgb24")
        filters.append(
            f"crop={geom.crop_w}:{geom.crop_h}:{geom.crop_x}:{geom.crop_y}"
        )
    conversion = source_color_conversion(media)
    if conversion is not None:
        primaries, transfer = conversion
        if transfer in _HDR_TRANSFERS:
            filters.append("format=gbrpf32le")
            filters.append(
                "zscale=matrixin=gbr:rangein=full:"
                f"primariesin={primaries}:transferin={transfer}:"
                "matrix=gbr:range=full:primaries=bt709:"
                "transfer=linear:npl=100"
            )
            filters.append(
                f"tonemap=tonemap={_TONE_MAP_ALGORITHM}:desat=0"
            )
            filters.append(
                "zscale=matrixin=gbr:rangein=full:"
                "primariesin=bt709:transferin=linear:"
                "matrix=gbr:range=full:primaries=bt709:transfer=bt709"
            )
        else:
            filters.append("format=gbrp")
            filters.append(
                "zscale=matrixin=gbr:rangein=full:"
                f"primariesin={primaries}:transferin={transfer}:"
                "matrix=gbr:range=full:primaries=bt709:transfer=bt709"
            )
        filters.append("format=rgb24")
    return ",".join(filters)
