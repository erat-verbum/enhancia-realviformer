"""Resumable end-to-end RealViformer -> AV1 -> remux -> verify pipeline."""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from math import gcd, lcm
from pathlib import Path

from . import checkpoints, frames, grain, media as media_mod
from .config import DEFAULT_GRAIN_DIR, DEFAULT_WEIGHTS_PATH
from .control import JobControl
from .errors import ChunkAborted
from .jobspec import JobOptions
from .media import (
    Layout,
    MediaInfo,
    build_layout,
    detect_geometry,
    needs_deinterlace,
    probe_json,
    probe_media,
    source_color_conversion,
    source_color_tone_map,
)
from .progress import TimelineUI, format_duration
from .utils import publish_file, remove_path, write_json_atomic
from .writer import AV1Writer


class RunOutcome(str, Enum):
    COMPLETED = "completed"
    STOPPED = "stopped"


@dataclass
class RunResult:
    outcome: RunOutcome
    output_path: Path | None
    frames: int
    chunks_total: int
    chunks_reused: int
    processed_frames: int
    elapsed_seconds: float


def _load_runtime(weights_path: Path, layout: Layout, device: str, **kwargs):
    from . import model

    return model.create_runtime(weights_path, layout, device, **kwargs)


def _release_runtime(runtime) -> None:
    if runtime is None:
        return
    from . import model

    model.release_runtime(runtime)


def _run_inference(
    runtime,
    layout: Layout,
    batches,
    writer,
    leadin_frames: int,
    *,
    feat_prop,
    prev_frame,
    abort_check,
):
    from . import model

    return model.run_chunk_inference(
        runtime,
        layout,
        batches,
        writer,
        leadin_frames,
        feat_prop=feat_prop,
        prev_frame=prev_frame,
        abort_check=abort_check,
    )


def _run_command(
    cmd: list[str], description: str, control: JobControl | None = None
) -> str:
    with tempfile.TemporaryFile() as output:
        proc = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if control is not None and control.abort_requested:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise ChunkAborted()
            time.sleep(0.05)
        rc = proc.returncode
        output.seek(0)
        text = output.read().decode(errors="replace")
    if rc != 0:
        raise RuntimeError(
            f"{description} failed (exit {rc}):\n{text[-4000:]}"
        )
    return text


def mux_output(
    chunk_paths: list[Path],
    source: Path,
    media: MediaInfo,
    temp_dir: Path,
    final_path: Path,
    ui: TimelineUI,
    control: JobControl | None = None,
) -> None:
    ui.stage(4, "Mux MKV (stitch chunks + preserve original streams)")
    if not chunk_paths:
        raise RuntimeError("No completed chunks to mux")
    if len(chunk_paths) == 1:
        joined = chunk_paths[0]
    else:
        joined = Path(temp_dir) / "video_joined.mkv"
        joined.unlink(missing_ok=True)
        cmd = ["mkvmerge", "-q", "-o", str(joined)]
        for index, chunk in enumerate(chunk_paths):
            if index:
                cmd.append("+")
            cmd.append(str(chunk))
        _run_command(cmd, "mkvmerge chunk stitching", control)
    # The new video track starts at 0; delay it by the original video stream's
    # container start offset so relative audio/subtitle timing matches source.
    delay_ms = int(round(max(media.video_start, 0.0) * 1000.0))
    final_path = Path(final_path)
    tmp_final = final_path.parent / f".{final_path.name}.mkvmerge.tmp"
    tmp_final.unlink(missing_ok=True)
    cmd = ["mkvmerge", "-q", "-o", str(tmp_final), "--no-video", str(source)]
    if delay_ms:
        cmd += ["--sync", f"0:{delay_ms}"]
    cmd.append(str(joined))
    try:
        _run_command(cmd, "mkvmerge final remux", control)
        os.replace(tmp_final, final_path)
    except BaseException:
        tmp_final.unlink(missing_ok=True)
        raise
    ui.finish_stage(
        f"mkvmerge remux complete ({len(chunk_paths)} chunk(s)), "
        f"video delay {delay_ms} ms, "
        f"size {final_path.stat().st_size / (1024 ** 3):.2f} GiB"
    )


def validate_output_probe(
    data: dict,
    media: MediaInfo,
    layout: Layout,
    expected_frames: int,
) -> list[str]:
    streams = data.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    if len(videos) != 1:
        return [f"Expected one video stream in output, found {len(videos)}"]
    v = videos[0]
    problems: list[str] = []
    if v.get("codec_name") != "av1":
        problems.append(f"codec={v.get('codec_name')} (expected av1)")
    if (int(v.get("width", 0)), int(v.get("height", 0))) != (
        layout.output_w, layout.output_h
    ):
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
        problems.append(
            f"color_transfer={v.get('color_transfer')} (expected bt709)"
        )
    if v.get("color_primaries") != "bt709":
        problems.append(
            f"color_primaries={v.get('color_primaries')} (expected bt709)"
        )
    fps = media_mod.parse_fraction(v.get("avg_frame_rate")) or media_mod.parse_fraction(
        v.get("r_frame_rate")
    )
    if fps != media.fps:
        problems.append(f"fps={fps} (expected {media.fps})")
    packets = int(v.get("nb_read_packets") or 0)
    if expected_frames and packets != expected_frames:
        problems.append(f"frames={packets} (written {expected_frames})")

    def non_video_sig(stream_list: list[dict]) -> list[tuple[str, str]]:
        return [
            (str(s.get("codec_type")), str(s.get("codec_name")))
            for s in stream_list if s.get("codec_type") != "video"
        ]

    out_sig = non_video_sig(streams)
    src_sig = non_video_sig(media.streams)
    if out_sig != src_sig:
        problems.append(f"non-video streams {out_sig} != source {src_sig}")
    return problems


def inspect_grain_headers(
    output: Path, grain_preset: str, control: JobControl | None = None
) -> list[str]:
    problems: list[str] = []
    try:
        headers = _run_command(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(output),
                "-map", "0:v:0", "-c", "copy", "-bsf:v", "trace_headers",
                "-frames:v", "1", "-f", "null", "-",
            ],
            "film grain header inspection",
            control,
        )
    except ChunkAborted:
        raise
    except Exception as exc:
        problems.append(
            "could not inspect film grain headers: " + str(exc)[-500:]
        )
        return problems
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
    return problems


def verify_output(
    output: Path,
    media: MediaInfo,
    layout: Layout,
    expected_frames: int,
    ui: TimelineUI,
    grain_preset: str | None = None,
    control: JobControl | None = None,
) -> None:
    ui.stage(5, "Verify output")
    data = probe_json(output, count_packets=True, control=control)
    problems = validate_output_probe(data, media, layout, expected_frames)
    if grain_preset is not None:
        problems.extend(
            inspect_grain_headers(output, grain_preset, control=control)
        )
    if control is not None and control.stop_requested:
        raise ChunkAborted()
    if problems:
        raise RuntimeError("Output verification failed: " + "; ".join(problems))
    streams = data.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    packets = int(videos[0].get("nb_read_packets") or 0) if videos else 0
    non_video_count = sum(
        1 for s in streams if s.get("codec_type") != "video"
    )
    ui.update(
        extra=f"codec av1 10-bit · {layout.output_w}×{layout.output_h} · "
              f"fps {media.fps} · frames {packets or expected_frames} · "
              f"colour bt709/tv",
    )
    ui.finish_stage(
        f"AV1 10-bit yuv420p10le {layout.output_w}×{layout.output_h}, "
        f"{packets or expected_frames} frames, "
        f"{media.fps.numerator}/{media.fps.denominator} fps, "
        f"BT.709 limited-range tagged, {non_video_count} source non-video stream(s) preserved"
    )


def _compute_chunk_frames(media: MediaInfo, chunk_seconds: float) -> int:
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    quantum = media.fps.numerator // gcd(
        media.fps.numerator, 1000 * media.fps.denominator
    )
    chunk_multiple = lcm(quantum, frames.FLOW_CHUNK_FRAMES)
    requested_frames = max(1, int(round(chunk_seconds * float(media.fps))))
    return max(
        chunk_multiple,
        int(round(requested_frames / chunk_multiple)) * chunk_multiple,
    )


def upscale_mkv(
    input_path: Path,
    output_path: Path,
    options: JobOptions,
    *,
    checkpoint_dir: Path,
    work_dir: Path,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    grain_dir: Path = DEFAULT_GRAIN_DIR,
    device: str = "cuda:0",
    chunk_seconds: float = 600.0,
    lead_in_frames: int = 128,
    fp16: bool = True,
    compile_step: bool = True,
    compile_mode: str = "auto",
    cuda_graph: bool = True,
    spynet_compile: bool = True,
    control: JobControl | None = None,
    on_progress=None,
    restart: bool = False,
) -> RunResult:
    input_path = Path(input_path)
    output_path = Path(output_path)
    checkpoint_dir = Path(checkpoint_dir)
    work_dir = Path(work_dir)
    weights_path = Path(weights_path)
    grain_dir = Path(grain_dir)
    control = control or JobControl()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input MKV not found: {input_path}")
    if output_path.suffix.lower() != ".mkv":
        raise RuntimeError("Output filename must end in .mkv")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Output already exists: {output_path}")
    if lead_in_frames < 0:
        raise ValueError("lead_in_frames must be non-negative")

    grain_name = options.grain_preset
    grain_hash = ""
    if grain_name is not None:
        grain_source = grain.grain_preset_path(grain_name, grain_dir)
        if not grain_source.is_file():
            raise RuntimeError(
                f"Grain preset file missing: {grain_source} "
                "(expected grav1synth files in grain_presets/grav1synth)"
            )
        grain_hash = grain.grain_table_digest(grain_name, grain_dir)

    ui = TimelineUI(on_progress=on_progress)
    ui.start()
    started = time.monotonic()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staged_output = output_path.parent / (
        f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex}.partial.mkv"
    )
    runtime = None
    prefetched = None
    chunks_iter = None
    writer = None
    feat_prop = None
    prev_frame = None
    feat_prop_end = None
    prev_frame_end = None
    current_grain_table: Path | None = None
    manifest: dict | None = None
    manifest_path: Path | None = None
    resumed_chunks: list[dict] = []
    completed_frames = 0
    processed_this_run = 0
    stopped = False
    runtime_info: dict = {}

    def stopped_result() -> RunResult:
        chunks = manifest.get("chunks", []) if manifest else []
        return RunResult(
            outcome=RunOutcome.STOPPED,
            output_path=None,
            frames=completed_frames,
            chunks_total=len(chunks),
            chunks_reused=len(resumed_chunks),
            processed_frames=processed_this_run,
            elapsed_seconds=time.monotonic() - started,
        )

    try:
        if control.stop_requested:
            return stopped_result()

        # 1. Analyze input media
        ui.stage(0, f"Analyze input MKV · {input_path.name}")
        media = probe_media(input_path)
        deinterlace = needs_deinterlace(media)
        audio_streams = [
            s for s in media.streams if s.get("codec_type") == "audio"
        ]
        sub_streams = [
            s for s in media.streams if s.get("codec_type") == "subtitle"
        ]
        deint_text = "bwdif deinterlace" if deinterlace else "no deinterlace"
        ui.update(
            extra=f"{media.codec} {media.width}×{media.height} SAR {media.sar} → "
                  f"display {media.disp_width}×{media.disp_height} · "
                  f"fps {media.fps} ({media.fps_source}) · "
                  f"field_order {media.field_order} ({deint_text}) · "
                  f"{media.packets} video packets · "
                  f"{len(audio_streams)} audio / {len(sub_streams)} subtitle stream(s)",
        )
        ui.finish_stage(
            f"{media.codec} {media.width}×{media.height} SAR {media.sar}, "
            f"{media.packets} packets, fps {media.fps.numerator}/{media.fps.denominator} "
            f"(effective from {media.fps_source}), field_order {media.field_order} "
            f"({deint_text}), "
            f"{len(audio_streams)} audio + {len(sub_streams)} subtitle streams"
        )
        if control.stop_requested:
            return stopped_result()

        # 2. Geometry
        ui.stage(1, "Detect active picture geometry")
        geom = detect_geometry(input_path, media)
        layout = build_layout(options.mode, geom, media, options.input_pixels)
        raster_text = (
            "input pixels native (output resize)" if layout.decode_native
            else "input pixels square (pre-normalize)"
        )
        ui.update(
            extra=f"active source {geom.crop_w}×{geom.crop_h} at "
                  f"({geom.crop_x},{geom.crop_y}) · {raster_text} · "
                  f"model in {layout.input_w}×{layout.input_h}"
            + (f" (pad +{layout.pad_w}/+{layout.pad_h} → "
               f"{layout.model_w}×{layout.model_h})"
               if layout.pad_w or layout.pad_h else "")
            + f" · model out {layout.model_out_w}×{layout.model_out_h} "
              f"· output {layout.output_w}×{layout.output_h}",
        )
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
        if control.stop_requested:
            return stopped_result()

        chunk_frames = _compute_chunk_frames(media, chunk_seconds)
        leadin_frames = max(0, int(lead_in_frames))
        color_conversion = source_color_conversion(media)
        identity = {
            "input": str(input_path),
            "input_size": input_path.stat().st_size,
            "output": str(output_path),
            "mode": options.mode,
            "fps": f"{media.fps.numerator}/{media.fps.denominator}",
            "field_order": media.field_order,
            "deinterlace": deinterlace,
            "input_pixels": options.input_pixels,
            "color_conversion": list(color_conversion) if color_conversion else None,
            "color_tone_map": source_color_tone_map(media),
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
            "flow_chunk_frames": frames.FLOW_CHUNK_FRAMES,
            "weights": str(weights_path),
            "weights_size": weights_path.stat().st_size
            if weights_path.is_file() else 0,
            "fp16": fp16,
            "compile_step": compile_step,
            "compile_mode": compile_mode if compile_step else "none",
            "grain_preset": grain_name if grain_name is not None else "None",
            "grain_table_sha256": grain_hash,
            "grain_table_mode": "grav1synth-final-segment-v1",
        }
        manifest, manifest_path = checkpoints.prepare_checkpoints(
            checkpoint_dir, work_dir, identity, restart
        )
        resumed_chunks = list(manifest.get("chunks", []))
        completed_frames = int(
            manifest.get("total_frames")
            or (resumed_chunks[-1]["end"] if resumed_chunks else 0)
        )
        resumed_frames = completed_frames
        source_complete = bool(manifest.get("source_complete", False))
        total_hint = max(int(media.packets), 1)
        if resumed_chunks:
            print(
                f"Resume: {len(resumed_chunks)} saved chunk(s), "
                f"{resumed_frames} frames already complete in {checkpoint_dir}",
                flush=True,
            )
        if source_complete:
            print(
                "Resume: all source chunks are already complete; "
                "skipping model inference and re-running stitch/mux/verify.",
                flush=True,
            )
        if control.stop_requested:
            return stopped_result()

        # 3. Load RealViformer model
        ui.stage(
            2,
            "Load RealViformer weights"
            + (" + compile per-frame step" if compile_step else ""),
        )
        if source_complete:
            ui.finish_stage("all source chunks already complete; skipping model load")
        else:
            t0 = time.monotonic()
            runtime, runtime_info = _load_runtime(
                weights_path,
                layout,
                device,
                fp16=fp16,
                compile_step=compile_step,
                compile_mode=compile_mode,
                cuda_graph=cuda_graph,
                spynet_compile=spynet_compile,
                total_packets=media.packets,
            )
            load_s = time.monotonic() - t0
            resolved_mode = runtime_info.get("compile_mode", "eager")
            compile_s = float(runtime_info.get("compile_seconds", 0.0))
            ui.update(
                extra=f"device {device} · raw RealViformer 4× · "
                      f"raster {layout.model_w}×{layout.model_h} · "
                      f"{'fp16' if fp16 else 'fp32'} · "
                      f"stream flow chunks {frames.FLOW_CHUNK_FRAMES} · "
                      f"{'torch.compile ' + resolved_mode if compile_step else 'eager'}",
            )
            ui.finish_stage(
                f"loaded in {load_s:.2f}s; weights {weights_path.name}, "
                f"{'fp16 autocast' if fp16 else 'fp32'}, "
                + (
                    f"compile ({resolved_mode}) warmup {compile_s:.2f}s"
                    if compile_step else "eager step"
                )
            )
        if control.stop_requested:
            return stopped_result()

        # 4. Resumable chunked upscale + streaming AV1 encoding
        ui.stage(
            3,
            "Upscale + AV1 encode",
            total_frames=total_hint,
            start_frames=resumed_frames if resumed_chunks else 0,
        )
        if resumed_chunks:
            ui.update(
                frames=resumed_frames,
                extra=f"resumed {len(resumed_chunks)} chunk(s), "
                      f"{resumed_frames} frames saved · raster "
                      f"{layout.model_w}×{layout.model_h}",
            )
        infer_s = 0.0
        if not source_complete:
            if runtime is None:
                raise RuntimeError("RealViformer model runtime is not loaded")
            loaded_state = None
            if hasattr(runtime, "model"):
                loaded_state = checkpoints.load_chunk_state(
                    checkpoint_dir,
                    resumed_frames,
                    layout,
                    runtime.model.num_feat,
                    fp16,
                )
            decode_error: list[str] = []
            if loaded_state is not None:
                feat_cpu, prev_cpu = loaded_state
                initial_leadin = 0
                decode_start = resumed_frames
                chunks_iter = None
                if resumed_frames > 0:
                    seek_time = frames.keyframe_seek_time(input_path, resumed_frames)
                    if seek_time is not None:
                        try:
                            import torch

                            prev_active = prev_cpu[
                                0, 0, :, layout.pad_h:, layout.pad_w:
                            ]
                            prev_active_u8 = (
                                prev_active * 255.0
                            ).round().clamp_(0, 255).to(torch.uint8)
                            chunks_iter = frames.open_aligned_seek_stream(
                                input_path,
                                media,
                                geom,
                                layout,
                                work_dir,
                                seek_time,
                                prev_active_u8,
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
                    chunks_iter = frames.ffmpeg_frame_chunks(
                        input_path,
                        media,
                        geom,
                        layout,
                        work_dir,
                        chunk_frames=frames.FLOW_CHUNK_FRAMES,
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
                chunks_iter = frames.ffmpeg_frame_chunks(
                    input_path,
                    media,
                    geom,
                    layout,
                    work_dir,
                    chunk_frames=frames.FLOW_CHUNK_FRAMES,
                    on_decode_error=decode_error.append,
                    start_frame=decode_start,
                    max_frames=None,
                )
            prefetched = frames.PrefetchChunks(chunks_iter, maxsize=2)
            reader = frames.ChunkFrameReader(prefetched)
            chunk_index = len(manifest.get("chunks", []))
            first_chunk = True
            while not source_complete:
                if control.stop_requested:
                    stopped = True
                    break
                leadin_actual = initial_leadin if first_chunk else 0
                total_needed = leadin_actual + chunk_frames
                chunk_batches = reader.take(total_needed)
                partial_path = work_dir / f"chunk_{chunk_index:05d}.partial.mkv"
                partial_path.unlink(missing_ok=True)
                chunk_target = checkpoint_dir / checkpoints.chunk_filename(chunk_index)
                chunk_target.unlink(missing_ok=True)
                label = (
                    f"chunk {chunk_index + 1} · raster "
                    f"{layout.model_w}×{layout.model_h} · out "
                    f"{layout.output_w}×{layout.output_h}"
                )
                chunk_grain_table = None
                if grain_name is not None:
                    chunk_grain_table = (
                        work_dir / f".grain_chunk_{chunk_index:05d}.tbl"
                    )
                    grain.write_chunk_grain_table(
                        grain_name,
                        completed_frames,
                        chunk_grain_table,
                        grain_dir,
                    )
                    current_grain_table = chunk_grain_table
                writer = AV1Writer(
                    partial_path,
                    layout,
                    media.fps,
                    ui,
                    progress_base=completed_frames,
                    label=label,
                    grain_table=chunk_grain_table,
                )
                t_chunk = time.monotonic()
                try:
                    processed, emitted, feat_prop_end, prev_frame_end = (
                        _run_inference(
                            runtime,
                            layout,
                            chunk_batches,
                            writer,
                            leadin_actual,
                            feat_prop=feat_prop,
                            prev_frame=prev_frame,
                            abort_check=lambda: control.abort_requested,
                        )
                    )
                    partial_video, written_chunk = writer.close()
                except ChunkAborted:
                    writer.abort()
                    writer = None
                    partial_path.unlink(missing_ok=True)
                    if chunk_grain_table is not None:
                        chunk_grain_table.unlink(missing_ok=True)
                        current_grain_table = None
                    stopped = True
                    break
                except BaseException:
                    writer.abort()
                    writer = None
                    partial_path.unlink(missing_ok=True)
                    if chunk_grain_table is not None:
                        chunk_grain_table.unlink(missing_ok=True)
                        current_grain_table = None
                    raise
                writer = None
                if chunk_grain_table is not None:
                    chunk_grain_table.unlink(missing_ok=True)
                    current_grain_table = None
                if written_chunk != emitted:
                    partial_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Chunk wrote {written_chunk} frames, expected {emitted}"
                    )
                if decode_error:
                    partial_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Input decode failed: {decode_error[-1]}"
                    )
                if emitted == 0:
                    partial_path.unlink(missing_ok=True)
                    if completed_frames == 0:
                        raise RuntimeError("RealViformer produced no frames")
                    manifest["source_complete"] = True
                    manifest["total_frames"] = completed_frames
                    write_json_atomic(manifest_path, manifest)
                    source_complete = True
                    break
                try:
                    os.replace(partial_video, chunk_target)
                except OSError:
                    shutil.move(str(partial_video), str(chunk_target))
                size = chunk_target.stat().st_size
                end_frame = completed_frames + emitted
                state_snapshot = None
                if feat_prop_end is not None and prev_frame_end is not None:
                    state_snapshot = (
                        feat_prop_end.detach().to("cpu", copy=True),
                        prev_frame_end.detach().to("cpu", copy=True),
                    )
                if state_snapshot is not None:
                    checkpoints.save_state_atomic(
                        checkpoints.state_path(checkpoint_dir),
                        end_frame,
                        state_snapshot[0],
                        state_snapshot[1],
                    )
                    manifest["state"] = {"file": "state.pt", "frame": end_frame}
                else:
                    manifest.pop("state", None)
                entry = {
                    "index": chunk_index,
                    "start": completed_frames,
                    "end": end_frame,
                    "frames": emitted,
                    "file": chunk_target.name,
                    "size": size,
                }
                manifest["chunks"].append(entry)
                manifest["total_frames"] = end_frame
                is_source_end = emitted < chunk_frames
                if is_source_end:
                    manifest["source_complete"] = True
                write_json_atomic(manifest_path, manifest)
                infer_s += time.monotonic() - t_chunk
                processed_this_run += emitted
                completed_frames = end_frame
                feat_prop = feat_prop_end
                prev_frame = prev_frame_end
                first_chunk = False
                chunk_index += 1
                ui.update(
                    frames=end_frame,
                    extra=f"saved chunk {chunk_index} "
                          f"({emitted} frames, {size / 1e6:.1f} MB) · raster "
                          f"{layout.model_w}×{layout.model_h}",
                )
                if is_source_end:
                    source_complete = True
                    break

            if prefetched is not None:
                prefetched.close()
                prefetched = None
            if chunks_iter is not None:
                try:
                    chunks_iter.close()
                except Exception:
                    pass
                chunks_iter = None
            if stopped:
                return stopped_result()
            if decode_error:
                raise RuntimeError(f"Input decode failed: {decode_error[-1]}")
            if not source_complete:
                raise RuntimeError("Chunk loop ended before source completed")

        # Release model/GPU resources before mux/verify.
        feat_prop = None
        prev_frame = None
        feat_prop_end = None
        prev_frame_end = None
        _release_runtime(runtime)
        runtime = None

        if control.stop_requested:
            stopped = True
            return stopped_result()

        chunks_list = manifest.get("chunks", [])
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
        chunk_paths = [checkpoint_dir / entry["file"] for entry in chunks_list]
        try:
            mux_output(
                chunk_paths,
                input_path,
                media,
                work_dir,
                staged_output,
                ui,
                control=control,
            )
        except ChunkAborted:
            stopped = True
            return stopped_result()

        # 6. Verify container/video properties before atomic publish.
        try:
            verify_output(
                staged_output,
                media,
                layout,
                written_frames,
                ui,
                grain_preset=grain_name,
                control=control,
            )
        except ChunkAborted:
            stopped = True
            return stopped_result()
        if control.stop_requested:
            stopped = True
            return stopped_result()
        publish_file(staged_output, output_path)

        total_elapsed = time.monotonic() - started
        resolved_mode = runtime_info.get(
            "compile_mode", compile_mode if compile_step else "eager"
        )
        print(
            f"\nDone: {output_path}\n"
            f"  video: AV1 10-bit yuv420p10le BT.709 limited, "
            f"{layout.output_w}×{layout.output_h}, "
            f"{written_frames} frames at {media.fps.numerator}/{media.fps.denominator} fps, "
            f"SVT-AV1 preset 3 crf 32 tune=0 variance-boost=1\n"
            f"  film grain: " + (
                f"AV1 FGS preset {grain_name} (grav1synth, final steady-state segment)"
                if grain_name is not None else "disabled (None)"
            ) + "\n"
            f"  model: raw RealViformer 4× ({'fp16' if fp16 else 'fp32'}, "
            f"{'torch.compile ' + resolved_mode if compile_step else 'eager'}), "
            f"input pixels {'native' if layout.decode_native else 'square'}, "
            f"active raster {layout.input_w}×{layout.input_h}\n"
            f"  chunks: {len(chunks_list)} resumable chunk(s) of up to {chunk_frames} "
            f"frames (state carried across chunks; lead-in warm-up "
            f"{lead_in_frames} frames on restart)\n"
            f"  all original non-video streams/metadata preserved via mkvmerge; "
            f"total elapsed {format_duration(total_elapsed)}",
            flush=True,
        )
        stopped = False
        return RunResult(
            outcome=RunOutcome.COMPLETED,
            output_path=output_path,
            frames=written_frames,
            chunks_total=len(chunks_list),
            chunks_reused=len(resumed_chunks),
            processed_frames=processed_this_run,
            elapsed_seconds=total_elapsed,
        )
    finally:
        if writer is not None:
            try:
                writer.abort()
            except Exception:
                pass
        if current_grain_table is not None:
            with contextlib.suppress(FileNotFoundError):
                current_grain_table.unlink()
        if prefetched is not None:
            try:
                prefetched.close()
            except Exception:
                pass
        if chunks_iter is not None:
            try:
                chunks_iter.close()
            except Exception:
                pass
        feat_prop = None
        prev_frame = None
        feat_prop_end = None
        prev_frame_end = None
        if runtime is not None:
            try:
                _release_runtime(runtime)
            except Exception:
                pass
        with contextlib.suppress(FileNotFoundError):
            staged_output.unlink()
        remove_path(work_dir)
        ui.close()
