"""Streaming RGB -> AV1 writer for one resumable chunk."""
from __future__ import annotations

import queue
import shutil
import subprocess
import tempfile
import threading
from fractions import Fraction
from pathlib import Path

from .media import Layout


class AV1Writer:
    """Pipe one resumable chunk's model frames into AV1 asynchronously.

    ffmpeg preprocesses RGB48LE to 10-bit YUV Y4M; the pinned SvtAv1EncApp
    encodes with the fixed worker settings, and ffmpeg remuxes the IVF stream
    into the chunk Matroska file.  With a fixed FGS grain table an extra
    --film-grain/--fgs-table pair is passed to SVT-AV1.
    """

    def __init__(
        self,
        output_path: Path,
        layout: Layout,
        fps: Fraction,
        ui,
        *,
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
        self.total_frames = 0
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
        if shutil.which("SvtAv1EncApp") is None:
            raise RuntimeError(
                "SvtAv1EncApp not found on PATH (required for AV1 encoding)"
            )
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
        ]
        if self.grain_table is not None:
            svt_cmd += [
                "--film-grain", "1", "--fgs-table", str(self.grain_table),
            ]
        svt_cmd += ["--progress", "0", "-b", "-"]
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
                payload, frames, event, slot = item
                if event is not None:
                    event.synchronize()
                if self.proc is None:
                    self._start()
                try:
                    if hasattr(payload, "numpy"):
                        import numpy as np

                        arr = payload.numpy()
                        if arr.dtype.byteorder == ">":
                            arr = arr.byteswap()
                        data = arr.view(np.uint8).reshape(-1)
                    else:
                        data = payload
                    assert self.proc is not None and self.proc.stdin is not None
                    self.proc.stdin.write(data)
                except (BrokenPipeError, OSError) as exc:
                    raise RuntimeError(
                        f"AV1 encoder pipe closed: {self._stderr_text()}"
                    ) from exc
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
                    try:
                        self._free_slots.put_nowait(slot)
                    except queue.Full:
                        pass
                raise self.error
            if self.stop_event.is_set():
                if slot is not None:
                    try:
                        self._free_slots.put_nowait(slot)
                    except queue.Full:
                        pass
                raise RuntimeError("AV1 writer is aborted")
            try:
                self.queue.put((payload, int(frames), event, slot), timeout=0.1)
                return
            except queue.Full:
                continue

    def _ensure_ring(self, device) -> None:
        if self._ring_ready:
            return
        self._ring_ready = True
        import torch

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

    def _send_quantized_gpu(self, frame) -> None:
        import torch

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

    def append_quantized_gpu(self, frame) -> None:
        """Queue an already quantized uint16 NHWC [H,W,3] GPU frame."""
        import torch

        if (frame.shape[0], frame.shape[1], frame.shape[2]) != (
            self.layout.model_out_h, self.layout.model_out_w, 3
        ):
            raise ValueError(
                f"Unexpected quantized output shape {tuple(frame.shape)}"
            )
        if frame.dtype != torch.uint16:
            raise ValueError(f"Expected uint16 quantized frame, got {frame.dtype}")
        if not frame.is_cuda:
            cpu = frame.contiguous().to(device="cpu")
            self._enqueue(cpu, 1)
            return
        self._send_quantized_gpu(frame)

    def append_frame_gpu(self, frame) -> None:
        """Convert one GPU/CPU [1,3,H,W] or [3,H,W] RGB [0,1] frame to RGB48."""
        import torch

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
        if (value.shape[1], value.shape[2]) != (
            self.layout.model_out_h, self.layout.model_out_w
        ):
            raise ValueError(
                f"Unexpected output raster {value.shape[1]}x{value.shape[2]} "
                f"(expected {self.layout.model_out_h}x{self.layout.model_out_w})"
            )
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
            self._send_quantized_gpu(q)
        else:
            self._enqueue(q, 1)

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
