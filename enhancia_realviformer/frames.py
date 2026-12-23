"""Streaming frame decode from ffmpeg and chunk-boundary seeking."""
from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path

from .media import Layout, MediaInfo, Geometry, decode_filter

FLOW_CHUNK_FRAMES = 16


def _decode_stderr_text(log_path: Path) -> str:
    try:
        return Path(log_path).read_text(errors="replace")[-4000:]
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
    import numpy as np
    import torch

    vf = decode_filter(media, geom, layout, start_frame, max_frames)
    temp_dir = Path(temp_dir)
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
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=err_file,
    )
    frame_bytes = layout.input_w * layout.input_h * 3
    stream = proc.stdout
    assert stream is not None
    frames_read = 0
    normal_end = False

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
                normal_end = True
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
        if normal_end:
            # EOF from the decoder: let it exit and report real decode errors.
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        else:
            # Consumer stopped early (chunk limit/pause/shutdown/abort): stop
            # the decoder promptly without treating the resulting pipe close as
            # an input decode failure.
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        err_file.close()
        if (
            normal_end
            and on_decode_error is not None
            and proc.returncode not in (0, None)
        ):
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


def keyframe_seek_time(
    input_path: Path, target_frame: int, min_pre_roll: int = 16
) -> float | None:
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


def open_aligned_seek_stream(
    input_path: Path,
    media: MediaInfo,
    geom: Geometry,
    layout: Layout,
    temp_dir: Path,
    key_time: float,
    prev_active_u8,
    on_decode_error=None,
    max_scan_frames: int = 256,
):
    """Open ffmpeg at a keyframe and drop frames through prev_active_u8."""
    import torch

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
            for item in raw:
                yield item
        finally:
            try:
                raw.close()
            except Exception:
                pass

    return aligned_gen()


class PrefetchChunks:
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
        kind = sentinel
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


class ChunkFrameReader:
    """Take exact per-chunk frame counts from a continuous batch stream."""

    def __init__(self, batches) -> None:
        self._batches = iter(batches)
        self._leftover = None
        self._exhausted = False

    def take(self, max_frames: int):
        produced = 0
        while produced < max_frames:
            if self._leftover is not None:
                batch = self._leftover
                self._leftover = None
            else:
                if self._exhausted:
                    break
                try:
                    batch = next(self._batches)
                except StopIteration:
                    self._exhausted = True
                    break
            n = int(batch.shape[1])
            if n <= 0:
                continue
            take = min(n, max_frames - produced)
            if take < n:
                piece = batch[:, :take]
                self._leftover = batch[:, take:]
            else:
                piece = batch
            produced += take
            yield piece
