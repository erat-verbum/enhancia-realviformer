"""Terminal timeline / progress display and worker progress callback."""
from __future__ import annotations

import sys
import threading
import time
from typing import Callable

STAGES = [
    "Analyze",
    "Geometry",
    "Load model",
    "Upscale + AV1",
    "Mux MKV",
    "Verify",
]


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "--:--:--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


class TimelineUI:
    def __init__(
        self,
        on_progress: Callable[[int, int | None], None] | None = None,
    ) -> None:
        self.on_progress = on_progress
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
        self._last_progress_callback = 0.0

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

    def _notify_progress_locked(self) -> None:
        callback = self.on_progress
        if callback is None or self.total_frames <= 0:
            return
        now = time.monotonic()
        if now - self._last_progress_callback < 1.0:
            return
        self._last_progress_callback = now
        frames = min(max(self.frames, 0), self.total_frames)
        percent = min(99, int(frames * 100 / self.total_frames))
        elapsed = now - self.stage_start
        done_this_run = frames - self.start_frames
        fps = done_this_run / elapsed if elapsed > 0.5 and done_this_run > 0 else 0.0
        eta = int(round((self.total_frames - frames) / fps)) if fps > 0 else None
        try:
            callback(percent, eta)
        except Exception:
            pass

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
            self._last_progress_callback = 0.0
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
            self._notify_progress_locked()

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
