"""Shared helpers for worker/API/engine tests."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from enhancia_realviformer.config import Config
from enhancia_realviformer.converter import RunOutcome
from enhancia_realviformer.media import MediaInfo
from enhancia_realviformer.utils import read_json, write_json_atomic


def make_config(root: Path, **overrides) -> Config:
    input_dir = root / "input"
    output_dir = root / "output"
    state_dir = root / "state"
    for path in (input_dir, output_dir, state_dir):
        path.mkdir(parents=True, exist_ok=True)
    values = {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "state_dir": state_dir,
        "device": "cpu",
        "chunk_seconds": 1.0,
        "compile_step": False,
        "cuda_graph": False,
        "spynet_compile": False,
    }
    values.update(overrides)
    return Config(**values)


def make_mkv(config: Config, name: str = "movie.mkv", content: bytes = b"mkv") -> Path:
    path = Path(config.input_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def make_media(**overrides) -> MediaInfo:
    from fractions import Fraction

    values = {
        "path": Path("movie.mkv"),
        "width": 720,
        "height": 576,
        "sar": Fraction(64, 45),
        "disp_width": 1024,
        "disp_height": 576,
        "fps": Fraction(25, 1),
        "fps_source": "test",
        "packets": 250,
        "video_duration": 10.0,
        "video_start": 0.0,
        "duration": 10.0,
        "size": 1000,
        "codec": "mpeg2video",
        "pix_fmt": "yuv420p",
        "field_order": "progressive",
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "bt709",
        "color_primaries": "bt709",
        "video_index": 0,
        "streams": [],
        "format_tags": {},
    }
    values.update(overrides)
    return MediaInfo(**values)


def wait_until(predicate, timeout=5.0, message="condition not reached"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception:
            pass
        time.sleep(0.01)
    raise AssertionError(message)


class FakeConverter:
    """Deterministic converter test double supporting pause/cancel/failure."""

    def __init__(
        self,
        *,
        complete_event: threading.Event | None = None,
        fail_with: str | None = None,
        write_output: bool = False,
        write_checkpoint: bool = True,
        complete_after: int = 1,
    ):
        self.complete_event = complete_event
        self.fail_with = fail_with
        self.write_output = write_output
        self.write_checkpoint = write_checkpoint
        self.complete_after = complete_after
        self.calls: list[dict] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def __call__(self, job_id, parameters, config, control, on_progress):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            call_number = len(self.calls) + 1
            self.calls.append(
                {
                    "job_id": job_id,
                    "parameters": parameters,
                    "call_number": call_number,
                }
            )
        try:
            checkpoint_dir = Path(config.state_dir) / "checkpoints" / job_id
            work_dir = Path(config.state_dir) / "work" / job_id
            checkpoint = checkpoint_dir / "manifest.json"
            work_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            existing = read_json(checkpoint) or {}
            with self._lock:
                self.calls[-1]["previous_calls"] = int(existing.get("calls", 0))
            if self.write_checkpoint:
                existing.update(
                    {
                        "version": 1,
                        "calls": int(existing.get("calls", 0)) + 1,
                    }
                )
                write_json_atomic(checkpoint, existing)
                (work_dir / "progress.txt").write_text(
                    str(existing["calls"]), encoding="utf-8"
                )
            on_progress(25, 40)

            if self.fail_with is not None:
                raise RuntimeError(self.fail_with)

            deadline = time.monotonic() + 5.0
            while True:
                if control.stop_requested:
                    return RunOutcome.STOPPED
                if call_number >= self.complete_after and (
                    self.complete_event is None or self.complete_event.is_set()
                ):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("fake converter was not released")
                time.sleep(0.005)

            on_progress(90, 2)
            if self.write_output:
                from enhancia_realviformer.jobspec import resolve_submission

                resolved = resolve_submission(
                    parameters, config, check_existing=False
                )
                resolved.output_path.parent.mkdir(parents=True, exist_ok=True)
                resolved.output_path.write_bytes(b"output mkv")
            return RunOutcome.COMPLETED
        finally:
            with self._lock:
                self.active -= 1
