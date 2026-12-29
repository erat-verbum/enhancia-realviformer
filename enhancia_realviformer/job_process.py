"""Run each worker job in a fresh process so idle memory/VRAM is released."""
from __future__ import annotations

import dataclasses
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from .config import Config, work_dir_for
from .control import JobControl
from .utils import remove_path

_PATH_FIELDS = frozenset({
    "input_dir", "output_dir", "state_dir",
    "weights_path", "grain_dir", "cache_dir",
})
_ORPHAN_GRACE_SECONDS = 20.0


def _serialize_config(config: Config) -> dict:
    payload = {}
    for field in dataclasses.fields(Config):
        value = getattr(config, field.name)
        payload[field.name] = str(value) if isinstance(value, Path) else value
    return payload


def _deserialize_config(data: dict) -> Config:
    if not isinstance(data, dict):
        raise RuntimeError("invalid job config payload")
    values = dict(data)
    for name in _PATH_FIELDS:
        if name in values and values[name] is not None:
            values[name] = Path(values[name])
    return Config(**values)


def _write_message(stream, payload: dict) -> bool:
    if stream is None:
        return False
    try:
        stream.write(
            (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
            .encode("utf-8")
        )
        stream.flush()
        return True
    except (BrokenPipeError, OSError, ValueError):
        return False


def _relay_control(
    proc: subprocess.Popen,
    control: JobControl,
    stop_event: threading.Event,
    interval: float,
) -> None:
    sent: set[str] = set()
    while not stop_event.is_set():
        if proc.poll() is not None:
            return
        for action in ("pause", "suspend", "cancel", "shutdown"):
            if action in sent:
                continue
            if getattr(control, f"{action}_requested"):
                sent.add(action)
                if not _write_message(
                    proc.stdin, {"type": "control", "action": action}
                ):
                    return
        stop_event.wait(interval)


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _reap_orphans_if_pid1() -> None:
    if os.getpid() != 1:
        return
    for _ in range(100):
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _run_outcome(name: str):
    from .converter import RunOutcome

    if name == "completed":
        return RunOutcome.COMPLETED
    if name == "stopped":
        return RunOutcome.STOPPED
    raise RuntimeError(f"conversion worker returned invalid outcome: {name!r}")


class SubprocessConverter:
    """Callable JobManager converter that isolates one attempt in a child process."""

    def __init__(
        self,
        command: list[str] | None = None,
        *,
        control_interval: float = 0.02,
        abort_grace: float = 15.0,
        exit_grace: float = 10.0,
    ) -> None:
        self.command = list(command) if command is not None else None
        self.control_interval = control_interval
        self.abort_grace = abort_grace
        self.exit_grace = exit_grace

    def __call__(self, job_id, parameters, config, control, on_progress):
        return self._run(job_id, parameters, config, control, on_progress)

    def _run(self, job_id, parameters, config, control, on_progress):
        read_fd, write_fd = os.pipe()
        proc = None
        watcher = None
        watcher_stop = threading.Event()
        forced_kill = False
        outcome_name = None
        error_message = None
        terminal_at = None
        abort_at = None
        events_eof = False
        event_buffer = b""

        def consume(line: str) -> None:
            nonlocal outcome_name, error_message, terminal_at
            line = line.strip()
            if not line:
                return
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                return
            if not isinstance(message, dict):
                return
            kind = message.get("type")
            if kind == "progress":
                try:
                    percent = int(message.get("percent", 0))
                    raw_eta = message.get("eta_seconds")
                    eta = None if raw_eta is None else int(raw_eta)
                except (TypeError, ValueError, OverflowError):
                    return
                try:
                    on_progress(percent, eta)
                except Exception:
                    pass
            elif kind == "outcome":
                name = message.get("outcome")
                if name in ("completed", "stopped"):
                    outcome_name = name
                else:
                    error_message = (
                        f"conversion worker returned invalid outcome: {name!r}"
                    )
                if terminal_at is None:
                    terminal_at = time.monotonic()
            elif kind == "error":
                error_message = str(message.get("message") or "conversion failed")
                if terminal_at is None:
                    terminal_at = time.monotonic()

        def read_events(select_timeout: float) -> None:
            nonlocal events_eof, event_buffer
            if events_eof or read_fd < 0:
                return
            if not select.select([read_fd], [], [], select_timeout)[0]:
                return
            try:
                chunk = os.read(read_fd, 4096)
            except OSError:
                events_eof = True
                return
            if not chunk:
                events_eof = True
                if event_buffer:
                    consume(event_buffer.decode("utf-8", "replace"))
                    event_buffer = b""
                return
            event_buffer += chunk
            while b"\n" in event_buffer:
                raw_line, event_buffer = event_buffer.split(b"\n", 1)
                consume(raw_line.decode("utf-8", "replace"))

        try:
            command = (
                list(self.command)
                if self.command is not None
                else [sys.executable, "-m", "enhancia_realviformer.job_process"]
            )
            command.append(str(write_fd))
            env = os.environ.copy()
            env["REALVIFORMER_CACHE_DIR"] = str(config.cache_dir)
            root = str(Path(__file__).resolve().parent.parent)
            inherited = env.get("PYTHONPATH")
            env["PYTHONPATH"] = (
                root if not inherited else f"{root}{os.pathsep}{inherited}"
            )
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=None,
                stderr=None,
                pass_fds=(write_fd,),
                env=env,
                start_new_session=True,
            )
            os.close(write_fd)
            write_fd = -1
            _write_message(
                proc.stdin,
                {
                    "job_id": job_id,
                    "parameters": parameters,
                    "config": _serialize_config(config),
                },
            )
            watcher = threading.Thread(
                target=_relay_control,
                args=(proc, control, watcher_stop, self.control_interval),
                name=f"job-control-{job_id}",
                daemon=True,
            )
            watcher.start()

            while proc.poll() is None:
                if not events_eof:
                    read_events(0.05)
                else:
                    time.sleep(0.02)
                now = time.monotonic()
                if (
                    control.cancel_requested or control.shutdown_requested
                ) and abort_at is None:
                    abort_at = now
                if (
                    abort_at is not None
                    and now - abort_at > self.abort_grace
                ):
                    forced_kill = True
                    _kill_process_group(proc)
                    proc.wait()
                    break
                if (
                    terminal_at is not None
                    and now - terminal_at > self.exit_grace
                ):
                    forced_kill = True
                    _kill_process_group(proc)
                    proc.wait()
                    break

            if not events_eof and read_fd >= 0:
                while select.select([read_fd], [], [], 0)[0]:
                    read_events(0.0)
                    if events_eof:
                        break
                if event_buffer and not events_eof:
                    consume(event_buffer.decode("utf-8", "replace"))
                    event_buffer = b""
            proc.wait()
            returncode = proc.returncode
            if forced_kill:
                remove_path(work_dir_for(config, job_id))
        finally:
            watcher_stop.set()
            if watcher is not None:
                watcher.join(timeout=1.0)
            if proc is not None:
                if proc.poll() is None:
                    _kill_process_group(proc)
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        _kill_process_group(proc)
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            pass
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
            if read_fd != -1:
                try:
                    os.close(read_fd)
                except OSError:
                    pass
            if write_fd != -1:
                try:
                    os.close(write_fd)
                except OSError:
                    pass
            _reap_orphans_if_pid1()

        if outcome_name is not None:
            return _run_outcome(outcome_name)
        if error_message is not None:
            raise RuntimeError(error_message)
        if control.cancel_requested or control.shutdown_requested:
            return _run_outcome("stopped")
        if forced_kill:
            raise RuntimeError("conversion worker was terminated after timeout")
        raise RuntimeError(
            f"conversion worker exited unexpectedly (exit {returncode})"
        )


_DEFAULT_CONVERTER = SubprocessConverter()


def run_conversion_process(job_id, parameters, config, control, on_progress):
    """Default worker converter: execute one job attempt in a fresh process."""
    return _DEFAULT_CONVERTER(job_id, parameters, config, control, on_progress)


class _EventWriter:
    def __init__(self, fd: int, control: JobControl) -> None:
        self._stream = os.fdopen(fd, "w", encoding="utf-8", buffering=1)
        self._control = control
        self._lock = threading.Lock()
        self._failed = False

    def send(self, payload: dict) -> bool:
        if self._failed:
            return False
        try:
            with self._lock:
                self._stream.write(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                self._stream.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            self._failed = True
            self._control.request_shutdown()
            return False

    def close(self) -> None:
        try:
            self._stream.close()
        except Exception:
            pass


def _orphan_watchdog(done: threading.Event) -> None:
    if not done.wait(timeout=_ORPHAN_GRACE_SECONDS):
        try:
            os.killpg(os.getpgrp(), signal.SIGKILL)
        except OSError:
            pass


def _shutdown_inductor_workers() -> None:
    if "torch" not in sys.modules:
        return
    try:
        from torch._inductor.async_compile import shutdown_compile_workers

        shutdown_compile_workers()
    except Exception:
        pass


class _LineReader:
    """Line reader over a raw fd so daemon-thread shutdown cannot deadlock."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self._buffer = b""

    def readline(self) -> bytes | None:
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                line = self._buffer[:newline]
                self._buffer = self._buffer[newline + 1:]
                return line
            chunk = os.read(self._fd, 4096)
            if not chunk:
                if self._buffer:
                    line = self._buffer
                    self._buffer = b""
                    return line
                return None
            self._buffer += chunk


def _child_main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    if len(argv) < 2:
        print("job_process: missing event fd", file=sys.stderr, flush=True)
        return 2
    try:
        event_fd = int(argv[1])
    except ValueError:
        print("job_process: invalid event fd", file=sys.stderr, flush=True)
        return 2

    reader = _LineReader(0)
    try:
        first = reader.readline()
        if not first:
            raise RuntimeError("missing job start payload")
        start = json.loads(first.decode("utf-8"))
        job_id = start["job_id"]
        parameters = start["parameters"]
        config = _deserialize_config(start["config"])
        if not isinstance(parameters, dict):
            raise RuntimeError("job parameters must be an object")
    except Exception as exc:
        print(f"job_process: invalid start payload: {exc}", file=sys.stderr, flush=True)
        return 2

    control = JobControl()
    events = _EventWriter(event_fd, control)
    done = threading.Event()

    def on_progress(percent: int, eta_seconds: int | None) -> None:
        events.send({
            "type": "progress",
            "percent": int(percent),
            "eta_seconds": None if eta_seconds is None else int(eta_seconds),
        })

    def read_controls() -> None:
        try:
            while True:
                line = reader.readline()
                if line is None:
                    control.request_shutdown()
                    if not done.is_set():
                        threading.Thread(
                            target=_orphan_watchdog, args=(done,), daemon=True
                        ).start()
                    return
                try:
                    message = json.loads(line.decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(message, dict) or message.get("type") != "control":
                    continue
                action = message.get("action")
                if action == "pause":
                    control.request_pause()
                elif action == "suspend":
                    control.request_suspend()
                elif action == "cancel":
                    control.request_cancel()
                elif action == "shutdown":
                    control.request_shutdown()
        except Exception:
            control.request_shutdown()

    threading.Thread(
        target=read_controls, name="job-control-reader", daemon=True
    ).start()

    try:
        from .converter import run_conversion

        outcome = run_conversion(job_id, parameters, config, control, on_progress)
        name = getattr(outcome, "value", str(outcome))
        events.send({"type": "outcome", "outcome": name})
        return 0
    except BaseException as exc:
        events.send({
            "type": "error",
            "message": str(exc) or exc.__class__.__name__,
        })
        traceback.print_exc()
        return 1
    finally:
        done.set()
        _shutdown_inductor_workers()
        events.close()


if __name__ == "__main__":
    raise SystemExit(_child_main())
