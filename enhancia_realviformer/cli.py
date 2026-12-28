"""Command-line entry point: worker server, direct local upscale and HTTP client."""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import os
import signal
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

from .config import Config, ensure_runtime_dirs
from .control import JobControl
from .grain import DEFAULT_GRAIN_PRESET, parse_grain_preset
from .jobspec import JobOptions
from .media import INPUT_PIXELS, MODE_SCALE
from .utils import remove_path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_REQUEST_TIMEOUT = 3600.0


def maybe_reexec(argv: list[str] | None = None) -> None:
    """Use a configured/repository virtualenv when invoked with another Python."""
    if os.environ.get("_ENHANCIA_REALVIFORMER_VENV"):
        return
    try:
        current = Path(sys.executable).resolve()
    except OSError:
        return
    candidates = []
    configured = os.environ.get("REALVIFORMER_PYTHON")
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(PROJECT_ROOT / ".venv/bin/python")
    for venv in candidates:
        if not venv.is_file() or not os.access(venv, os.X_OK):
            continue
        try:
            if venv.resolve() == current:
                continue
        except OSError:
            continue
        old_guard = os.environ.get("_ENHANCIA_REALVIFORMER_VENV")
        old_path = os.environ.get("PYTHONPATH")
        os.environ["_ENHANCIA_REALVIFORMER_VENV"] = "1"
        os.environ["PYTHONPATH"] = (
            str(PROJECT_ROOT)
            if not old_path else f"{PROJECT_ROOT}{os.pathsep}{old_path}"
        )
        args = list(sys.argv[1:] if argv is None else argv)
        try:
            os.execv(
                str(venv),
                [str(venv), "-m", "enhancia_realviformer", *args],
            )
        except OSError:
            if old_guard is None:
                os.environ.pop("_ENHANCIA_REALVIFORMER_VENV", None)
            else:
                os.environ["_ENHANCIA_REALVIFORMER_VENV"] = old_guard
            if old_path is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_path
            continue


def _grain_arg(value: str):
    try:
        return parse_grain_preset(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _request(base_url: str, method: str, path: str, payload=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    try:
        req = urllib.request.Request(
            base_url.rstrip("/") + path, data=data, method=method, headers=headers
        )
        with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT) as response:
            body = response.read()
            if not body:
                return response.status, None
            try:
                return response.status, json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError("invalid JSON response from worker") from exc
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
            try:
                detail = json.loads(body).get("error", body.decode("utf-8", "replace"))
            except Exception:
                detail = body.decode("utf-8", "replace")
        finally:
            exc.close()
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"request failed: {reason}") from exc


def _submit_payload(args) -> dict:
    payload: dict = {"input": args.input}
    if args.output is not None:
        payload["output"] = args.output
    options: dict = {}
    if getattr(args, "mode", None) is not None:
        options["mode"] = args.mode
    if hasattr(args, "grain_preset"):
        options["grain_preset"] = args.grain_preset
    if getattr(args, "input_pixels", None) is not None:
        options["input_pixels"] = args.input_pixels
    if options:
        payload["options"] = options
    return payload


def _add_media_options(parser: argparse.ArgumentParser, *, for_directory: bool = False):
    if for_directory:
        parser.add_argument("--mode", choices=sorted(MODE_SCALE), default=None)
        parser.add_argument(
            "--grain-preset",
            type=_grain_arg,
            default=argparse.SUPPRESS,
            metavar="NAME|None",
            help="Bundled AV1 FGS preset (case-insensitive), or None to disable",
        )
        parser.add_argument("--input-pixels", choices=INPUT_PIXELS, default=None)
    else:
        parser.add_argument(
            "--mode", choices=sorted(MODE_SCALE), default="4x-3x",
            help="Output display scale: 4x, 4x-2x or 4x-3x (default: 4x-3x)",
        )
        parser.add_argument(
            "--grain-preset", type=_grain_arg, default=DEFAULT_GRAIN_PRESET,
            metavar="NAME|None",
            help=f"Bundled AV1 FGS preset (default: {DEFAULT_GRAIN_PRESET}), "
                 "or None to disable",
        )
        parser.add_argument(
            "--input-pixels", choices=INPUT_PIXELS, default="native",
            help="Model pixels: native anamorphic or pre-normalized square "
                 "(default: native)",
        )


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="enhancia-realviformer")
    ap.add_argument(
        "--url",
        default=os.getenv("WORKER_URL", "http://127.0.0.1:8080"),
        help="worker API base URL for client commands",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the worker and HTTP API")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)

    upscale = sub.add_parser(
        "upscale", help="run the same engine directly without a worker/API"
    )
    upscale.add_argument("input")
    upscale.add_argument(
        "-o", "--output", default=None,
        help="Output MKV path or destination directory "
             "(default: <input stem> - Upscaled.mkv next to input)",
    )
    _add_media_options(upscale)

    submit = sub.add_parser("submit", help="submit one MKV upscale job to the worker")
    submit.add_argument("input")
    submit.add_argument("-o", "--output", default=None)
    _add_media_options(submit, for_directory=True)

    sub.add_parser("list", help="list jobs")
    for name in ("status", "pause", "suspend", "resume", "cancel", "delete"):
        cmd = sub.add_parser(name, help=f"{name} a job")
        cmd.add_argument("job_id")
    return ap


def _run_client(args) -> int:
    base = args.url
    try:
        if args.command == "submit":
            _status, data = _request(base, "POST", "/jobs", _submit_payload(args))
        elif args.command == "list":
            _status, data = _request(base, "GET", "/jobs")
        elif args.command == "status":
            _status, data = _request(base, "GET", f"/jobs/{args.job_id}")
        elif args.command in ("pause", "suspend", "resume", "cancel"):
            _status, data = _request(
                base, "POST", f"/jobs/{args.job_id}/{args.command}"
            )
        elif args.command == "delete":
            _status, data = _request(base, "DELETE", f"/jobs/{args.job_id}")
            if data is None:
                data = {"deleted": True}
        else:  # pragma: no cover - argparse enforces subcommands
            raise RuntimeError(f"unknown command: {args.command}")
    except RuntimeError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(data, ensure_ascii=False))
    return 0


def _resolve_output(input_path: Path, raw_output: str | None) -> Path:
    default_name = f"{input_path.stem} - Upscaled.mkv"
    if raw_output is None:
        return input_path.parent / default_name
    if raw_output.endswith(os.sep) or Path(raw_output).expanduser().is_dir():
        return Path(raw_output).expanduser() / default_name
    return Path(raw_output).expanduser()


def run_upscale(args) -> int:
    try:
        input_path = Path(args.input).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: invalid input path: {exc}", file=sys.stderr)
        return 1
    if not input_path.is_file():
        print(f"ERROR: input MKV not found: {input_path}", file=sys.stderr)
        return 1
    if input_path.suffix.lower() != ".mkv":
        print("ERROR: input must be an .mkv file", file=sys.stderr)
        return 1
    raw_output_path = _resolve_output(input_path, args.output)
    if raw_output_path.suffix.lower() != ".mkv":
        print("ERROR: output filename must end in .mkv", file=sys.stderr)
        return 1
    try:
        output_path = raw_output_path.expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: invalid output path: {exc}", file=sys.stderr)
        return 1
    if (
        raw_output_path.exists()
        or raw_output_path.is_symlink()
        or output_path.exists()
        or output_path.is_symlink()
    ):
        print(f"ERROR: output already exists: {raw_output_path}", file=sys.stderr)
        return 1
    if args.mode not in MODE_SCALE:
        print(f"ERROR: unknown mode: {args.mode}", file=sys.stderr)
        return 1
    try:
        grain_name = parse_grain_preset(args.grain_preset)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.input_pixels not in INPUT_PIXELS:
        print(f"ERROR: unknown input pixels mode: {args.input_pixels}", file=sys.stderr)
        return 1
    config = Config()
    try:
        Path(config.cache_dir).mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(
            f"ERROR: cannot create cache directory {config.cache_dir}: {exc}",
            file=sys.stderr,
        )
        return 1
    work_root = output_path.parent / f".{output_path.stem}.realviformer"
    control = JobControl()
    previous_handlers = {}
    interrupted_signals: list[int] = []
    if threading.current_thread() is threading.main_thread():
        def _handle_signal(signum, _frame):
            if signum not in interrupted_signals:
                interrupted_signals.append(signum)
            control.request_cancel()

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
    try:
        from . import pipeline

        options = JobOptions(
            mode=args.mode,
            grain_preset=grain_name,
            input_pixels=args.input_pixels,
        )
        result = pipeline.upscale_mkv(
            input_path,
            output_path,
            options,
            checkpoint_dir=work_root / "checkpoints",
            work_dir=work_root / "work",
            weights_path=config.weights_path,
            grain_dir=config.grain_dir,
            device=config.device,
            chunk_seconds=config.chunk_seconds,
            lead_in_frames=config.lead_in_frames,
            fp16=config.fp16,
            compile_step=config.compile_step,
            compile_mode=config.compile_mode,
            cuda_graph=config.cuda_graph,
            spynet_compile=config.spynet_compile,
            control=control,
        )
        if result.outcome.value == "completed":
            remove_path(work_root)
            return 0
        print(
            f"Interrupted; completed chunks kept for resume in: {work_root}",
            file=sys.stderr,
        )
        return (128 + interrupted_signals[0]) if interrupted_signals else 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if work_root.exists():
            print(f"Work directory kept for resume: {work_root}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def _run_server(args) -> int:
    from .api import make_server
    from .jobs import JobManager

    config = Config()
    changes = {}
    if args.host is not None:
        changes["host"] = args.host
    if args.port is not None:
        changes["port"] = args.port
    if changes:
        config = dataclasses.replace(config, **changes)
    ensure_runtime_dirs(config)
    manager = JobManager(config)
    try:
        server = make_server(config.host, config.port, manager)
    except BaseException:
        manager.close()
        raise

    def stop_handler(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    previous_handlers = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, stop_handler)
    try:
        manager.start()
        server.serve_forever(poll_interval=0.2)
    finally:
        manager.shutdown()
        manager.close()
        server.server_close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    return 0


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _run_server(args)
    if args.command == "upscale":
        return run_upscale(args)
    return _run_client(args)
