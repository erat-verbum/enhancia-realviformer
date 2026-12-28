"""Dummy-client/unit tests for the CLI and API client paths."""
from __future__ import annotations

import argparse
import io
import os
import runpy
import shutil
import signal
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from enhancia_realviformer import cli, pipeline
from enhancia_realviformer.config import ensure_runtime_dirs
from enhancia_realviformer.control import JobControl
from enhancia_realviformer.jobspec import JobOptions
from tests.support import make_config


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input_dir = self.root / "input"
        self.input_dir.mkdir()
        self.mkv = self.input_dir / "movie.mkv"
        self.mkv.write_bytes(b"mkv")

    def tearDown(self):
        self.tmp.cleanup()

    def test_parser_defaults_and_choices(self):
        args = cli._build_parser().parse_args(["upscale", "movie.mkv"])
        self.assertEqual(args.mode, "4x-3x")
        self.assertEqual(args.grain_preset, "Classic35")
        self.assertEqual(args.input_pixels, "native")
        self.assertIsNone(args.output)
        args = cli._build_parser().parse_args([
            "upscale", "movie.mkv", "--mode", "4x-2x",
            "--grain-preset", "none", "--input-pixels", "square",
        ])
        self.assertIsNone(args.grain_preset)
        self.assertEqual(args.mode, "4x-2x")
        self.assertEqual(args.input_pixels, "square")
        args = cli._build_parser().parse_args([
            "submit", "movie.mkv", "--grain-preset", "None",
        ])
        self.assertTrue(hasattr(args, "grain_preset"))
        self.assertIsNone(args.grain_preset)
        args = cli._build_parser().parse_args(["submit", "movie.mkv"])
        self.assertFalse(hasattr(args, "grain_preset"))
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cli._build_parser().parse_args([
                    "upscale", "movie.mkv", "--grain-preset", "bogus"
                ])
        self.assertEqual(ctx.exception.code, 2)

    def test_run_upscale_success_uses_shared_engine_defaults(self):
        out = self.root / "output" / "custom.mkv"
        out.parent.mkdir()
        captured = {}
        completed = pipeline.RunResult(
            pipeline.RunOutcome.COMPLETED, out, 10, 1, 0, 10, 0.1
        )

        def fake_upscale(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            work_root = Path(kwargs["checkpoint_dir"]).parent
            work_root.mkdir(parents=True)
            return completed

        argv = [
            "upscale", str(self.mkv), "-o", str(out),
            "--mode", "4x-2x", "--grain-preset", "classic35-1",
            "--input-pixels", "square",
        ]
        with mock.patch.object(pipeline, "upscale_mkv", side_effect=fake_upscale):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli.main(argv)
        self.assertEqual(code, 0)
        self.assertEqual(captured["args"][0], self.mkv.resolve())
        self.assertEqual(captured["args"][1], out.resolve())
        self.assertEqual(
            captured["args"][2],
            JobOptions(mode="4x-2x", grain_preset="Classic35-1", input_pixels="square"),
        )
        kwargs = captured["kwargs"]
        self.assertIsInstance(kwargs["control"], JobControl)
        work_root = out.parent / ".custom.realviformer"
        self.assertEqual(kwargs["checkpoint_dir"], work_root / "checkpoints")
        self.assertEqual(kwargs["work_dir"], work_root / "work")
        self.assertFalse(work_root.exists())

    def test_run_upscale_default_output_and_output_directory(self):
        out_dir = self.root / "dest"
        out_dir.mkdir()
        captured = []

        def fake_upscale(*args, **kwargs):
            captured.append(args[1])
            return pipeline.RunResult(
                pipeline.RunOutcome.COMPLETED, args[1], 1, 1, 0, 1, 0.0
            )

        with mock.patch.object(pipeline, "upscale_mkv", side_effect=fake_upscale):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli.main(["upscale", str(self.mkv)])
                code2 = cli.main(["upscale", str(self.mkv), "-o", str(out_dir) + "/"])
        self.assertEqual((code, code2), (0, 0))
        self.assertEqual(
            captured,
            [self.input_dir / "movie - Upscaled.mkv", out_dir / "movie - Upscaled.mkv"],
        )

    def test_run_upscale_failure_paths(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            code = cli.main(["upscale", str(self.root / "missing.mkv")])
        self.assertEqual(code, 1)
        self.assertIn("input MKV not found", err.getvalue())

        existing = self.input_dir / "movie - Upscaled.mkv"
        existing.write_bytes(b"existing")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            code = cli.main(["upscale", str(self.mkv)])
        self.assertEqual(code, 1)
        self.assertIn("output already exists", err.getvalue())
        self.assertEqual(existing.read_bytes(), b"existing")

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(["upscale", str(self.mkv), "--mode", "2x"])

    def test_run_upscale_interrupted_and_exception_keep_resume_dir(self):
        out = self.root / "out.mkv"

        def stopped_upscale(*args, **kwargs):
            work_root = Path(kwargs["checkpoint_dir"]).parent
            work_root.mkdir(parents=True)
            return pipeline.RunResult(
                pipeline.RunOutcome.STOPPED, None, 16, 1, 0, 16, 0.1
            )

        with mock.patch.object(pipeline, "upscale_mkv", side_effect=stopped_upscale):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                code = cli.main(["upscale", str(self.mkv), "-o", str(out)])
        self.assertEqual(code, 130)
        self.assertTrue((self.root / ".out.realviformer").exists())
        self.assertIn("kept for resume", err.getvalue())

        def failing_upscale(*args, **kwargs):
            work_root = Path(kwargs["checkpoint_dir"]).parent
            work_root.mkdir(parents=True, exist_ok=True)
            raise RuntimeError("engine boom")

        with mock.patch.object(pipeline, "upscale_mkv", side_effect=failing_upscale):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                code = cli.main(["upscale", str(self.mkv), "-o", str(out)])
        self.assertEqual(code, 1)
        self.assertIn("engine boom", err.getvalue())
        self.assertIn("Work directory kept", err.getvalue())

    def test_run_upscale_handles_sigint_and_sigterm_and_restores_handlers(self):
        original_handlers = {
            sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)
        }
        for sig, expected_code in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with self.subTest(sig=sig):
                out = self.root / f"signal-{sig}.mkv"
                captured = {}

                def fake_upscale(*args, **kwargs):
                    handler = signal.getsignal(sig)
                    self.assertNotEqual(handler, original_handlers[sig])
                    self.assertTrue(callable(handler))
                    handler(sig, None)
                    self.assertTrue(kwargs["control"].cancel_requested)
                    work_root = Path(kwargs["checkpoint_dir"]).parent
                    work_root.mkdir(parents=True, exist_ok=True)
                    captured["work_root"] = work_root
                    return pipeline.RunResult(
                        pipeline.RunOutcome.STOPPED, None, 16, 1, 0, 16, 0.1
                    )

                with mock.patch.object(
                    pipeline, "upscale_mkv", side_effect=fake_upscale
                ):
                    with redirect_stdout(io.StringIO()), redirect_stderr(
                        io.StringIO()
                    ) as err:
                        code = cli.main(["upscale", str(self.mkv), "-o", str(out)])
                self.assertEqual(code, expected_code)
                self.assertTrue(captured["work_root"].exists())
                self.assertFalse(out.exists())
                self.assertIn("kept for resume", err.getvalue())
                for check_sig, original in original_handlers.items():
                    self.assertEqual(signal.getsignal(check_sig), original)

    def test_run_upscale_creates_custom_cache_dir(self):
        cache = self.root / "custom-cache" / "nested"
        out = self.root / "cache-output.mkv"
        captured = {}

        def fake_upscale(*args, **kwargs):
            captured["cache_exists"] = cache.is_dir()
            return pipeline.RunResult(
                pipeline.RunOutcome.COMPLETED, args[1], 1, 1, 0, 1, 0.0
            )

        with mock.patch.dict(
            os.environ, {"REALVIFORMER_CACHE_DIR": str(cache)}
        ), mock.patch.object(pipeline, "upscale_mkv", side_effect=fake_upscale):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli.main(["upscale", str(self.mkv), "-o", str(out)])
        self.assertEqual(code, 0)
        self.assertTrue(captured["cache_exists"])
        self.assertTrue(cache.is_dir())

    def test_ensure_runtime_dirs_creates_state_output_and_cache(self):
        root = self.root / "runtime"
        config = make_config(root, cache_dir=root / "cache")
        for path in (
            config.input_dir,
            config.state_dir,
            config.output_dir,
            config.cache_dir,
        ):
            shutil.rmtree(path, ignore_errors=True)
        ensure_runtime_dirs(config)
        self.assertTrue(Path(config.state_dir).is_dir())
        self.assertTrue(Path(config.output_dir).is_dir())
        self.assertTrue(Path(config.cache_dir).is_dir())
        self.assertFalse(Path(config.input_dir).exists())

    def test_client_payload_commands_and_errors(self):
        calls = []

        def fake_request(base, method, path, payload=None):
            calls.append((base, method, path, payload))
            if path == "/jobs" and method == "POST":
                return 201, {"id": "job_1"}
            if method == "DELETE":
                return 204, None
            return 200, {"ok": True}

        out = self.root / "output" / "out.mkv"
        with mock.patch.object(cli, "_request", side_effect=fake_request):
            with redirect_stdout(io.StringIO()) as out_buf:
                code = cli.main([
                    "--url", "http://example:8080", "submit", str(self.mkv),
                    "-o", str(out), "--mode", "4x",
                    "--grain-preset", "None", "--input-pixels", "native",
                ])
            self.assertEqual(code, 0)
            self.assertIn('"job_1"', out_buf.getvalue())
            self.assertEqual(
                calls[-1],
                (
                    "http://example:8080", "POST", "/jobs",
                    {
                        "input": str(self.mkv),
                        "output": str(out),
                        "options": {
                            "mode": "4x", "grain_preset": None,
                            "input_pixels": "native",
                        },
                    },
                ),
            )
            with redirect_stdout(io.StringIO()):
                cli.main(["--url", "http://e", "submit", str(self.mkv)])
            self.assertEqual(calls[-1][3], {"input": str(self.mkv)})
            for cmd in ("list", "status", "pause", "suspend", "resume", "cancel"):
                argv = ["--url", "http://e", cmd]
                if cmd != "list":
                    argv.append("job_1")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(argv), 0)
            with redirect_stdout(io.StringIO()) as out_buf:
                self.assertEqual(
                    cli.main(["--url", "http://e", "delete", "job_1"]), 0
                )
            self.assertEqual(calls[-1][2], "/jobs/job_1")
            self.assertEqual(calls[-1][1], "DELETE")
            self.assertEqual(out_buf.getvalue().strip(), '{"deleted": true}')

        with mock.patch.object(
            cli, "_request", side_effect=RuntimeError("HTTP 404: job not found")
        ):
            with redirect_stderr(io.StringIO()) as err:
                code = cli.main(["--url", "http://e", "status", "missing"])
        self.assertEqual(code, 1)
        self.assertIn("HTTP 404", err.getvalue())

    def test_maybe_reexec_passes_args_and_falls_back_cleanly(self):
        root = self.root / "proj"
        venv = root / ".venv" / "bin" / "python"
        venv.parent.mkdir(parents=True)
        venv.write_text("#!/bin/sh\n")
        venv.chmod(0o755)
        other = self.root / "other-python"
        other.write_text("")

        with mock.patch.object(cli, "PROJECT_ROOT", root), mock.patch.object(
            cli.sys, "executable", str(other)
        ), mock.patch.dict(cli.os.environ, {}, clear=False), mock.patch.object(
            cli.os, "execv"
        ) as execv:
            cli.os.environ.pop("_ENHANCIA_REALVIFORMER_VENV", None)
            cli.os.environ.pop("PYTHONPATH", None)
            cli.maybe_reexec(["upscale", "in.mkv"])
            execv.assert_called_once_with(
                str(venv),
                [str(venv), "-m", "enhancia_realviformer", "upscale", "in.mkv"],
            )
            self.assertEqual(
                cli.os.environ.get("_ENHANCIA_REALVIFORMER_VENV"), "1"
            )
            self.assertEqual(cli.os.environ.get("PYTHONPATH"), str(root))

        with mock.patch.object(cli, "PROJECT_ROOT", root), mock.patch.object(
            cli.sys, "executable", str(other)
        ), mock.patch.dict(
            cli.os.environ,
            {"_ENHANCIA_REALVIFORMER_VENV": "1"},
            clear=False,
        ), mock.patch.object(cli.os, "execv") as execv:
            cli.maybe_reexec(["upscale", "in.mkv"])
            execv.assert_not_called()

        with mock.patch.object(cli, "PROJECT_ROOT", root), mock.patch.object(
            cli.sys, "executable", str(other)
        ), mock.patch.dict(cli.os.environ, {}, clear=False), mock.patch.object(
            cli.os, "execv", side_effect=OSError("exec failed")
        ) as execv:
            cli.os.environ.pop("_ENHANCIA_REALVIFORMER_VENV", None)
            cli.os.environ["PYTHONPATH"] = "original"
            cli.maybe_reexec(["upscale", "in.mkv"])
            execv.assert_called_once()
            self.assertNotIn("_ENHANCIA_REALVIFORMER_VENV", cli.os.environ)
            self.assertEqual(cli.os.environ.get("PYTHONPATH"), "original")

        empty = self.root / "empty-proj"
        empty.mkdir()
        with mock.patch.object(cli, "PROJECT_ROOT", empty), mock.patch.object(
            cli.sys, "executable", str(other)
        ), mock.patch.dict(cli.os.environ, {}, clear=False), mock.patch.object(
            cli.os, "execv"
        ) as execv:
            cli.os.environ.pop("_ENHANCIA_REALVIFORMER_VENV", None)
            cli.maybe_reexec(["upscale", "in.mkv"])
            execv.assert_not_called()

        configured = self.root / "configured-python"
        configured.write_text("#!/bin/sh\n")
        configured.chmod(0o755)
        with mock.patch.object(cli, "PROJECT_ROOT", empty), mock.patch.object(
            cli.sys, "executable", str(other)
        ), mock.patch.dict(
            cli.os.environ, {"REALVIFORMER_PYTHON": str(configured)}, clear=False
        ), mock.patch.object(cli.os, "execv") as execv:
            cli.os.environ.pop("_ENHANCIA_REALVIFORMER_VENV", None)
            cli.maybe_reexec(["upscale", "in.mkv"])
            execv.assert_called_once_with(
                str(configured),
                [str(configured), "-m", "enhancia_realviformer", "upscale", "in.mkv"],
            )

    def test_dvd_upscale_wrapper_reexecs_with_upscale_command(self):
        script = Path(__file__).resolve().parent.parent / "dvd_upscale.py"
        argv = ["dvd_upscale.py", "movie.mkv", "--mode", "4x"]
        with mock.patch.object(cli, "maybe_reexec") as reexec, mock.patch.object(
            cli, "main", return_value=0
        ) as main_fn, mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit) as ctx:
                runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(ctx.exception.code, 0)
        expected = ["upscale", "movie.mkv", "--mode", "4x"]
        reexec.assert_called_once_with(expected)
        main_fn.assert_called_once_with(expected)

    def test_run_upscale_rejects_broken_output_symlink_and_bad_paths(self):
        link = self.root / "broken-out.mkv"
        link.symlink_to(self.root / "missing-target.mkv")
        with mock.patch.object(pipeline, "upscale_mkv") as engine:
            with redirect_stdout(io.StringIO()), redirect_stderr(
                io.StringIO()
            ) as err:
                code = cli.main(["upscale", str(self.mkv), "-o", str(link)])
        self.assertEqual(code, 1)
        self.assertIn("output already exists", err.getvalue())
        engine.assert_not_called()
        self.assertTrue(link.is_symlink())

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            code = cli.main(["upscale", "bad\x00input.mkv"])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err.getvalue())

    def test_request_transport_errors_empty_body_and_invalid_json(self):
        class FakeResponse:
            status = 204

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b""

        with mock.patch.object(
            cli.urllib.request, "urlopen", return_value=FakeResponse()
        ):
            self.assertEqual(
                cli._request("http://e", "DELETE", "/jobs/x"), (204, None)
            )
        with mock.patch.object(
            cli.urllib.request, "urlopen", side_effect=OSError("timed out")
        ):
            with self.assertRaises(RuntimeError) as ctx:
                cli._request("http://e", "GET", "/jobs")
        self.assertIn("timed out", str(ctx.exception))

        class BadJson:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b"not-json"

        with mock.patch.object(cli.urllib.request, "urlopen", return_value=BadJson()):
            with self.assertRaises(RuntimeError):
                cli._request("http://e", "GET", "/jobs")
        error = urllib.error.HTTPError(
            "http://e/jobs", 409, "conflict", {}, io.BytesIO(b'{"error": "busy"}')
        )
        with mock.patch.object(cli.urllib.request, "urlopen", side_effect=error):
            with self.assertRaises(RuntimeError) as ctx:
                cli._request("http://e", "POST", "/jobs/x/pause")
        self.assertIn("HTTP 409: busy", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
