"""Tests for per-job subprocess isolation (stdlib-only fake child)."""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from enhancia_realviformer.control import JobControl
from enhancia_realviformer.converter import RunOutcome
from enhancia_realviformer.job_process import SubprocessConverter, run_conversion_process
from enhancia_realviformer.jobs import JobManager
from tests.support import make_config, make_mkv, wait_until

HELPER = Path(__file__).with_name("fake_job_child.py")


class JobProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def converter(self, **kwargs) -> SubprocessConverter:
        kwargs.setdefault("abort_grace", 1.0)
        kwargs.setdefault("exit_grace", 1.0)
        return SubprocessConverter([sys.executable, str(HELPER)], **kwargs)

    def test_default_converter_is_subprocess_isolated(self):
        self.assertTrue(callable(run_conversion_process))
        manager = JobManager(self.config)
        try:
            self.assertIs(manager.converter, run_conversion_process)
        finally:
            manager.close()

    def test_completes_forwards_progress_and_config(self):
        progress = []
        outcome = self.converter()(
            "job_1",
            {
                "expect_input_dir": str(self.config.input_dir),
                "test_mode": "complete",
            },
            self.config,
            JobControl(),
            lambda percent, eta: progress.append((percent, eta)),
        )
        self.assertEqual(outcome, RunOutcome.COMPLETED)
        self.assertEqual(progress, [(25, 40), (50, 20)])

    def test_error_and_crash_surface_as_errors(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.converter()(
                "job_error",
                {"test_mode": "error"},
                self.config,
                JobControl(),
                lambda _p, _e: None,
            )
        self.assertIn("stub failure", str(ctx.exception))

        with self.assertRaises(RuntimeError) as ctx:
            self.converter()(
                "job_crash",
                {"test_mode": "crash"},
                self.config,
                JobControl(),
                lambda _p, _e: None,
            )
        self.assertIn("exit 7", str(ctx.exception))

    def test_control_actions_reach_child(self):
        for action in ("pause", "suspend", "cancel", "shutdown"):
            with self.subTest(action=action):
                control = JobControl()
                reached = threading.Event()
                progress = []

                def on_progress(percent, eta):
                    progress.append(percent)
                    if percent == 25:
                        reached.set()

                result = []

                def worker():
                    result.append(self.converter()(
                        f"job_{action}",
                        {"test_mode": "wait_control"},
                        self.config,
                        control,
                        on_progress,
                    ))

                thread = threading.Thread(target=worker)
                thread.start()
                self.assertTrue(reached.wait(timeout=5.0))
                getattr(control, f"request_{action}")()
                thread.join(timeout=5.0)
                self.assertFalse(thread.is_alive())
                self.assertEqual(result, [RunOutcome.STOPPED])
                self.assertIn(60, progress)

    def test_abort_grace_kills_hung_child(self):
        control = JobControl()
        reached = threading.Event()
        result = []

        def on_progress(percent, eta):
            if percent == 25:
                reached.set()

        def worker():
            result.append(self.converter(abort_grace=0.3, exit_grace=0.3)(
                "job_hang",
                {"test_mode": "hang"},
                self.config,
                control,
                on_progress,
            ))

        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(reached.wait(timeout=5.0))
        start = time.monotonic()
        control.request_cancel()
        thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.monotonic() - start, 5.0)
        self.assertEqual(result, [RunOutcome.STOPPED])

    def test_child_memory_is_not_retained_in_parent(self):
        status_path = Path("/proc/self/status")
        if not status_path.is_file():
            self.skipTest("Linux /proc status unavailable")

        def rss_kib() -> int:
            for line in status_path.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
            raise AssertionError("VmRSS missing")

        before = rss_kib()
        outcome = self.converter()(
            "job_alloc",
            {"test_mode": "allocate"},
            self.config,
            JobControl(),
            lambda _p, _e: None,
        )
        after = rss_kib()
        self.assertEqual(outcome, RunOutcome.COMPLETED)
        self.assertLess(after - before, 40 * 1024)

    def test_job_manager_completes_job_using_child_process(self):
        mkv = make_mkv(self.config)
        manager = JobManager(self.config, converter=self.converter())
        try:
            job = manager.submit({"input": str(mkv)})
            manager.start()
            wait_until(
                lambda: manager.get_job(job["id"])["state"] == "completed",
                timeout=5.0,
            )
            record = manager.get_job(job["id"])
            self.assertEqual(record["progress"]["percent"], 100)
            self.assertIsNone(record["error"])
        finally:
            manager.close()


if __name__ == "__main__":
    unittest.main()
