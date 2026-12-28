"""SQLite job store persistence, transitions and cleanup tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from enhancia_realviformer.errors import ConflictError, NotFoundError
from enhancia_realviformer.store import JobStore
from tests.support import make_config


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.store = JobStore(self.config)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_create_list_get_record_shape(self):
        params = {"input": "/input/movie.mkv"}
        record = self.store.create_job(params)
        self.assertTrue(record["id"].startswith("job_"))
        self.assertEqual(record["parameters"], params)
        self.assertEqual(record["state"], "queued")
        self.assertEqual(record["progress"], {"percent": 0, "eta_seconds": None})
        self.assertIsNone(record["error"])
        self.assertIsNotNone(record["created_at"])
        self.assertTrue(record["created_at"].endswith("Z"))
        self.assertIsNone(record["started_at"])
        self.assertIsNone(record["finished_at"])
        self.assertEqual([j["id"] for j in self.store.list_jobs()], [record["id"]])
        self.assertEqual(self.store.get_job(record["id"]), record)
        with self.assertRaises(NotFoundError):
            self.store.get_job("job_missing")

    def test_sqlite_wal_and_persistence_across_reopen(self):
        record = self.store.create_job({"input": "/input/a.mkv"})
        with self.store._lock:
            mode = self.store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")
        self.store.close()
        self.store = JobStore(self.config)
        loaded = self.store.get_job(record["id"])
        self.assertEqual(loaded["parameters"], {"input": "/input/a.mkv"})
        self.assertEqual(loaded["state"], "queued")

    def test_fifo_order_and_state_transitions(self):
        a = self.store.create_job({"input": "/input/a.mkv"})
        b = self.store.create_job({"input": "/input/b.mkv"})
        self.assertEqual([j["id"] for j in self.store.list_jobs()], [a["id"], b["id"]])
        self.assertEqual(self.store.first_in_states(("queued",))["id"], a["id"])

        running = self.store.claim_queued(a["id"])
        self.assertEqual(running["state"], "running")
        self.assertIsNotNone(running["started_at"])
        with self.assertRaises(ConflictError):
            self.store.claim_queued(a["id"])
        paused = self.store.pause_running(a["id"])
        self.assertEqual(paused["state"], "paused")
        self.assertEqual(paused["progress"]["eta_seconds"], None)
        self.assertEqual(self.store.first_in_states(("running",)), None)
        resumed = self.store.resume_paused(a["id"])
        self.assertEqual(resumed["state"], "running")
        completed = self.store.complete_running(a["id"])
        self.assertEqual(completed["state"], "completed")
        self.assertEqual(completed["progress"], {"percent": 100, "eta_seconds": None})
        self.assertIsNone(completed["error"])
        self.assertIsNotNone(completed["finished_at"])
        with self.assertRaises(ConflictError):
            self.store.pause_running(a["id"])

        claimed_b = self.store.claim_queued(b["id"])
        self.assertEqual(claimed_b["state"], "running")
        failed = self.store.fail_running(b["id"], "boom")
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["error"], "boom")
        self.assertIsNone(failed["progress"]["eta_seconds"])

    def test_suspend_transitions(self):
        job = self.store.create_job({"input": "/input/a.mkv"})
        self.store.claim_queued(job["id"])
        self.store.update_progress(job["id"], 42, 30)
        suspended = self.store.suspend_running(job["id"])
        self.assertEqual(suspended["state"], "suspended")
        self.assertEqual(suspended["progress"], {"percent": 42, "eta_seconds": None})
        with self.assertRaises(ConflictError):
            self.store.suspend_running(job["id"])
        resumed = self.store.resume_suspended(job["id"])
        self.assertEqual(resumed["state"], "running")
        self.store.update_progress(job["id"], 55, 20)
        self.store.suspend_running(job["id"])
        queued = self.store.queue_suspended(job["id"])
        self.assertEqual(queued["state"], "queued")
        self.assertEqual(queued["progress"]["percent"], 55)
        self.store.claim_queued(job["id"])
        self.store.suspend_running(job["id"])
        cancelled = self.store.cancel_job(job["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertIsNotNone(cancelled["finished_at"])
        with self.assertRaises(ConflictError):
            self.store.cancel_job(job["id"])

    def test_cancel_transitions(self):
        a = self.store.create_job({"input": "/input/a.mkv"})
        cancelled = self.store.cancel_job(a["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertIsNotNone(cancelled["finished_at"])
        with self.assertRaises(ConflictError):
            self.store.cancel_job(a["id"])
        with self.assertRaises(ConflictError):
            self.store.complete_running(a["id"])

    def test_progress_monotonic_capped_and_only_while_running(self):
        job = self.store.create_job({"input": "/input/a.mkv"})
        self.store.update_progress(job["id"], 50, 10)
        self.assertEqual(self.store.get_job(job["id"])["progress"]["percent"], 0)
        self.store.claim_queued(job["id"])
        self.store.update_progress(job["id"], 42, 95)
        self.assertEqual(
            self.store.get_job(job["id"])["progress"],
            {"percent": 42, "eta_seconds": 95},
        )
        self.store.update_progress(job["id"], 10, 99)
        self.assertEqual(self.store.get_job(job["id"])["progress"]["percent"], 42)
        self.store.update_progress(job["id"], 150, -5)
        self.assertEqual(
            self.store.get_job(job["id"])["progress"],
            {"percent": 99, "eta_seconds": 0},
        )

    def test_delete_requires_terminal_state(self):
        job = self.store.create_job({"input": "/input/a.mkv"})
        with self.assertRaises(ConflictError):
            self.store.delete_job(job["id"])
        self.store.claim_queued(job["id"])
        with self.assertRaises(ConflictError):
            self.store.delete_job(job["id"])
        self.store.complete_running(job["id"])
        self.store.delete_job(job["id"])
        with self.assertRaises(NotFoundError):
            self.store.get_job(job["id"])
        with self.assertRaises(NotFoundError):
            self.store.delete_job(job["id"])

    def test_cleanup_job_files_and_orphans_never_touch_outputs(self):
        active = self.store.create_job({"input": "/input/a.mkv"})
        suspended = self.store.create_job({"input": "/input/s.mkv"})
        self.store.claim_queued(suspended["id"])
        self.store.suspend_running(suspended["id"])
        done = self.store.create_job({"input": "/input/b.mkv"})
        self.store.claim_queued(done["id"])
        self.store.complete_running(done["id"])
        output = Path(self.config.output_dir) / "keep.mkv"
        output.write_bytes(b"output")
        for job_id in (active["id"], suspended["id"], done["id"], "job_deleted"):
            cdir = self.store.checkpoint_dir(job_id)
            wdir = self.store.work_dir(job_id)
            cdir.mkdir(parents=True)
            wdir.mkdir(parents=True)
            (cdir / "manifest.json").write_text("{}")
            (wdir / "tmp").write_text("x")
        removed = self.store.cleanup_orphaned_files()
        self.assertTrue(any(done["id"] in path for path in removed))
        self.assertTrue(any("job_deleted" in path for path in removed))
        self.assertTrue(self.store.checkpoint_dir(active["id"]).exists())
        self.assertTrue(self.store.work_dir(active["id"]).exists())
        self.assertTrue(self.store.checkpoint_dir(suspended["id"]).exists())
        self.assertTrue(self.store.work_dir(suspended["id"]).exists())
        self.assertFalse(self.store.checkpoint_dir(done["id"]).exists())
        self.assertFalse(self.store.work_dir(done["id"]).exists())
        self.store.cleanup_job_files(active["id"])
        self.assertFalse(self.store.checkpoint_dir(active["id"]).exists())
        self.assertFalse(self.store.work_dir(active["id"]).exists())
        self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
