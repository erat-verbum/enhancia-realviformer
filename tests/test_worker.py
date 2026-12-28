"""Job manager FIFO, pause/resume/cancel, shutdown and restart recovery tests."""
from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from enhancia_realviformer.errors import ConflictError, NotFoundError
from enhancia_realviformer.jobs import JobManager
from enhancia_realviformer.store import JobStore
from enhancia_realviformer.utils import write_json_atomic
from tests.support import FakeConverter, make_config, make_mkv, wait_until


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.mkv = make_mkv(self.config)
        self.managers = []

    def tearDown(self):
        for manager in self.managers:
            manager.close()
        self.tmp.cleanup()

    def new_manager(self, converter):
        manager = JobManager(self.config, converter=converter)
        self.managers.append(manager)
        return manager

    def test_runs_jobs_fifo_one_at_a_time_and_cleans_state(self):
        output_dir = Path(self.config.output_dir)
        fake = FakeConverter(write_output=True)
        manager = self.new_manager(fake)
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(output_dir / "custom.mkv")}
        )
        manager.start()
        wait_until(
            lambda: manager.get_job(job1["id"])["state"] == "completed"
            and manager.get_job(job2["id"])["state"] == "completed"
        )
        self.assertEqual([c["job_id"] for c in fake.calls], [job1["id"], job2["id"]])
        self.assertEqual(fake.max_active, 1)
        self.assertEqual(fake.active, 0)
        for job in (job1, job2):
            record = manager.get_job(job["id"])
            self.assertEqual(record["state"], "completed")
            self.assertEqual(
                record["progress"], {"percent": 100, "eta_seconds": None}
            )
            self.assertIsNone(record["error"])
            self.assertIsNotNone(record["started_at"])
            self.assertIsNotNone(record["finished_at"])
            self.assertFalse(manager.store.work_dir(job["id"]).exists())
            self.assertFalse(manager.store.checkpoint_dir(job["id"]).exists())
        self.assertTrue((output_dir / "movie - Upscaled.mkv").is_file())
        self.assertTrue((output_dir / "custom.mkv").is_file())

    def test_pause_holds_slot_releases_resources_and_resume_continues(self):
        gate = threading.Event()
        fake = FakeConverter(complete_event=gate)
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        wait_until(lambda: manager.get_job(job1["id"])["progress"]["percent"] == 25)
        self.assertEqual(
            manager.get_job(job1["id"])["progress"],
            {"percent": 25, "eta_seconds": 40},
        )

        paused = manager.pause(job1["id"])
        self.assertEqual(paused["state"], "paused")
        self.assertEqual(
            paused["progress"], {"percent": 25, "eta_seconds": None}
        )
        self.assertEqual(fake.active, 0)
        self.assertTrue(manager.store.work_dir(job1["id"]).exists())
        self.assertTrue(
            (manager.store.checkpoint_dir(job1["id"]) / "manifest.json").exists()
        )
        time.sleep(0.15)
        self.assertEqual(manager.get_job(job2["id"])["state"], "queued")
        self.assertEqual(len(fake.calls), 1)

        gate.set()
        resumed = manager.resume(job1["id"])
        self.assertEqual(resumed["state"], "running")
        wait_until(
            lambda: manager.get_job(job1["id"])["state"] == "completed"
            and manager.get_job(job2["id"])["state"] == "completed"
        )
        self.assertEqual(
            [c["job_id"] for c in fake.calls], [job1["id"], job1["id"], job2["id"]]
        )
        self.assertEqual(fake.calls[1]["previous_calls"], 1)
        self.assertEqual(fake.calls[2]["previous_calls"], 0)
        self.assertEqual(
            manager.get_job(job1["id"])["progress"],
            {"percent": 100, "eta_seconds": None},
        )
        self.assertFalse(manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job1["id"]).exists())

    def test_suspend_releases_slot_keeps_checkpoints_and_resume_continues(self):
        gate = threading.Event()
        fake = FakeConverter(complete_event=gate)
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        wait_until(lambda: manager.get_job(job1["id"])["progress"]["percent"] == 25)

        suspended = manager.suspend(job1["id"])
        self.assertEqual(suspended["state"], "suspended")
        self.assertEqual(
            suspended["progress"], {"percent": 25, "eta_seconds": None}
        )
        self.assertEqual(fake.active, 0)
        self.assertTrue(
            (manager.store.checkpoint_dir(job1["id"]) / "manifest.json").exists()
        )
        # The suspended job does not hold the slot: newly queued work starts.
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        wait_until(lambda: manager.get_job(job2["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.max_active, 1)

        gate.set()
        wait_until(lambda: manager.get_job(job2["id"])["state"] == "completed")
        # Resuming a suspended job starts the same job again from its checkpoint.
        resumed = manager.resume(job1["id"])
        self.assertEqual(resumed["state"], "running")
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "completed")
        self.assertEqual(
            [c["job_id"] for c in fake.calls], [job1["id"], job2["id"], job1["id"]]
        )
        self.assertEqual(fake.calls[2]["previous_calls"], 1)
        self.assertFalse(manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job1["id"]).exists())

    def test_resume_suspended_queues_when_slot_busy(self):
        fake = FakeConverter(complete_event=threading.Event())
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        manager.suspend(job1["id"])
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        wait_until(lambda: manager.get_job(job2["id"])["state"] == "running")
        resumed = manager.resume(job1["id"])
        self.assertEqual(resumed["state"], "queued")
        manager.cancel(job2["id"])
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        manager.cancel(job1["id"])
        self.assertEqual(manager.get_job(job1["id"])["state"], "cancelled")

    def test_resume_suspended_respects_earlier_queued_job(self):
        store = JobStore(self.config)
        earlier = store.create_job({
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "earlier.mkv"),
        })
        later = store.create_job({
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "later.mkv"),
        })
        store.claim_queued(later["id"])
        store.suspend_running(later["id"])
        store.close()
        fake = FakeConverter()
        manager = self.new_manager(fake)
        resumed = manager.resume(later["id"])
        self.assertEqual(resumed["state"], "queued")
        manager.start()
        wait_until(
            lambda: manager.get_job(earlier["id"])["state"] == "completed"
            and manager.get_job(later["id"])["state"] == "completed"
        )
        self.assertEqual(
            [call["job_id"] for call in fake.calls],
            [earlier["id"], later["id"]],
        )
        self.assertIsNotNone(manager.get_job(later["id"])["started_at"])

    def test_cancel_suspended_job_cleans_files(self):
        fake = FakeConverter(complete_event=threading.Event())
        manager = self.new_manager(fake)
        manager.start()
        job = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        manager.suspend(job["id"])
        self.assertTrue(
            (manager.store.checkpoint_dir(job["id"]) / "manifest.json").exists()
        )
        cancelled = manager.cancel(job["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertIsNotNone(cancelled["finished_at"])
        self.assertFalse(manager.store.work_dir(job["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job["id"]).exists())
        with self.assertRaises(ConflictError):
            manager.suspend(job["id"])
        with self.assertRaises(ConflictError):
            manager.resume(job["id"])

    def test_cancel_queued_and_running_jobs_with_cleanup(self):
        fake = FakeConverter(complete_event=threading.Event())
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)

        cancelled_queued = manager.cancel(job2["id"])
        self.assertEqual(cancelled_queued["state"], "cancelled")
        self.assertIsNotNone(cancelled_queued["finished_at"])

        cancelled_running = manager.cancel(job1["id"])
        self.assertEqual(cancelled_running["state"], "cancelled")
        self.assertEqual(fake.active, 0)
        self.assertEqual([c["job_id"] for c in fake.calls], [job1["id"]])
        self.assertFalse(manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job1["id"]).exists())
        with self.assertRaises(ConflictError):
            manager.cancel(job1["id"])

    def test_cancel_paused_job_cleans_files_and_releases_slot(self):
        fake = FakeConverter(complete_event=threading.Event())
        manager = self.new_manager(fake)
        manager.start()
        job1 = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job1["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        manager.pause(job1["id"])
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        time.sleep(0.1)
        self.assertEqual(manager.get_job(job2["id"])["state"], "queued")
        cancelled = manager.cancel(job1["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertFalse(manager.store.work_dir(job1["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job1["id"]).exists())
        wait_until(lambda: manager.get_job(job2["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        manager.cancel(job2["id"])
        self.assertEqual(manager.get_job(job2["id"])["state"], "cancelled")

    def test_cancel_interrupted_running_job_without_worker_cleans_files(self):
        manager = self.new_manager(FakeConverter())
        job = manager.store.create_job({"input": str(self.mkv)})
        manager.store.claim_queued(job["id"])
        manager.store.work_dir(job["id"]).mkdir(parents=True)
        manager.store.checkpoint_dir(job["id"]).mkdir(parents=True)
        cancelled = manager.cancel(job["id"])
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertIsNotNone(cancelled["finished_at"])
        self.assertFalse(manager.store.work_dir(job["id"]).exists())
        self.assertFalse(manager.store.checkpoint_dir(job["id"]).exists())

    def test_resume_missing_job_is_not_found_even_while_shutting_down(self):
        manager = self.new_manager(FakeConverter())
        manager.shutdown()
        with self.assertRaises(NotFoundError):
            manager.resume("job_missing")
        job = manager.store.create_job({"input": str(self.mkv)})
        manager.store.claim_queued(job["id"])
        manager.store.pause_running(job["id"])
        with self.assertRaises(ConflictError):
            manager.resume(job["id"])
        self.assertEqual(manager.get_job(job["id"])["state"], "paused")

    def test_startup_cleans_orphaned_files_for_terminal_and_missing_jobs(self):
        store = JobStore(self.config)
        terminal = store.create_job({"input": str(self.mkv)})
        store.claim_queued(terminal["id"])
        store.complete_running(terminal["id"])
        store.close()
        for job_id in (terminal["id"], "job_deleted"):
            store_dir = Path(self.config.state_dir)
            (store_dir / "checkpoints" / job_id).mkdir(parents=True)
            (store_dir / "work" / job_id).mkdir(parents=True)
        manager = self.new_manager(FakeConverter())
        manager.start()
        for job_id in (terminal["id"], "job_deleted"):
            self.assertFalse(manager.store.checkpoint_dir(job_id).exists())
            self.assertFalse(manager.store.work_dir(job_id).exists())

    def test_failure_marks_job_failed_cleans_up_and_continues(self):
        fake = FakeConverter(fail_with="boom")
        manager = self.new_manager(fake)
        job1 = manager.submit({"input": str(self.mkv)})
        job2 = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "b.mkv")}
        )
        manager.start()
        wait_until(
            lambda: manager.get_job(job1["id"])["state"] == "failed"
            and manager.get_job(job2["id"])["state"] == "failed"
        )
        for job in (job1, job2):
            record = manager.get_job(job["id"])
            self.assertEqual(record["error"], "boom")
            self.assertIsNone(record["progress"]["eta_seconds"])
            self.assertIsNotNone(record["finished_at"])
            self.assertFalse(manager.store.work_dir(job["id"]).exists())
            self.assertFalse(manager.store.checkpoint_dir(job["id"]).exists())

    def test_invalid_and_missing_operations_raise_domain_errors(self):
        fake = FakeConverter(complete_event=threading.Event())
        manager = self.new_manager(fake)
        manager.start()
        with self.assertRaises(NotFoundError):
            manager.get_job("job_missing")
        with self.assertRaises(NotFoundError):
            manager.pause("job_missing")
        with self.assertRaises(NotFoundError):
            manager.suspend("job_missing")
        with self.assertRaises(NotFoundError):
            manager.resume("job_missing")
        with self.assertRaises(NotFoundError):
            manager.cancel("job_missing")
        with self.assertRaises(NotFoundError):
            manager.delete("job_missing")
        job = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job["id"])["state"] == "running")
        with self.assertRaises(ConflictError):
            manager.resume(job["id"])
        with self.assertRaises(ConflictError):
            manager.delete(job["id"])
        manager.cancel(job["id"])
        queued = manager.submit(
            {"input": str(self.mkv), "output": str(Path(self.config.output_dir) / "q.mkv")}
        )
        with self.assertRaises(ConflictError):
            manager.suspend(queued["id"])
        manager.cancel(queued["id"])

    def test_delete_terminal_job_removes_record_but_not_outputs(self):
        fake = FakeConverter(write_output=True)
        manager = self.new_manager(fake)
        job = manager.submit({"input": str(self.mkv)})
        manager.start()
        wait_until(lambda: manager.get_job(job["id"])["state"] == "completed")
        output = Path(self.config.output_dir) / "movie - Upscaled.mkv"
        self.assertTrue(output.is_file())
        manager.delete(job["id"])
        with self.assertRaises(NotFoundError):
            manager.get_job(job["id"])
        self.assertTrue(output.is_file())

    def test_shutdown_leaves_running_job_for_restart_resume(self):
        fake = FakeConverter(complete_event=threading.Event())
        manager = self.new_manager(fake)
        manager.start()
        job = manager.submit({"input": str(self.mkv)})
        wait_until(lambda: manager.get_job(job["id"])["state"] == "running")
        wait_until(lambda: fake.active == 1)
        manager.shutdown()
        self.assertEqual(fake.active, 0)
        record = manager.get_job(job["id"])
        self.assertEqual(record["state"], "running")
        self.assertTrue(manager.store.work_dir(job["id"]).exists())
        self.assertTrue(
            (manager.store.checkpoint_dir(job["id"]) / "manifest.json").exists()
        )

        # New worker process/manager resumes interrupted running job from state.
        resumed_fake = FakeConverter()
        manager2 = self.new_manager(resumed_fake)
        manager2.start()
        wait_until(lambda: manager2.get_job(job["id"])["state"] == "completed")
        self.assertEqual(len(resumed_fake.calls), 1)
        self.assertEqual(resumed_fake.calls[0]["job_id"], job["id"])
        self.assertEqual(resumed_fake.calls[0]["previous_calls"], 1)
        self.assertEqual(
            manager2.get_job(job["id"])["progress"],
            {"percent": 100, "eta_seconds": None},
        )

    def test_startup_keeps_paused_paused_and_queued_queued(self):
        # Build persisted state directly, as after a worker crash.
        store = JobStore(self.config)
        old_paused = store.create_job({"input": str(self.mkv)})
        store.claim_queued(old_paused["id"])
        store.pause_running(old_paused["id"])
        queued = store.create_job({"input": str(self.mkv)})
        store.close()
        for job_id in (old_paused["id"], queued["id"]):
            cdir = Path(self.config.state_dir) / "checkpoints" / job_id
            cdir.mkdir(parents=True)
            write_json_atomic(cdir / "manifest.json", {"calls": 1})
        fake = FakeConverter()
        manager = self.new_manager(fake)
        manager.start()
        time.sleep(0.2)
        self.assertEqual(manager.get_job(old_paused["id"])["state"], "paused")
        self.assertEqual(manager.get_job(queued["id"])["state"], "queued")
        self.assertEqual(fake.calls, [])
        manager.resume(old_paused["id"])
        wait_until(
            lambda: manager.get_job(old_paused["id"])["state"] == "completed"
            and manager.get_job(queued["id"])["state"] == "completed"
        )
        self.assertEqual(fake.calls[0]["job_id"], old_paused["id"])
        self.assertEqual(fake.calls[0]["previous_calls"], 1)

    def test_startup_keeps_suspended_and_lets_queued_jobs_run(self):
        store = JobStore(self.config)
        old_suspended = store.create_job({"input": str(self.mkv)})
        store.claim_queued(old_suspended["id"])
        store.suspend_running(old_suspended["id"])
        queued = store.create_job({"input": str(self.mkv)})
        store.close()
        for job_id in (old_suspended["id"], queued["id"]):
            cdir = Path(self.config.state_dir) / "checkpoints" / job_id
            cdir.mkdir(parents=True)
            write_json_atomic(cdir / "manifest.json", {"calls": 1})
        fake = FakeConverter()
        manager = self.new_manager(fake)
        manager.start()
        wait_until(lambda: manager.get_job(queued["id"])["state"] == "completed")
        self.assertEqual(manager.get_job(old_suspended["id"])["state"], "suspended")
        self.assertTrue(
            (manager.store.checkpoint_dir(old_suspended["id"]) / "manifest.json").exists()
        )
        manager.resume(old_suspended["id"])
        wait_until(
            lambda: manager.get_job(old_suspended["id"])["state"] == "completed"
        )
        self.assertEqual(fake.calls[0]["job_id"], queued["id"])
        self.assertEqual(fake.calls[1]["job_id"], old_suspended["id"])
        self.assertEqual(fake.calls[1]["previous_calls"], 1)

    def test_submit_rejects_existing_output_and_invalid_payload(self):
        fake = FakeConverter()
        manager = self.new_manager(fake)
        existing = Path(self.config.output_dir) / "exists.mkv"
        existing.write_bytes(b"old")
        from enhancia_realviformer.errors import ValidationError

        with self.assertRaises(ValidationError):
            manager.submit({"input": str(self.mkv), "output": str(existing)})
        with self.assertRaises(ValidationError):
            manager.submit({"input": "relative.mkv"})
        self.assertEqual(manager.list_jobs(), [])

    def test_pause_suspend_and_cancel_racing_completion_keep_consistent_state(self):
        for action in ("pause", "suspend", "cancel"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = make_config(root)
                mkv = make_mkv(config)
                started = threading.Event()

                class CompletingConverter:
                    def __call__(self, job_id, parameters, config, control, progress):
                        started.set()
                        deadline = time.monotonic() + 2.0
                        while time.monotonic() < deadline:
                            if control.stop_requested:
                                from enhancia_realviformer.converter import RunOutcome

                                return RunOutcome.STOPPED
                            time.sleep(0.005)
                        return "completed"

                manager = JobManager(config, converter=CompletingConverter())
                try:
                    manager.start()
                    job = manager.submit({"input": str(mkv)})
                    wait_until(started.is_set)
                    try:
                        if action == "cancel":
                            manager.cancel(job["id"])
                        elif action == "suspend":
                            manager.suspend(job["id"])
                        else:
                            manager.pause(job["id"])
                    except ConflictError:
                        pass
                    wait_until(
                        lambda: manager.get_job(job["id"])["state"]
                        in ("completed", "cancelled", "paused", "suspended")
                    )
                finally:
                    manager.close()


if __name__ == "__main__":
    unittest.main()
