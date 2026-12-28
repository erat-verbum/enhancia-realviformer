"""Pipeline logic tests using stubbed model/decoder/encoder (CPU-only)."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from enhancia_realviformer import checkpoints, frames, pipeline
from enhancia_realviformer.control import JobControl
from enhancia_realviformer.errors import ChunkAborted
from enhancia_realviformer.jobspec import JobOptions
from enhancia_realviformer.media import build_layout, geometry_from_luma
from tests.support import make_media


class FakeBatch:
    def __init__(self, n: int):
        self.n = n
        self.shape = (1, n)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            start, stop, step = key[1].indices(self.n)
            return FakeBatch(max(0, len(range(start, stop, step))))
        return self


class FakeRuntime:
    device = "cpu"


class FakeWriter:
    instances: list["FakeWriter"] = []

    def __init__(self, output_path, layout, fps, ui, *,
                 progress_base=0, label="", grain_table=None):
        self.output_path = Path(output_path)
        self.frames = 0
        self.grain_table = grain_table
        self.grain_text = (
            Path(grain_table).read_text() if grain_table is not None else None
        )
        self.aborted = False
        self.closed = False
        FakeWriter.instances.append(self)

    def close(self):
        self.closed = True
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_bytes(f"chunk{self.frames}".encode())
        return self.output_path, self.frames

    def abort(self):
        self.aborted = True
        self.output_path.unlink(missing_ok=True)


def fake_chunks(input_path, media, geom, layout, temp_dir, chunk_frames=16,
                on_decode_error=None, start_frame=0, max_frames=None,
                seek_time=None):
    remaining = max(0, int(media.packets) - int(start_frame))
    if remaining:
        yield FakeBatch(remaining)


class PipelineStubTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input_path = self.root / "input.mkv"
        self.input_path.write_bytes(b"source")
        self.output_path = self.root / "output" / "movie - Upscaled.mkv"
        self.checkpoint_dir = self.root / "state" / "checkpoints" / "job_1"
        self.work_dir = self.root / "state" / "work" / "job_1"
        self.media = make_media(
            width=640, height=480, sar=None, disp_width=640, disp_height=480,
            fps=make_media().fps, packets=40, video_duration=1.6,
            field_order="progressive",
        )
        self.geom = geometry_from_luma([], [], 640, 480)
        self.options = JobOptions(mode="4x-3x", grain_preset=None,
                                  input_pixels="native")
        FakeWriter.instances = []
        self.load_calls = []
        self.release_calls = []
        self.mux_calls = []
        self.inference_calls = []

        def fake_load(weights_path, layout, device, **kwargs):
            self.load_calls.append((weights_path, layout, device, kwargs))
            return FakeRuntime(), {"compile_mode": "eager", "compile_seconds": 0.0}

        def fake_release(runtime):
            if runtime is not None:
                self.release_calls.append(runtime)

        def fake_inference(runtime, layout, batches, writer, leadin_frames, *,
                           feat_prop, prev_frame, abort_check):
            frames = 0
            for batch in batches:
                if abort_check is not None and abort_check():
                    raise ChunkAborted()
                frames += int(batch.shape[1])
            self.inference_calls.append(frames)
            writer.frames = frames - leadin_frames
            return frames, frames - leadin_frames, None, None

        def fake_mux(chunk_paths, source, media, temp_dir, final_path, ui,
                     control=None):
            self.mux_calls.append([Path(p) for p in chunk_paths])
            final_path = Path(final_path)
            final_path.parent.mkdir(parents=True, exist_ok=True)
            final_path.write_bytes(
                b"|".join(Path(p).read_bytes() for p in chunk_paths)
            )

        self.patches = [
            mock.patch.object(pipeline, "probe_media", return_value=self.media),
            mock.patch.object(pipeline, "detect_geometry", return_value=self.geom),
            mock.patch.object(pipeline, "build_layout", side_effect=build_layout),
            mock.patch.object(pipeline, "_load_runtime", side_effect=fake_load),
            mock.patch.object(pipeline, "_release_runtime", side_effect=fake_release),
            mock.patch.object(pipeline, "_run_inference", side_effect=fake_inference),
            mock.patch.object(pipeline.frames, "ffmpeg_frame_chunks",
                              side_effect=fake_chunks),
            mock.patch.object(pipeline, "AV1Writer", FakeWriter),
            mock.patch.object(pipeline, "mux_output", side_effect=fake_mux),
            mock.patch.object(pipeline, "verify_output", return_value=None),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.patches):
            patcher.stop()
        self.tmp.cleanup()

    def run_pipeline(self, **overrides):
        kwargs = {
            "checkpoint_dir": self.checkpoint_dir,
            "work_dir": self.work_dir,
            "weights_path": self.root / "missing-weights.pth",
            "chunk_seconds": 0.1,
            "lead_in_frames": 0,
            "compile_step": False,
            "control": JobControl(),
        }
        kwargs.update(overrides)
        return pipeline.upscale_mkv(
            self.input_path, self.output_path, self.options, **kwargs
        )

    def manifest(self):
        return json.loads(
            checkpoints.manifest_path(self.checkpoint_dir).read_text()
        )

    def test_manifest_records_explicit_non_bt709_color_conversion(self):
        self.media.color_space = "bt470bg"
        self.media.color_transfer = "bt470bg"
        self.media.color_primaries = "bt470bg"
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(
            self.manifest()["color_conversion"], ["bt470bg", "bt470bg"]
        )
        self.assertIsNone(self.manifest()["color_tone_map"])

    def test_manifest_records_hdr_tone_mapping(self):
        self.media.color_space = "bt2020nc"
        self.media.color_transfer = "smpte2084"
        self.media.color_primaries = "bt2020"
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(
            self.manifest()["color_conversion"], ["bt2020", "smpte2084"]
        )
        self.assertEqual(self.manifest()["color_tone_map"], "hable")

    def test_legacy_manifest_without_color_keys_resumes_bt709(self):
        # Pre-color-conversion manifests lack both keys. Untagged/BT.709 jobs
        # keep resuming because the expected values are None.
        first = self.run_pipeline()
        self.assertEqual(first.outcome, pipeline.RunOutcome.COMPLETED)
        self.output_path.unlink()
        manifest_file = checkpoints.manifest_path(self.checkpoint_dir)
        legacy = json.loads(manifest_file.read_text())
        legacy.pop("color_conversion", None)
        legacy.pop("color_tone_map", None)
        manifest_file.write_text(json.dumps(legacy))
        resumed = self.run_pipeline()
        self.assertEqual(resumed.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(resumed.chunks_reused, 3)
        self.assertEqual(resumed.processed_frames, 0)

    def test_legacy_manifest_without_color_keys_rejects_non_bt709(self):
        # A legacy manifest for an explicit non-BT.709 source must be rejected
        # so unconverted saved chunks cannot be mixed with converted ones.
        self.media.color_transfer = "bt470bg"
        self.media.color_primaries = "bt470bg"
        self.media.color_space = "bt470bg"
        first = self.run_pipeline()
        self.assertEqual(first.outcome, pipeline.RunOutcome.COMPLETED)
        self.output_path.unlink()
        manifest_path = checkpoints.manifest_path(self.checkpoint_dir)
        legacy = json.loads(manifest_path.read_text())
        legacy.pop("color_conversion", None)
        legacy.pop("color_tone_map", None)
        manifest_path.write_text(json.dumps(legacy))
        with self.assertRaises(RuntimeError) as ctx:
            self.run_pipeline()
        self.assertIn("color_conversion", str(ctx.exception))

    def test_runs_chunks_atomically_and_source_complete_rerun_reuses_chunks(self):
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.frames, 40)
        self.assertEqual(result.chunks_total, 3)
        self.assertEqual(result.chunks_reused, 0)
        self.assertEqual(result.processed_frames, 40)
        self.assertEqual(self.inference_calls, [16, 16, 8])
        self.assertEqual(len(self.load_calls), 1)
        self.assertEqual(len(self.release_calls), 1)
        self.assertEqual(
            self.output_path.read_bytes(), b"chunk16|chunk16|chunk8"
        )
        manifest = self.manifest()
        self.assertTrue(manifest["source_complete"])
        self.assertEqual(manifest["total_frames"], 40)
        self.assertEqual(
            [(c["start"], c["end"], c["frames"]) for c in manifest["chunks"]],
            [(0, 16, 16), (16, 32, 16), (32, 40, 8)],
        )
        self.assertFalse(self.work_dir.exists())

        # A rerun whose manifest marks all source chunks complete skips model
        # load/inference entirely and only remuxes/verifies/publishes.
        self.output_path.unlink()
        result2 = self.run_pipeline()
        self.assertEqual(result2.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result2.chunks_reused, 3)
        self.assertEqual(result2.processed_frames, 0)
        self.assertEqual(len(self.load_calls), 1)
        self.assertEqual(self.inference_calls, [16, 16, 8])
        self.assertEqual(
            self.output_path.read_bytes(), b"chunk16|chunk16|chunk8"
        )

    def test_pause_after_chunk_resume_reuses_saved_chunks(self):
        control = JobControl()

        def pause_after_first(runtime, layout, batches, writer, leadin_frames, *,
                              feat_prop, prev_frame, abort_check):
            frames = 0
            for batch in batches:
                frames += int(batch.shape[1])
            writer.frames = frames
            self.inference_calls.append(frames)
            if len(self.inference_calls) == 1:
                control.request_pause()
            return frames, frames, None, None

        with mock.patch.object(
            pipeline, "_run_inference", side_effect=pause_after_first
        ):
            first = self.run_pipeline(control=control)
        self.assertEqual(first.outcome, pipeline.RunOutcome.STOPPED)
        self.assertEqual(first.frames, 16)
        self.assertEqual(first.chunks_total, 1)
        self.assertEqual(self.inference_calls, [16])
        self.assertFalse(self.output_path.exists())
        manifest = self.manifest()
        self.assertEqual(len(manifest["chunks"]), 1)
        self.assertFalse(manifest["source_complete"])
        self.assertTrue(
            (self.checkpoint_dir / "chunk_00000.mkv").is_file()
        )
        # Transient work files are not kept across a pause; the checkpoint
        # manifest/chunks are enough to resume.
        self.assertFalse(self.work_dir.exists())

        second = self.run_pipeline()
        self.assertEqual(second.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(second.frames, 40)
        self.assertEqual(second.chunks_total, 3)
        self.assertEqual(second.chunks_reused, 1)
        self.assertEqual(second.processed_frames, 24)
        self.assertEqual(self.inference_calls, [16, 16, 8])
        self.assertEqual(len(self.load_calls), 2)
        self.assertEqual(
            self.output_path.read_bytes(), b"chunk16|chunk16|chunk8"
        )

    def test_cancel_aborts_inflight_chunk_and_keeps_previous_chunks(self):
        # Prepare a completed first chunk.
        control = JobControl()

        def stop_first(runtime, layout, batches, writer, leadin_frames, *,
                       feat_prop, prev_frame, abort_check):
            frames = sum(int(b.shape[1]) for b in batches)
            writer.frames = frames
            self.inference_calls.append(frames)
            control.request_pause()
            return frames, frames, None, None

        with mock.patch.object(pipeline, "_run_inference", side_effect=stop_first):
            first = self.run_pipeline(control=control)
        self.assertEqual(first.outcome, pipeline.RunOutcome.STOPPED)
        self.assertEqual(len(self.manifest()["chunks"]), 1)

        def abort_next(runtime, layout, batches, writer, leadin_frames, *,
                       feat_prop, prev_frame, abort_check):
            raise ChunkAborted()

        with mock.patch.object(pipeline, "_run_inference", side_effect=abort_next):
            second = self.run_pipeline()
        self.assertEqual(second.outcome, pipeline.RunOutcome.STOPPED)
        self.assertEqual(second.chunks_total, 1)
        manifest = self.manifest()
        self.assertEqual(len(manifest["chunks"]), 1)
        self.assertFalse((self.checkpoint_dir / "chunk_00001.mkv").exists())
        self.assertFalse(
            (self.work_dir / "chunk_00001.partial.mkv").exists()
        )
        self.assertTrue(any(w.aborted for w in FakeWriter.instances))
        self.assertTrue((self.checkpoint_dir / "chunk_00000.mkv").is_file())

    def test_default_grain_writes_and_cleans_chunk_tables(self):
        self.options = JobOptions(
            mode="4x-3x", grain_preset="Classic35", input_pixels="native"
        )
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        writer_tables = [
            w.grain_text for w in FakeWriter.instances if w.grain_text is not None
        ]
        self.assertEqual(len(writer_tables), 3)
        self.assertTrue(all(t.startswith("filmgrn1\n") for t in writer_tables))
        seeds = [
            int(t.splitlines()[1].split()[4]) for t in writer_tables
        ]
        self.assertEqual(len(set(seeds)), 3)
        self.assertFalse(self.work_dir.exists())
        self.assertEqual(
            list(self.checkpoint_dir.glob(".grain_chunk_*.tbl")), []
        )

    def test_manifest_mismatch_rejected_before_runtime_load(self):
        first = self.run_pipeline()
        self.assertEqual(first.outcome, pipeline.RunOutcome.COMPLETED)
        self.output_path.unlink()
        changed = JobOptions(mode="4x-2x", grain_preset=None,
                             input_pixels="native")
        with self.assertRaises(RuntimeError) as ctx:
            pipeline.upscale_mkv(
                self.input_path,
                self.output_path,
                changed,
                checkpoint_dir=self.checkpoint_dir,
                work_dir=self.work_dir,
                weights_path=self.root / "missing-weights.pth",
                chunk_seconds=0.1,
                lead_in_frames=0,
                compile_step=False,
                control=JobControl(),
            )
        self.assertIn("does not match", str(ctx.exception))
        self.assertEqual(len(self.load_calls), 1)
        self.assertFalse(self.output_path.exists())

    def test_existing_output_is_never_overwritten(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            self.run_pipeline()
        self.assertEqual(self.output_path.read_bytes(), b"existing")
        self.assertEqual(self.load_calls, [])
        self.assertFalse(self.checkpoint_dir.exists())

    def test_exact_chunk_multiple_finishes_without_empty_chunk(self):
        self.media.packets = 32
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.frames, 32)
        self.assertEqual(result.chunks_total, 2)
        self.assertEqual(result.processed_frames, 32)
        manifest = self.manifest()
        self.assertEqual(len(manifest["chunks"]), 2)
        self.assertTrue(manifest["source_complete"])
        self.assertEqual(manifest["total_frames"], 32)
        self.assertEqual(self.output_path.read_bytes(), b"chunk16|chunk16")

    def test_publish_race_never_overwrites_existing_output(self):
        def race_in_verify(*args, **kwargs):
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_bytes(b"raced output")
            return None

        with mock.patch.object(
            pipeline, "verify_output", side_effect=race_in_verify
        ):
            with self.assertRaises(FileExistsError):
                self.run_pipeline()
        self.assertEqual(self.output_path.read_bytes(), b"raced output")
        self.assertFalse(
            list(self.output_path.parent.glob(".*.partial.mkv"))
        )
        self.assertEqual(len(self.manifest()["chunks"]), 3)
        self.assertFalse(self.work_dir.exists())

    def test_verify_failure_publishes_nothing_and_reuses_chunks(self):
        with mock.patch.object(
            pipeline, "verify_output", side_effect=RuntimeError("bad output")
        ):
            with self.assertRaises(RuntimeError) as ctx:
                self.run_pipeline()
        self.assertIn("bad output", str(ctx.exception))
        self.assertFalse(self.output_path.exists())
        self.assertFalse(
            list(self.output_path.parent.glob(".*.partial.mkv"))
        )
        self.assertEqual(len(self.manifest()["chunks"]), 3)
        self.assertFalse(self.work_dir.exists())

        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertEqual(result.chunks_reused, 3)
        self.assertEqual(result.processed_frames, 0)
        self.assertTrue(self.output_path.is_file())

    def test_decode_error_is_not_committed_as_source_end(self):
        def failing_chunks(
            input_path, media, geom, layout, temp_dir, chunk_frames=16,
            on_decode_error=None, start_frame=0, max_frames=None,
            seek_time=None,
        ):
            if on_decode_error is not None:
                on_decode_error("decoder failed")
            yield FakeBatch(8)

        with mock.patch.object(
            pipeline.frames, "ffmpeg_frame_chunks", side_effect=failing_chunks
        ):
            with self.assertRaises(RuntimeError) as ctx:
                self.run_pipeline()
        self.assertIn("Input decode failed", str(ctx.exception))
        manifest = self.manifest()
        self.assertEqual(manifest["chunks"], [])
        self.assertFalse(manifest["source_complete"])
        self.assertEqual(manifest["total_frames"], 0)
        self.assertFalse(self.output_path.exists())

    def test_stop_during_verify_prevents_publish_and_keeps_chunks(self):
        for action in ("pause", "shutdown", "cancel"):
            with self.subTest(action=action):
                control = JobControl()

                def stop_in_verify(*args, **kwargs):
                    getattr(control, f"request_{action}")()
                    return None

                with mock.patch.object(
                    pipeline, "verify_output", side_effect=stop_in_verify
                ):
                    result = self.run_pipeline(control=control)
                self.assertEqual(result.outcome, pipeline.RunOutcome.STOPPED)
                self.assertFalse(self.output_path.exists())
                self.assertFalse(
                    list(self.output_path.parent.glob(".*.partial.mkv"))
                )
                manifest = self.manifest()
                self.assertEqual(len(manifest["chunks"]), 3)
                self.assertTrue(manifest["source_complete"])

        # Once the stop flags are clear, the completed chunks are reused and
        # the verified output is published.
        result = self.run_pipeline()
        self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
        self.assertTrue(self.output_path.is_file())
        self.assertEqual(result.chunks_reused, 3)
        self.assertEqual(result.processed_frames, 0)

    def test_abort_during_verify_returns_stopped(self):
        control = JobControl()

        def abort_in_verify(*args, **kwargs):
            control.request_shutdown()
            raise ChunkAborted()

        with mock.patch.object(
            pipeline, "verify_output", side_effect=abort_in_verify
        ):
            result = self.run_pipeline(control=control)
        self.assertEqual(result.outcome, pipeline.RunOutcome.STOPPED)
        self.assertFalse(self.output_path.exists())
        self.assertFalse(
            list(self.output_path.parent.glob(".*.partial.mkv"))
        )


class FramesStreamTests(unittest.TestCase):
    class Batch:
        def __init__(self, values):
            self.values = list(values)
            self.shape = (1, len(self.values), 1)

        def __getitem__(self, key):
            first, second = key
            if isinstance(first, int):
                return self.values[second]
            return FramesStreamTests.Batch(self.values[second])

    def test_aligned_seek_stream_continues_after_aligned_batch(self):
        state = {"closed": False}

        def fake_ffmpeg_chunks(*args, **kwargs):
            try:
                yield self.Batch([0, 1, 2, 3, 4])
                yield self.Batch([5, 6, 7, 8])
                yield self.Batch([9, 10])
            finally:
                state["closed"] = True

        fake_torch = types.SimpleNamespace(equal=lambda a, b: a == b)
        with mock.patch.object(
            frames, "ffmpeg_frame_chunks", side_effect=fake_ffmpeg_chunks
        ), mock.patch.dict(sys.modules, {"torch": fake_torch}):
            stream = frames.open_aligned_seek_stream(
                Path("input.mkv"), object(), object(), object(),
                Path("."), 0.5, 2, on_decode_error=lambda msg: None,
            )
            values = [value for batch in stream for value in batch.values]
            self.assertEqual(values, [3, 4, 5, 6, 7, 8, 9, 10])
            self.assertTrue(state["closed"])

            # Closing the aligned stream early also closes the decoder stream.
            state["closed"] = False
            stream = frames.open_aligned_seek_stream(
                Path("input.mkv"), object(), object(), object(),
                Path("."), 0.5, 1, on_decode_error=lambda msg: None,
            )
            first = next(stream)
            self.assertEqual(first.values, [2, 3, 4])
            stream.close()
            self.assertTrue(state["closed"])


class ProgressTests(unittest.TestCase):
    def test_progress_callback_only_tracks_upscale_stage(self):
        import contextlib
        import io

        from enhancia_realviformer import progress

        calls = []
        ui = progress.TimelineUI(
            on_progress=lambda percent, eta: calls.append((percent, eta))
        )
        with contextlib.redirect_stdout(io.StringIO()):
            ui.stage(0, "Analyze")
            ui.update(extra="12 packets")
            ui.stage(1, "Geometry")
            ui.update(extra="active")
            ui.stage(2, "Load model")
            ui.update(extra="loaded")
            self.assertEqual(calls, [])
            ui.stage(3, "Upscale + AV1", total_frames=100, start_frames=0)
            ui.update(frames=25, extra="chunk 1")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], 25)
            ui.stage(5, "Verify")
            ui.update(extra="verified")
            ui.close()
        self.assertEqual(len(calls), 1)
        self.assertLess(calls[0][0], 100)


class OutputValidationTests(unittest.TestCase):
    def setUp(self):
        self.media = make_media(
            streams=[
                {"codec_type": "video", "codec_name": "mpeg2video"},
                {"codec_type": "audio", "codec_name": "ac3"},
                {"codec_type": "subtitle", "codec_name": "dvd_subtitle"},
            ]
        )
        geom = geometry_from_luma([], [], 1024, 576)
        self.layout = build_layout("4x-3x", geom, self.media, "native")
        self.good = {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "av1",
                    "width": self.layout.output_w,
                    "height": self.layout.output_h,
                    "pix_fmt": "yuv420p10le",
                    "color_range": "tv",
                    "color_space": "bt709",
                    "color_transfer": "bt709",
                    "color_primaries": "bt709",
                    "avg_frame_rate": "25/1",
                    "nb_read_packets": "100",
                },
                {"codec_type": "audio", "codec_name": "ac3"},
                {"codec_type": "subtitle", "codec_name": "dvd_subtitle"},
            ]
        }

    def test_good_probe_passes(self):
        self.assertEqual(
            pipeline.validate_output_probe(
                self.good, self.media, self.layout, 100
            ),
            [],
        )

    def test_problems_detected(self):
        cases = [
            ("codec_name", "hevc", "codec=hevc"),
            ("width", 10, "size=10x"),
            ("pix_fmt", "yuv420p", "pix_fmt=yuv420p"),
            ("color_range", "pc", "color_range=pc"),
            ("color_space", "bt601", "color_space=bt601"),
            ("color_transfer", "smpte170m", "color_transfer=smpte170m"),
            ("color_primaries", "bt470bg", "color_primaries=bt470bg"),
            ("avg_frame_rate", "30000/1001", "fps="),
            ("nb_read_packets", "99", "frames=99"),
            ("nb_read_packets", "0", "frames=0"),
        ]
        for key, value, expected in cases:
            with self.subTest(key=key):
                data = json.loads(json.dumps(self.good))
                data["streams"][0][key] = value
                problems = pipeline.validate_output_probe(
                    data, self.media, self.layout, 100
                )
                self.assertTrue(
                    any(expected in p for p in problems), problems
                )

    def test_non_video_and_video_count_problems(self):
        data = json.loads(json.dumps(self.good))
        data["streams"] = data["streams"][:1]
        problems = pipeline.validate_output_probe(
            data, self.media, self.layout, 100
        )
        self.assertTrue(any("non-video streams" in p for p in problems))
        data = json.loads(json.dumps(self.good))
        data["streams"].append(dict(data["streams"][0]))
        problems = pipeline.validate_output_probe(
            data, self.media, self.layout, 100
        )
        self.assertTrue(any("Expected one video stream" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
