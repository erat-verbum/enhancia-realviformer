"""Real end-to-end GPU media regression tests (opt-in on a GPU runner).

Enable with ``REALVIFORMER_MEDIA_TESTS=1``. Fixture clips are checksum-pinned
GitHub Release assets from ``tests/fixtures/manifest.json``; fetch them with
``python3 scripts/fetch_fixtures.py``. These tests are intentionally excluded
from default CPU-only code tests.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from enhancia_realviformer import checkpoints, frames, grain, pipeline
from enhancia_realviformer.config import Config
from enhancia_realviformer.control import JobControl
from enhancia_realviformer.grain import parse_grain_preset
from enhancia_realviformer.jobspec import JobOptions
from enhancia_realviformer.media import (
    build_layout,
    detect_geometry,
    needs_deinterlace,
    parse_fraction,
    probe_json,
    probe_media,
)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = Path(__file__).resolve().parent / "fixtures" / "manifest.json"
FIXTURE_DIR = Path(os.getenv("REALVIFORMER_FIXTURE_DIR", ROOT / ".cache" / "fixtures"))
WEIGHTS_PATH = ROOT / "weights" / "weights.pth"
WEIGHTS_SHA256 = "25d49a0128b1ecf218d8717b8a4041748b7fde25d8defb4ce82e53f120de9804"
RUN_MEDIA = os.getenv("REALVIFORMER_MEDIA_TESTS") == "1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _psnr(a, b) -> float:
    import numpy as np

    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return 100.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


def _ssim(a, b, window: int = 11) -> float:
    import numpy as np

    a = a.astype(np.float64)
    b = b.astype(np.float64)

    def box(x):
        s = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), axis=0), axis=1)
        return (
            s[window:, window:]
            - s[:-window, window:]
            - s[window:, :-window]
            + s[:-window, :-window]
        ) / (window * window)

    mu_a = box(a)
    mu_b = box(b)
    sig_a = box(a * a) - mu_a * mu_a
    sig_b = box(b * b) - mu_b * mu_b
    sig_ab = box(a * b) - mu_a * mu_b
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    score = (
        (2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)
        / ((mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2))
    )
    return float(score.mean())


def _http_json(base: str, method: str, path: str, payload=None, timeout: float = 300):
    import urllib.error
    import urllib.request

    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        base + path, data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        body = exc.read()
        exc.close()
        return exc.code, json.loads(body) if body else None


class QualityMetricTests(unittest.TestCase):
    def test_psnr_and_ssim_basic_behaviour(self):
        try:
            import numpy as np
        except Exception:
            self.skipTest("numpy not installed")
        rng = np.random.default_rng(1)
        image = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        self.assertGreater(_psnr(image, image), 90)
        self.assertAlmostEqual(_ssim(image, image), 1.0, places=6)
        noisy = np.clip(
            image.astype(np.float32) + rng.normal(0, 15, image.shape), 0, 255
        ).astype(np.uint8)
        self.assertLess(_psnr(image, noisy), _psnr(image, image))
        self.assertLess(_ssim(image, noisy), 1.0)


@unittest.skipUnless(RUN_MEDIA, "set REALVIFORMER_MEDIA_TESTS=1 on a GPU runner")
class MediaRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise AssertionError("REALVIFORMER_MEDIA_TESTS requires a CUDA GPU")
        if not WEIGHTS_PATH.is_file():
            raise AssertionError(f"RealViformer weights missing: {WEIGHTS_PATH}")
        if _sha256(WEIGHTS_PATH) != WEIGHTS_SHA256:
            raise AssertionError("RealViformer weights checksum mismatch")
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def _fixture(self, name: str) -> Path:
        meta = self.manifest["assets"][name]
        path = FIXTURE_DIR / name
        if not path.is_file():
            raise AssertionError(
                f"fixture {name} missing under {FIXTURE_DIR}; "
                "run scripts/fetch_fixtures.py"
            )
        if path.stat().st_size != int(meta["size"]) or _sha256(path) != meta["sha256"]:
            raise AssertionError(f"fixture checksum/size mismatch: {name}")
        return path

    def _config(self, chunk_seconds: float) -> Config:
        return dataclasses.replace(
            Config(),
            weights_path=WEIGHTS_PATH,
            grain_dir=ROOT / "grain_presets" / "grav1synth",
            device=os.getenv("REALVIFORMER_DEVICE", "cuda:0"),
            chunk_seconds=chunk_seconds,
            compile_step=True,
            compile_mode="default",
            cuda_graph=True,
            spynet_compile=True,
        )

    def _run_case(self, fixture: Path, case: dict, tmp: Path):
        config = self._config(float(case.get("chunk_seconds", 600)))
        options = JobOptions(
            mode=case["mode"],
            grain_preset=parse_grain_preset(case["grain_preset"]),
            input_pixels=case["input_pixels"],
        )
        output = tmp / "out" / f"{case['name']}.mkv"
        checkpoint_dir = tmp / "state" / "checkpoints" / case["name"]
        work_dir = tmp / "state" / "work" / case["name"]
        result = pipeline.upscale_mkv(
            fixture,
            output,
            options,
            checkpoint_dir=checkpoint_dir,
            work_dir=work_dir,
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
            control=JobControl(),
        )
        return result, options, output, checkpoint_dir

    def _mkv_json(self, path: Path) -> dict:
        raw = subprocess.check_output(["mkvmerge", "-J", str(path)], text=True)
        return json.loads(raw)

    def _without_uids(self, value):
        if isinstance(value, dict):
            return {
                k: self._without_uids(v)
                for k, v in value.items()
                if k not in {"uid", "num"}
            }
        if isinstance(value, list):
            return [self._without_uids(v) for v in value]
        return value

    def _nonvideo_tracks(self, doc: dict):
        tracks = []
        for track in doc.get("tracks", []):
            if track.get("type") == "video":
                continue
            props = track.get("properties", {})
            tracks.append({
                "type": track.get("type"),
                "codec": track.get("codec"),
                "language": props.get("language"),
                "name": props.get("track_name"),
                "default": bool(props.get("default_track")),
                "forced": bool(props.get("forced_track")),
            })
        return tracks

    def _stream_fingerprints(self, path: Path):
        """Hash non-video packet payloads and codec extradata via ffmpeg."""
        output = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-i", str(path), "-map", "0",
                "-c", "copy", "-f", "streamhash", "-hash", "sha256", "-",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        media_type: dict[int, str] = {}
        codec: dict[int, str] = {}
        extradata: list[tuple[int, str]] = []
        streams: list[tuple[str | None, str | None, str]] = []
        for line in output.splitlines():
            if line.startswith("#media_type "):
                idx, value = line[len("#media_type "):].split(": ", 1)
                media_type[int(idx)] = value.strip()
            elif line.startswith("#codec_id "):
                idx, value = line[len("#codec_id "):].split(": ", 1)
                codec[int(idx)] = value.strip()
            elif line.startswith("#extradata "):
                parts = [
                    part.strip()
                    for part in line[len("#extradata "):].split(",")
                ]
                extradata.append((int(parts[0]), parts[-1]))
            elif re.match(r"^\d+,\s", line):
                idx_text, rest = line.split(",", 1)
                idx = int(idx_text)
                if media_type.get(idx) != "video":
                    streams.append((media_type.get(idx), codec.get(idx), rest.strip()))
        nonvideo_extradata = [
            (media_type.get(idx), codec.get(idx), digest)
            for idx, digest in extradata
            if media_type.get(idx) != "video"
        ]
        return streams, nonvideo_extradata

    def _attachment_fingerprints(self, path: Path):
        doc = self._mkv_json(path)
        records = []
        attachments = sorted(
            doc.get("attachments", []),
            key=lambda item: (
                item.get("file_name"),
                item.get("content_type"),
                item.get("description"),
                item.get("size"),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for attachment in attachments:
                extracted = Path(tmp) / f"attachment_{attachment['id']}"
                subprocess.run(
                    [
                        "mkvextract", str(path), "attachments",
                        f"{attachment['id']}:{extracted}",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                records.append((
                    attachment.get("file_name"),
                    attachment.get("content_type"),
                    attachment.get("description"),
                    attachment.get("size"),
                    _sha256(extracted),
                ))
        return records

    def _grain_header(self, path: Path):
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(path),
                "-map", "0:v:0", "-c", "copy", "-bsf:v", "trace_headers",
                "-frames:v", "1", "-f", "null", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"trace_headers failed: {proc.stderr[-500:]}")
        headers = proc.stderr
        present = any(
            "film_grain_params_present" in line and line.rstrip().endswith("= 1")
            for line in headers.splitlines()
        )
        applies = any(
            "apply_grain" in line and line.rstrip().endswith("= 1")
            for line in headers.splitlines()
        )
        seed = None
        for line in headers.splitlines():
            match = re.search(r"\bgrain_seed\b.*?=\s*(\d+)\s*$", line)
            if match:
                seed = int(match.group(1))
                break
        return present, applies, seed

    def _decode_gray_frames(self, path: Path, prefix: str, indices, w, h):
        import numpy as np

        expr = "+".join(f"eq(n,{index})" for index in indices)
        vf = f"{prefix}select='{expr}',scale={w}:{h}:flags=bicubic,format=gray"
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", vf,
            "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
        raw = subprocess.check_output(cmd)
        frame_bytes = w * h
        if len(raw) != frame_bytes * len(indices):
            raise AssertionError(
                f"decoded {len(raw)} bytes from {path}, expected "
                f"{frame_bytes * len(indices)}"
            )
        return [
            np.frombuffer(
                raw[i * frame_bytes:(i + 1) * frame_bytes], dtype=np.uint8
            ).reshape(h, w)
            for i in range(len(indices))
        ]

    def _quality_vs_source(self, source: Path, output: Path, media, frames: int):
        indices = sorted({max(0, frames // 4), frames // 2,
                          min(frames - 1, (frames * 3) // 4)})
        fps_text = f"{media.fps.numerator}/{media.fps.denominator}"
        src_prefix = f"fps={fps_text},"
        if needs_deinterlace(media):
            src_prefix += "bwdif=mode=send_frame:parity=auto:deint=all,"
        src_frames = self._decode_gray_frames(
            source, src_prefix, indices, media.disp_width, media.disp_height
        )
        out_frames = self._decode_gray_frames(
            output, "", indices, media.disp_width, media.disp_height
        )
        return (
            min(_psnr(a, b) for a, b in zip(src_frames, out_frames)),
            min(_ssim(a, b) for a, b in zip(src_frames, out_frames)),
        )

    def _check_output(self, source: Path, output: Path, case: dict,
                      checkpoint_dir: Path, grain_dir: Path,
                      expect_checkpoints: bool = True):
        expected = case["expected"]
        media = probe_media(source)
        geom = detect_geometry(source, media)
        layout = build_layout(
            case["mode"], geom, media, case["input_pixels"]
        )
        self.assertEqual(
            (layout.output_w, layout.output_h),
            (expected["width"], expected["height"]),
        )
        data = probe_json(output, count_packets=True)
        streams = data["streams"]
        videos = [s for s in streams if s.get("codec_type") == "video"]
        self.assertEqual(len(videos), 1)
        video = videos[0]
        self.assertEqual(video.get("codec_name"), "av1")
        self.assertEqual(video.get("pix_fmt"), "yuv420p10le")
        self.assertEqual(
            (int(video["width"]), int(video["height"])),
            (expected["width"], expected["height"]),
        )
        self.assertEqual(video.get("color_range"), "tv")
        self.assertEqual(video.get("color_space"), "bt709")
        self.assertEqual(video.get("color_transfer"), "bt709")
        self.assertEqual(video.get("color_primaries"), "bt709")
        fps = parse_fraction(video.get("avg_frame_rate")) or parse_fraction(
            video.get("r_frame_rate")
        )
        self.assertEqual(fps, Fraction(expected["fps"]))
        self.assertEqual(int(video.get("nb_read_packets") or 0), expected["frames"])
        self.assertEqual(
            sum(1 for s in streams if s.get("codec_type") == "audio"),
            expected["audio"],
        )
        self.assertEqual(
            sum(1 for s in streams if s.get("codec_type") == "subtitle"),
            expected["subtitle"],
        )

        src_doc = self._mkv_json(source)
        out_doc = self._mkv_json(output)
        self.assertEqual(
            self._nonvideo_tracks(out_doc), self._nonvideo_tracks(src_doc)
        )
        self.assertEqual(
            self._stream_fingerprints(output),
            self._stream_fingerprints(source),
        )
        self.assertEqual(
            self._attachment_fingerprints(output),
            self._attachment_fingerprints(source),
        )
        self.assertEqual(
            len(out_doc.get("chapters", [])),
            len(src_doc.get("chapters", [])),
        )
        self.assertEqual(
            self._without_uids(out_doc.get("chapters", [])),
            self._without_uids(src_doc.get("chapters", [])),
        )
        self.assertEqual(
            len(out_doc.get("attachments", [])),
            len(src_doc.get("attachments", [])),
        )
        self.assertEqual(expected["chapters"], len(out_doc.get("chapters", [])))
        if media.format_tags.get("title"):
            self.assertEqual(
                data.get("format", {}).get("tags", {}).get("title"),
                media.format_tags["title"],
            )

        present, applies, _seed = self._grain_header(output)
        if expected["grain"]:
            self.assertTrue(present and applies)
            self.assertEqual(
                pipeline.inspect_grain_headers(output, case["grain_preset"]), []
            )
        else:
            self.assertFalse(present or applies)

        # Chunk-boundary grain continuity: every completed chunk's first frame
        # carries the table seed expected for its global start frame.
        if (
            expected["grain"]
            and case["grain_preset"] is not None
            and expect_checkpoints
        ):
            manifest = json.loads(
                checkpoints.manifest_path(checkpoint_dir).read_text()
            )
            chunks = manifest["chunks"]
            self.assertGreater(len(chunks), 0)
            if len(chunks) > 1:
                preset_segments = grain.parse_film_grain_table(
                    grain.grain_preset_path(case["grain_preset"], grain_dir)
                )
                base_seed = int(preset_segments[0]["seed"]) & 0xFFFF
                if base_seed == 0:
                    base_seed = 10956
                seeds = []
                for chunk in chunks:
                    expected_seed = base_seed
                    for _ in range(int(chunk["start"])):
                        expected_seed = (expected_seed + 3381) & 0xFFFF
                        if expected_seed == 0:
                            expected_seed = (expected_seed + 7391) & 0xFFFF
                    _present, _applies, seed = self._grain_header(
                        checkpoint_dir / chunk["file"]
                    )
                    self.assertEqual(seed, expected_seed, chunk["file"])
                    seeds.append(seed)
                self.assertEqual(seeds[0], base_seed)
                self.assertEqual(len(set(seeds)), len(seeds))

        if "quality" in case:
            psnr, ssim = self._quality_vs_source(
                source, output, media, expected["frames"]
            )
            if os.getenv("REALVIFORMER_REPORT_METRICS") == "1":
                print(
                    f"METRIC {case['name']} psnr_db={psnr:.3f} ssim={ssim:.5f}",
                    flush=True,
                )
            quality = case["quality"]
            self.assertGreaterEqual(
                psnr, quality["min_psnr_db"],
                f"{case['name']}: PSNR {psnr:.2f} dB below pinned threshold",
            )
            self.assertGreaterEqual(
                ssim, quality["min_ssim"],
                f"{case['name']}: SSIM {ssim:.4f} below pinned threshold",
            )
        return data

    def test_manifest_cases_end_to_end(self):
        for case in self.manifest["cases"]:
            with self.subTest(case=case["name"]), tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                fixture = self._fixture(case["fixture"])
                result, _options, output, checkpoint_dir = self._run_case(
                    fixture, case, tmp_path
                )
                self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
                self.assertTrue(output.is_file())
                self.assertEqual(result.frames, case["expected"]["frames"])
                if "min_chunks" in case:
                    self.assertGreaterEqual(result.chunks_total, case["min_chunks"])
                self._check_output(
                    fixture, output, case, checkpoint_dir,
                    ROOT / "grain_presets" / "grav1synth",
                )

    def test_generated_pillarbox_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "pillarbox.mkv"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-nostdin",
                    "-f", "lavfi", "-i", "testsrc2=size=240x180:rate=25:duration=1.2",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1.2",
                    "-vf", "pad=320:180:40:0:black,setsar=1",
                    "-c:v", "mpeg2video", "-q:v", "4",
                    "-c:a", "ac3", "-shortest",
                    "-metadata", "title=Pillarbox Smoke",
                    "-metadata:s:a:0", "language=eng",
                    str(source),
                ],
                check=True,
            )
            config = self._config(600)
            output = tmp_path / "out" / "pillarbox - Upscaled.mkv"
            result = pipeline.upscale_mkv(
                source,
                output,
                JobOptions(mode="4x-3x", grain_preset=None, input_pixels="native"),
                checkpoint_dir=tmp_path / "state" / "checkpoints" / "pillarbox",
                work_dir=tmp_path / "state" / "work" / "pillarbox",
                weights_path=config.weights_path,
                grain_dir=config.grain_dir,
                device=config.device,
                chunk_seconds=config.chunk_seconds,
                compile_mode=config.compile_mode,
            )
            self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
            media = probe_media(source)
            geom = detect_geometry(source, media)
            self.assertGreater(geom.crop_x, 0)
            self.assertGreater(geom.crop_y + geom.crop_h, 0)
            expected = {
                "name": "pillarbox",
                "mode": "4x-3x",
                "grain_preset": None,
                "input_pixels": "native",
                "expected": {
                    "width": 960, "height": 540, "fps": "25/1",
                    "frames": media.packets, "audio": 1, "subtitle": 0,
                    "chapters": 0, "grain": False,
                },
            }
            self._check_output(
                source, output, expected,
                tmp_path / "state" / "checkpoints" / "pillarbox",
                config.grain_dir,
            )
            # Full-canvas output restores clean black pillarbox bars.
            import numpy as np

            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-nostdin", "-i", str(output),
                "-frames:v", "1", "-vf", "format=gray", "-f", "rawvideo",
                "-pix_fmt", "gray", "-",
            ])
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(540, 960)
            self.assertLess(frame[:, :100].mean(), 5.0)
            self.assertLess(frame[:, 860:].mean(), 5.0)
            self.assertGreater(frame[:, 160:800].mean(), 10.0)

    def test_explicit_non_bt709_color_conversion(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = tmp_path / "tagged.mkv"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-nostdin",
                    "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=25:duration=0.4",
                    "-frames:v", "8", "-an",
                    "-vf", "setsar=1,setparams=color_primaries=bt470bg:"
                    "color_trc=bt470bg:colorspace=bt470bg:range=tv",
                    "-c:v", "mpeg2video", "-q:v", "4", "-pix_fmt", "yuv420p",
                    str(source),
                ],
                check=True,
            )
            media = probe_media(source)
            self.assertEqual(media.color_transfer, "bt470bg")
            self.assertEqual(media.color_primaries, "bt470bg")
            geom = detect_geometry(source, media)
            layout = build_layout("4x-3x", geom, media, "native")
            work = tmp_path / "work"
            work.mkdir()
            chunks = frames.ffmpeg_frame_chunks(
                source, media, geom, layout, work, chunk_frames=1, max_frames=1
            )
            batch = next(chunks)
            chunks.close()
            got = batch[0, 0].permute(1, 2, 0).float().mean((0, 1)).numpy()

            def reference(vf: str):
                raw = subprocess.check_output([
                    "ffmpeg", "-v", "error", "-nostdin", "-i", str(source),
                    "-frames:v", "1", "-vf", vf, "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-",
                ])
                return np.frombuffer(raw, dtype=np.uint8).reshape(
                    180, 320, 3
                ).astype(np.float32).mean((0, 1))

            converted = reference(
                "zscale=matrixin=470bg:rangein=limited:"
                "primariesin=bt470bg:transferin=bt470bg:"
                "matrix=gbr:range=full:primaries=bt709:transfer=bt709,"
                "format=gbrp,format=rgb24"
            )
            unconverted = reference("format=rgb24")
            self.assertGreater(float(np.abs(converted - unconverted).max()), 5.0)
            self.assertLess(float(np.abs(got - converted).max()), 2.5)

    def test_explicit_hdr_tone_mapping(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for transfer in ("smpte2084", "arib-std-b67"):
                with self.subTest(transfer=transfer):
                    source = tmp_path / f"hdr_{transfer}.mkv"
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error", "-nostdin",
                            "-f", "lavfi", "-i",
                            "testsrc2=size=320x180:rate=25:duration=0.4",
                            "-frames:v", "8", "-an",
                            "-vf", "setsar=1,setparams=color_primaries=bt2020:"
                            f"color_trc={transfer}:colorspace=bt2020nc:range=tv",
                            "-c:v", "mpeg2video", "-q:v", "4",
                            "-pix_fmt", "yuv420p",
                            str(source),
                        ],
                        check=True,
                    )
                    media = probe_media(source)
                    self.assertEqual(media.color_transfer, transfer)
                    self.assertEqual(media.color_primaries, "bt2020")
                    geom = detect_geometry(source, media)
                    layout = build_layout("4x-3x", geom, media, "native")
                    work = tmp_path / f"work_{transfer}"
                    work.mkdir()
                    chunks = frames.ffmpeg_frame_chunks(
                        source, media, geom, layout, work,
                        chunk_frames=1, max_frames=1,
                    )
                    batch = next(chunks)
                    chunks.close()
                    got = batch[0, 0].permute(1, 2, 0).float().mean((0, 1)).numpy()

                    def reference(vf: str):
                        raw = subprocess.check_output([
                            "ffmpeg", "-v", "error", "-nostdin",
                            "-i", str(source), "-frames:v", "1", "-vf", vf,
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
                        ])
                        return np.frombuffer(raw, dtype=np.uint8).reshape(
                            180, 320, 3
                        ).astype(np.float32).mean((0, 1))

                    tonemapped = reference(
                        "format=gbrpf32le,"
                        "zscale=matrixin=gbr:rangein=full:primariesin=bt2020:"
                        f"transferin={transfer}:matrix=gbr:range=full:"
                        "primaries=bt709:transfer=linear:npl=100,"
                        "tonemap=tonemap=hable:desat=0,"
                        "zscale=matrixin=gbr:rangein=full:primariesin=bt709:"
                        "transferin=linear:matrix=gbr:range=full:"
                        "primaries=bt709:transfer=bt709,format=rgb24"
                    )
                    legacy = reference(
                        "format=gbrp,"
                        "zscale=matrixin=gbr:rangein=full:primariesin=bt2020:"
                        f"transferin={transfer}:matrix=gbr:range=full:"
                        "primaries=bt709:transfer=bt709,format=rgb24"
                    )
                    self.assertLess(
                        float(np.abs(got - tonemapped).max()), 2.5
                    )
                    self.assertGreater(
                        float(np.abs(got - legacy).max()), 5.0
                    )

    def test_metadata_preservation_attachments_chapters_forced_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base = self._make_short_source(tmp_path / "input" / "base.mkv", frames=8)
            subtitle = tmp_path / "sub.srt"
            subtitle.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nHello forced\n",
                encoding="utf-8",
            )
            attachment = tmp_path / "attachment.bin"
            attachment.write_bytes(b"\x00\x01attachment bytes\xff\xee")
            chapters = tmp_path / "chapters.xml"
            chapters.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                "<Chapters><EditionEntry>"
                "<ChapterAtom><ChapterTimeStart>00:00:00.000000000"
                "</ChapterTimeStart><ChapterDisplay><ChapterString>Intro"
                "</ChapterString></ChapterDisplay></ChapterAtom>"
                "<ChapterAtom><ChapterTimeStart>00:00:00.200000000"
                "</ChapterTimeStart><ChapterDisplay><ChapterString>End"
                "</ChapterString></ChapterDisplay></ChapterAtom>"
                "</EditionEntry></Chapters>\n",
                encoding="utf-8",
            )
            tags = tmp_path / "tags.xml"
            tags.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                "<Tags><Tag><Targets><TargetTypeValue>50</TargetTypeValue>"
                "</Targets><Simple><Name>TITLE</Name><String>"
                "Métadonnées 映画</String></Simple></Tag></Tags>\n",
                encoding="utf-8",
            )
            source = tmp_path / "input" / "metadata.mkv"
            subprocess.run(
                [
                    "mkvmerge", "-q", "-o", str(source), str(base),
                    "--language", "0:eng", "--forced-display-flag", "0:yes",
                    "--default-track-flag", "0:yes", str(subtitle),
                    "--attachment-name", "attachment.bin",
                    "--attachment-mime-type", "application/octet-stream",
                    "--attach-file", str(attachment),
                    "--chapters", str(chapters),
                    "--global-tags", str(tags),
                ],
                check=True,
            )
            config = self._config(600)
            output = tmp_path / "out" / "metadata.mkv"
            result = pipeline.upscale_mkv(
                source,
                output,
                JobOptions(mode="4x-3x", grain_preset=None, input_pixels="native"),
                checkpoint_dir=tmp_path / "state" / "checkpoints" / "meta",
                work_dir=tmp_path / "state" / "work" / "meta",
                weights_path=config.weights_path,
                grain_dir=config.grain_dir,
                device=config.device,
                chunk_seconds=config.chunk_seconds,
                compile_mode=config.compile_mode,
            )
            self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
            source_doc = self._mkv_json(source)
            self.assertEqual(len(source_doc.get("attachments", [])), 1)
            self.assertTrue(self._attachment_fingerprints(source))
            case = {
                "name": "metadata_smoke",
                "mode": "4x-3x",
                "grain_preset": None,
                "input_pixels": "native",
                "expected": {
                    "width": 960,
                    "height": 540,
                    "fps": "25/1",
                    "frames": 8,
                    "audio": 1,
                    "subtitle": 1,
                    "chapters": len(source_doc.get("chapters", [])),
                    "grain": False,
                },
            }
            self._check_output(
                source, output, case,
                tmp_path / "state" / "checkpoints" / "meta",
                config.grain_dir,
            )

    def test_optimized_vs_eager_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = self._make_short_source(tmp_path / "input" / "short.mkv", frames=8)
            options = JobOptions(
                mode="4x-3x", grain_preset=None, input_pixels="native"
            )
            outputs = {}
            for name, optimized in (("optimized", True), ("eager", False)):
                config = self._config(600)
                out = tmp_path / "out" / f"{name}.mkv"
                result = pipeline.upscale_mkv(
                    source,
                    out,
                    options,
                    checkpoint_dir=tmp_path / "state" / "checkpoints" / name,
                    work_dir=tmp_path / "state" / "work" / name,
                    weights_path=config.weights_path,
                    grain_dir=config.grain_dir,
                    device=config.device,
                    chunk_seconds=config.chunk_seconds,
                    compile_step=optimized,
                    compile_mode="default",
                    cuda_graph=optimized,
                    spynet_compile=optimized,
                    control=JobControl(),
                )
                self.assertEqual(result.outcome, pipeline.RunOutcome.COMPLETED)
                self._check_output(
                    source,
                    out,
                    self._generated_case(source, grain_preset=None),
                    tmp_path / "state" / "checkpoints" / name,
                    config.grain_dir,
                )
                outputs[name] = out
            indices = [0, 3, 7]
            opt_frames = self._decode_gray_frames(
                outputs["optimized"], "", indices, 960, 540
            )
            eager_frames = self._decode_gray_frames(
                outputs["eager"], "", indices, 960, 540
            )
            psnr = min(_psnr(a, b) for a, b in zip(opt_frames, eager_frames))
            ssim = min(_ssim(a, b) for a, b in zip(opt_frames, eager_frames))
            if os.getenv("REALVIFORMER_REPORT_METRICS") == "1":
                print(
                    f"METRIC optimized_vs_eager psnr_db={psnr:.3f} "
                    f"ssim={ssim:.5f}",
                    flush=True,
                )
            self.assertGreaterEqual(psnr, 38.0)
            self.assertGreaterEqual(ssim, 0.98)

    def test_worker_api_pause_resume_and_cancel_real_inference(self):
        from enhancia_realviformer.api import make_server
        from enhancia_realviformer.config import ensure_runtime_dirs
        from enhancia_realviformer.jobs import JobManager

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = dataclasses.replace(
                self._config(0.1),
                input_dir=tmp_path / "input",
                output_dir=tmp_path / "output",
                state_dir=tmp_path / "state",
            )
            config.input_dir.mkdir(parents=True)
            ensure_runtime_dirs(config)
            source = self._make_short_source(
                config.input_dir / "pause.mkv", frames=64
            )
            manager = JobManager(config)
            server = make_server("127.0.0.1", 0, manager)
            base = f"http://127.0.0.1:{server.server_address[1]}"
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.05},
                daemon=True,
            )
            manager.start()
            thread.start()
            try:
                payload = {
                    "input": str(source),
                    "options": {
                        "mode": "4x-3x",
                        "grain_preset": None,
                        "input_pixels": "native",
                    },
                }
                status, created = _http_json(base, "POST", "/jobs", payload)
                self.assertEqual(status, 201)
                job_id = created["id"]
                manifest_path = (
                    config.state_dir / "checkpoints" / job_id / "manifest.json"
                )
                deadline = time.monotonic() + 120.0
                while True:
                    self.assertLess(time.monotonic(), deadline, "job did not start")
                    status, job = _http_json(base, "GET", f"/jobs/{job_id}", timeout=30)
                    self.assertEqual(status, 200)
                    if job["state"] == "running" and manifest_path.is_file():
                        try:
                            data = json.loads(manifest_path.read_text())
                        except json.JSONDecodeError:
                            data = {}
                        if data.get("chunks"):
                            break
                    time.sleep(0.02)
                status, paused = _http_json(
                    base, "POST", f"/jobs/{job_id}/pause", timeout=120
                )
                self.assertEqual(status, 200)
                self.assertEqual(paused["state"], "paused")
                self.assertLess(paused["progress"]["percent"], 100)
                checkpoint_dir = config.state_dir / "checkpoints" / job_id
                self.assertTrue((checkpoint_dir / "manifest.json").is_file())
                output = config.output_dir / "pause - Upscaled.mkv"
                self.assertFalse(output.exists())

                status, resumed = _http_json(
                    base, "POST", f"/jobs/{job_id}/resume", timeout=30
                )
                self.assertEqual(status, 200)
                self.assertEqual(resumed["state"], "running")
                deadline = time.monotonic() + 300.0
                while True:
                    self.assertLess(time.monotonic(), deadline, "job did not finish")
                    status, job = _http_json(base, "GET", f"/jobs/{job_id}", timeout=30)
                    if job["state"] in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.1)
                self.assertEqual(job["state"], "completed", job.get("error"))
                self.assertTrue(output.is_file())
                self.assertFalse(checkpoint_dir.exists())
                self.assertFalse((config.state_dir / "work" / job_id).exists())
                self._check_output(
                    source,
                    output,
                    self._generated_case(source, grain_preset=None, frames=64),
                    config.state_dir / "checkpoints" / job_id,
                    config.grain_dir,
                    expect_checkpoints=False,
                )

                # Cancel a second real-inference job after its first chunk.
                cancel_payload = dict(
                    payload, output=str(config.output_dir / "cancel.mkv")
                )
                status, cancelling = _http_json(
                    base, "POST", "/jobs", cancel_payload
                )
                self.assertEqual(status, 201)
                cancel_id = cancelling["id"]
                cancel_output = config.output_dir / "cancel.mkv"
                cancel_manifest = (
                    config.state_dir / "checkpoints" / cancel_id / "manifest.json"
                )
                deadline = time.monotonic() + 120.0
                while True:
                    self.assertLess(time.monotonic(), deadline, "cancel job did not start")
                    status, job = _http_json(
                        base, "GET", f"/jobs/{cancel_id}", timeout=30
                    )
                    if job["state"] == "running" and cancel_manifest.is_file():
                        try:
                            data = json.loads(cancel_manifest.read_text())
                        except json.JSONDecodeError:
                            data = {}
                        if data.get("chunks"):
                            break
                    time.sleep(0.02)
                status, cancelled = _http_json(
                    base, "POST", f"/jobs/{cancel_id}/cancel", timeout=30
                )
                self.assertEqual(status, 200)
                self.assertEqual(cancelled["state"], "cancelled")
                self.assertFalse(cancel_output.exists())
                self.assertFalse(
                    (config.state_dir / "checkpoints" / cancel_id).exists()
                )
                self.assertFalse((config.state_dir / "work" / cancel_id).exists())
            finally:
                manager.shutdown()
                manager.close()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_worker_api_suspend_releases_slot_and_resumes_real_inference(self):
        from enhancia_realviformer.api import make_server
        from enhancia_realviformer.config import ensure_runtime_dirs
        from enhancia_realviformer.jobs import JobManager

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = dataclasses.replace(
                self._config(0.1),
                input_dir=tmp_path / "input",
                output_dir=tmp_path / "output",
                state_dir=tmp_path / "state",
            )
            config.input_dir.mkdir(parents=True)
            ensure_runtime_dirs(config)
            source = self._make_short_source(
                config.input_dir / "suspend.mkv", frames=64
            )
            manager = JobManager(config)
            server = make_server("127.0.0.1", 0, manager)
            base = f"http://127.0.0.1:{server.server_address[1]}"
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.05},
                daemon=True,
            )
            manager.start()
            thread.start()
            try:
                payload = {
                    "input": str(source),
                    "options": {
                        "mode": "4x-3x",
                        "grain_preset": None,
                        "input_pixels": "native",
                    },
                }
                status, created = _http_json(base, "POST", "/jobs", payload)
                self.assertEqual(status, 201)
                job_id = created["id"]
                checkpoint_dir = config.state_dir / "checkpoints" / job_id
                manifest_path = checkpoint_dir / "manifest.json"
                deadline = time.monotonic() + 120.0
                while True:
                    self.assertLess(time.monotonic(), deadline, "job did not start")
                    status, job = _http_json(base, "GET", f"/jobs/{job_id}", timeout=30)
                    self.assertEqual(status, 200)
                    if job["state"] == "running" and manifest_path.is_file():
                        try:
                            data = json.loads(manifest_path.read_text())
                        except json.JSONDecodeError:
                            data = {}
                        if data.get("chunks"):
                            break
                    time.sleep(0.02)
                before = json.loads(manifest_path.read_text())
                hashes = {
                    entry["file"]: _sha256(checkpoint_dir / entry["file"])
                    for entry in before["chunks"]
                }
                self.assertTrue(hashes)
                status, suspended = _http_json(
                    base, "POST", f"/jobs/{job_id}/suspend", timeout=120
                )
                self.assertEqual(status, 200)
                self.assertEqual(suspended["state"], "suspended")
                self.assertLess(suspended["progress"]["percent"], 100)
                output = config.output_dir / "suspend - Upscaled.mkv"
                self.assertFalse(output.exists())
                self.assertFalse((config.state_dir / "work" / job_id).exists())
                for name, digest in hashes.items():
                    self.assertEqual(_sha256(checkpoint_dir / name), digest)

                # A second job can run while the first is suspended.
                second_payload = dict(
                    payload, output=str(config.output_dir / "second.mkv")
                )
                status, second = _http_json(base, "POST", "/jobs", second_payload)
                self.assertEqual(status, 201)
                second_id = second["id"]
                deadline = time.monotonic() + 300.0
                while True:
                    self.assertLess(time.monotonic(), deadline, "second job did not finish")
                    status, job = _http_json(
                        base, "GET", f"/jobs/{second_id}", timeout=30
                    )
                    if job["state"] in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.05)
                self.assertEqual(job["state"], "completed", job.get("error"))
                self.assertTrue((config.output_dir / "second.mkv").is_file())
                self.assertEqual(
                    manager.get_job(job_id)["state"], "suspended"
                )
                self.assertTrue(manifest_path.is_file())

                status, resumed = _http_json(
                    base, "POST", f"/jobs/{job_id}/resume", timeout=30
                )
                self.assertEqual(status, 200)
                self.assertEqual(resumed["state"], "running")
                reused_checked = False
                deadline = time.monotonic() + 300.0
                while True:
                    self.assertLess(time.monotonic(), deadline, "job did not finish")
                    status, job = _http_json(base, "GET", f"/jobs/{job_id}", timeout=30)
                    if job["state"] == "running" and manifest_path.is_file():
                        current = json.loads(manifest_path.read_text())
                        for name, digest in hashes.items():
                            self.assertEqual(_sha256(checkpoint_dir / name), digest)
                        self.assertTrue(
                            all(
                                any(c["file"] == name for c in current["chunks"])
                                for name in hashes
                            )
                        )
                        reused_checked = True
                    if job["state"] in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.02)
                self.assertTrue(reused_checked)
                self.assertEqual(job["state"], "completed", job.get("error"))
                self.assertTrue(output.is_file())
                self.assertFalse(checkpoint_dir.exists())
                self._check_output(
                    source,
                    output,
                    self._generated_case(source, grain_preset=None, frames=64),
                    checkpoint_dir,
                    config.grain_dir,
                    expect_checkpoints=False,
                )
            finally:
                manager.shutdown()
                manager.close()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_direct_cli_kill9_resume_reuses_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = self._make_short_source(
                tmp_path / "input" / "kill9.mkv", frames=96
            )
            output = tmp_path / "out" / "kill9.mkv"
            work_root = output.parent / f".{output.stem}.realviformer"
            manifest_path = work_root / "checkpoints" / "manifest.json"
            env = os.environ.copy()
            env.update({
                "_ENHANCIA_REALVIFORMER_VENV": "1",
                "PYTHONPATH": str(ROOT),
                "REALVIFORMER_CHUNK_SECONDS": "0.1",
                "REALVIFORMER_CACHE_DIR": str(ROOT / ".cache"),
                "REALVIFORMER_COMPILE_MODE": "default",
            })
            cmd = [
                sys.executable, "-m", "enhancia_realviformer", "upscale",
                str(source), "-o", str(output),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            deadline = time.monotonic() + 180.0
            try:
                while True:
                    self.assertLess(time.monotonic(), deadline, "CLI did not start")
                    if manifest_path.is_file():
                        try:
                            data = json.loads(manifest_path.read_text())
                        except json.JSONDecodeError:
                            data = {}
                        if data.get("chunks"):
                            break
                    self.assertIsNone(proc.poll())
                    time.sleep(0.02)
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=10)
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(output.exists())
            saved = json.loads(manifest_path.read_text())
            self.assertGreaterEqual(len(saved["chunks"]), 1)
            self.assertFalse(saved["source_complete"])
            for chunk in saved["chunks"]:
                self.assertTrue(
                    (work_root / "checkpoints" / chunk["file"]).is_file()
                )

            resumed = subprocess.run(
                cmd, cwd=ROOT, env=env, capture_output=True, text=True,
                timeout=300,
            )
            self.assertEqual(
                resumed.returncode, 0,
                resumed.stderr[-2000:],
            )
            self.assertTrue(output.is_file())
            self.assertFalse(work_root.exists())
            config = self._config(600)
            self._check_output(
                source,
                output,
                self._generated_case(
                    source, grain_preset="Classic35", frames=96
                ),
                work_root / "checkpoints",
                config.grain_dir,
                expect_checkpoints=False,
            )

    def _trigger_control_after_chunk(
        self, control: JobControl, manifest_path: Path,
        existing_chunks: int, action: str,
    ):
        def run():
            deadline = time.monotonic() + 3600
            while time.monotonic() < deadline:
                try:
                    data = json.loads(manifest_path.read_text())
                    if len(data.get("chunks", [])) > existing_chunks:
                        if action == "pause":
                            control.request_pause()
                        else:
                            control.request_shutdown()
                        return
                except Exception:
                    pass
                time.sleep(0.02)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def _make_short_source(self, path: Path, frames: int = 8) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-nostdin",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25",
                "-f", "lavfi", "-i", "sine=frequency=440",
                "-frames:v", str(frames),
                "-vf", "setsar=1",
                "-c:v", "mpeg2video", "-q:v", "4",
                "-c:a", "ac3", "-shortest",
                "-metadata", "title=Short Smoke",
                "-metadata:s:a:0", "language=eng",
                str(path),
            ],
            check=True,
        )
        return path

    def _generated_case(self, source: Path, *, grain_preset, frames: int = 8):
        return {
            "name": "short_smoke",
            "mode": "4x-3x",
            "grain_preset": grain_preset,
            "input_pixels": "native",
            "expected": {
                "width": 960,
                "height": 540,
                "fps": "25/1",
                "frames": frames,
                "audio": 1,
                "subtitle": 0,
                "chapters": 0,
                "grain": grain_preset is not None,
            },
        }

    def test_direct_cli_end_to_end_with_defaults(self):
        import contextlib
        import io

        from enhancia_realviformer import cli

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source = self._make_short_source(tmp_path / "input" / "short.mkv")
            output = tmp_path / "out" / "short - Upscaled.mkv"
            config = self._config(600)
            with mock.patch.object(cli, "Config", return_value=config), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = cli.main(["upscale", str(source), "-o", str(output)])
            self.assertEqual(rc, 0)
            self.assertTrue(output.is_file())
            work_root = output.parent / f".{output.stem}.realviformer"
            self.assertFalse(work_root.exists())
            self._check_output(
                source, output,
                self._generated_case(source, grain_preset="Classic35"),
                work_root / "checkpoints", config.grain_dir,
                expect_checkpoints=False,
            )

    def test_worker_api_end_to_end_publishes_and_cleans_up(self):
        import json as json_mod
        import urllib.error
        import urllib.request

        from enhancia_realviformer.api import make_server
        from enhancia_realviformer.config import ensure_runtime_dirs
        from enhancia_realviformer.jobs import JobManager

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = dataclasses.replace(
                self._config(600),
                input_dir=tmp_path / "input",
                output_dir=tmp_path / "output",
                state_dir=tmp_path / "state",
            )
            config.input_dir.mkdir(parents=True)
            ensure_runtime_dirs(config)
            source = self._make_short_source(config.input_dir / "short.mkv")
            manager = JobManager(config)
            server = make_server("127.0.0.1", 0, manager)
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.05},
                daemon=True,
            )
            manager.start()
            thread.start()
            try:
                payload = {
                    "input": str(source),
                    "options": {
                        "mode": "4x-3x",
                        "grain_preset": None,
                        "input_pixels": "native",
                    },
                }
                req = urllib.request.Request(
                    base + "/jobs",
                    data=json_mod.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    self.assertEqual(resp.status, 201)
                    created = json.loads(resp.read())
                job_id = created["id"]
                job = created
                deadline = time.monotonic() + 300.0
                while job["state"] not in (
                    "completed", "failed", "cancelled"
                ):
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.2)
                    with urllib.request.urlopen(
                        f"{base}/jobs/{job_id}", timeout=30
                    ) as resp:
                        job = json.loads(resp.read())
                self.assertEqual(job["state"], "completed", job.get("error"))
                self.assertEqual(job["parameters"], payload)
                self.assertEqual(job["progress"]["percent"], 100)
                self.assertIsNone(job["error"])
                self.assertIsNotNone(job["started_at"])
                self.assertIsNotNone(job["finished_at"])

                output = config.output_dir / "short - Upscaled.mkv"
                self.assertTrue(output.is_file())
                self.assertFalse(
                    (config.state_dir / "checkpoints" / job_id).exists()
                )
                self.assertFalse(
                    (config.state_dir / "work" / job_id).exists()
                )
                self._check_output(
                    source, output,
                    self._generated_case(source, grain_preset=None),
                    config.state_dir / "checkpoints" / job_id,
                    config.grain_dir,
                    expect_checkpoints=False,
                )
                delete_req = urllib.request.Request(
                    f"{base}/jobs/{job_id}", method="DELETE"
                )
                with urllib.request.urlopen(delete_req, timeout=30) as resp:
                    self.assertEqual(resp.status, 204)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(
                        f"{base}/jobs/{job_id}", timeout=30
                    )
                self.assertEqual(ctx.exception.code, 404)
                self.assertTrue(output.is_file())
            finally:
                manager.shutdown()
                manager.close()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_pause_and_interruption_resume_reuse_completed_chunks(self):
        fixture = self._fixture("pacific_rim_uprising_10s.mkv")
        options = JobOptions(
            mode="4x-2x", grain_preset=None, input_pixels="native"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = self._config(0.2)
            output = tmp_path / "out" / "resume.mkv"
            checkpoint_dir = tmp_path / "state" / "checkpoints" / "resume"
            work_dir = tmp_path / "state" / "work" / "resume"
            manifest_path = checkpoints.manifest_path(checkpoint_dir)

            def run(control):
                return pipeline.upscale_mkv(
                    fixture,
                    output,
                    options,
                    checkpoint_dir=checkpoint_dir,
                    work_dir=work_dir,
                    weights_path=config.weights_path,
                    grain_dir=config.grain_dir,
                    device=config.device,
                    chunk_seconds=config.chunk_seconds,
                    lead_in_frames=config.lead_in_frames,
                    compile_mode=config.compile_mode,
                    control=control,
                )

            # First interruption: cooperative pause at a completed chunk.
            control1 = JobControl()
            trigger = self._trigger_control_after_chunk(
                control1, manifest_path, 0, "pause"
            )
            result1 = run(control1)
            trigger.join(timeout=5)
            self.assertEqual(result1.outcome, pipeline.RunOutcome.STOPPED)
            self.assertGreaterEqual(result1.chunks_total, 1)
            manifest1 = json.loads(manifest_path.read_text())
            chunks1 = manifest1["chunks"]
            self.assertEqual(result1.chunks_total, len(chunks1))
            self.assertLess(len(chunks1), 10)
            hashes1 = {
                entry["file"]: _sha256(checkpoint_dir / entry["file"])
                for entry in chunks1
            }
            self.assertFalse(output.exists())

            # Second interruption: shutdown during a later chunk, after the
            # resumed seek stream has produced at least two new chunks.
            control2 = JobControl()
            trigger2 = self._trigger_control_after_chunk(
                control2, manifest_path, len(chunks1) + 1, "shutdown"
            )
            result2 = run(control2)
            trigger2.join(timeout=5)
            self.assertEqual(result2.outcome, pipeline.RunOutcome.STOPPED)
            manifest2 = json.loads(manifest_path.read_text())
            chunks2 = manifest2["chunks"]
            self.assertEqual(result2.chunks_total, len(chunks2))
            self.assertGreaterEqual(len(chunks2), len(chunks1) + 2)
            self.assertLess(len(chunks2), 16)
            for name, digest in hashes1.items():
                self.assertEqual(_sha256(checkpoint_dir / name), digest)
            self.assertFalse(output.exists())
            self.assertFalse(work_dir.exists())

            # Final run completes and reuses every previously committed chunk.
            result3 = run(JobControl())
            self.assertEqual(result3.outcome, pipeline.RunOutcome.COMPLETED)
            self.assertEqual(result3.chunks_reused, len(chunks2))
            self.assertEqual(result3.frames, 251)
            self.assertTrue(output.is_file())
            fixtures = self.manifest["cases"]
            case = next(
                c for c in fixtures
                if c["fixture"] == "pacific_rim_uprising_10s.mkv"
            )
            case = json.loads(json.dumps(case))
            case["mode"] = "4x-2x"
            case["grain_preset"] = None
            case["input_pixels"] = "native"
            case["expected"].update({
                "width": 2048, "height": 1152, "grain": False,
            })
            self._check_output(
                fixture, output, case, checkpoint_dir, config.grain_dir
            )


if __name__ == "__main__":
    unittest.main()
