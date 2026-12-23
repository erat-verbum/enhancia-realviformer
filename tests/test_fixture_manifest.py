"""Validate the pinned regression fixture manifest and fetch helper (offline)."""
from __future__ import annotations

import contextlib
import functools
import hashlib
import http.server
import io
import json
import tempfile
import threading
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

from enhancia_realviformer.grain import GRAIN_PRESETS, parse_grain_preset
from enhancia_realviformer.media import INPUT_PIXELS, MODE_SCALE
from scripts import fetch_fixtures

MANIFEST = Path(__file__).resolve().parent / "fixtures" / "manifest.json"


class FixtureManifestTests(unittest.TestCase):
    def test_manifest_schema_checksums_and_cases(self):
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        release_tag = data["release_tag"]
        self.assertIsInstance(release_tag, str)
        self.assertRegex(release_tag, r"^[A-Za-z0-9._-]+$")
        self.assertNotIn(release_tag.lower(), {"latest", "main", "master"})
        self.assertRegex(
            data["base_url"],
            r"^https://github\.com/[^/]+/[^/]+/releases/download/[^/]+$",
        )
        self.assertTrue(data["base_url"].endswith("/" + release_tag))
        self.assertTrue(data["assets"])
        for name, meta in data["assets"].items():
            with self.subTest(asset=name):
                self.assertIsInstance(name, str)
                self.assertTrue(name.endswith(".mkv"))
                self.assertIsInstance(meta["size"], int)
                self.assertGreater(meta["size"], 0)
                self.assertIsInstance(meta["sha256"], str)
                self.assertRegex(meta["sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(data["cases"])
        seen = set()
        for case in data["cases"]:
            with self.subTest(case=case.get("name")):
                self.assertIsInstance(case["name"], str)
                self.assertTrue(case["name"])
                self.assertNotIn(case["name"], seen)
                seen.add(case["name"])
                self.assertIn(case["fixture"], data["assets"])
                self.assertIn(case["mode"], MODE_SCALE)
                self.assertIn(case["input_pixels"], INPUT_PIXELS)
                self.assertIn(
                    parse_grain_preset(case["grain_preset"]),
                    {None, *GRAIN_PRESETS},
                )
                if "chunk_seconds" in case:
                    self.assertGreater(float(case["chunk_seconds"]), 0)
                if "min_chunks" in case:
                    self.assertGreater(int(case["min_chunks"]), 1)
                    self.assertGreater(float(case.get("chunk_seconds", 600)), 0)
                expected = case["expected"]
                for key in ("width", "height", "frames"):
                    self.assertIsInstance(expected[key], int)
                    self.assertGreater(expected[key], 0)
                self.assertEqual(expected["width"] % 2, 0)
                self.assertEqual(expected["height"] % 2, 0)
                self.assertRegex(expected["fps"], r"^\d+/\d+$")
                self.assertGreater(Fraction(expected["fps"]), 0)
                for key in ("audio", "subtitle", "chapters"):
                    self.assertIsInstance(expected[key], int)
                    self.assertGreaterEqual(expected[key], 0)
                self.assertIsInstance(expected["grain"], bool)
                self.assertEqual(expected["grain"], case["grain_preset"] is not None)
                quality = case["quality"]
                self.assertGreater(quality["min_psnr_db"], 0)
                self.assertGreater(quality["min_ssim"], 0)
                self.assertLessEqual(quality["min_ssim"], 1)


class FetchFixturesTests(unittest.TestCase):
    def test_fetch_verifies_reuses_and_cleans_up_partial_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "source"
            source_dir.mkdir()
            payload = b"pinned fixture bytes"
            (source_dir / "clip.mkv").write_bytes(payload)
            expected = {
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            dest = root / "dest"
            self.assertFalse(
                fetch_fixtures.verify_file(dest / "clip.mkv", expected)
            )
            with contextlib.redirect_stdout(io.StringIO()):
                path = fetch_fixtures.fetch_asset(
                    "clip.mkv", expected, dest, source_dir.as_uri()
                )
            self.assertEqual(path, dest / "clip.mkv")
            self.assertEqual(path.read_bytes(), payload)

            # Already-valid files are reused without any network/url open.
            with mock.patch.object(
                fetch_fixtures.urllib.request,
                "urlopen",
                side_effect=AssertionError("unexpected download"),
            ), contextlib.redirect_stdout(io.StringIO()):
                reused = fetch_fixtures.fetch_asset(
                    "clip.mkv", expected, dest, source_dir.as_uri()
                )
            self.assertEqual(reused, path)

            # Size mismatch is rejected before hashing.
            wrong_size = dict(expected, size=len(payload) + 1)
            self.assertFalse(fetch_fixtures.verify_file(path, wrong_size))

            # Checksum mismatch rejects the download and removes the temp file.
            bad_dir = root / "bad"
            wrong_hash = dict(expected, sha256="0" * 64)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    fetch_fixtures.fetch_asset(
                        "clip.mkv", wrong_hash, bad_dir, source_dir.as_uri()
                    )
            self.assertEqual(list(bad_dir.iterdir()), [])

    def test_fetch_over_local_http_and_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            served = root / "served"
            served.mkdir()
            payload = b"http fixture payload"
            (served / "clip.mkv").write_bytes(payload)
            expected = {
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            handler = functools.partial(
                http.server.SimpleHTTPRequestHandler, directory=str(served)
            )
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{server.server_address[1]}"
                dest = root / "dest"
                with contextlib.redirect_stdout(io.StringIO()):
                    path = fetch_fixtures.fetch_asset(
                        "clip.mkv", expected, dest, base_url
                    )
                self.assertEqual(path.read_bytes(), payload)
                wrong = dict(expected, sha256="f" * 64)
                bad_dest = root / "bad"
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        fetch_fixtures.fetch_asset(
                            "clip.mkv", wrong, bad_dest, base_url
                        )
                self.assertEqual(list(bad_dest.iterdir()), [])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_main_check_and_unknown_asset_are_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {
                "release_tag": "fixtures-v1",
                "base_url": (
                    "https://github.com/example/enhancia-realviformer/"
                    "releases/download/fixtures-v1"
                ),
                "assets": {
                    "clip.mkv": {"size": 1, "sha256": "0" * 64},
                },
                "cases": [],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            dest = root / "dest"
            dest.mkdir()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    fetch_fixtures.main([
                        "--manifest", str(manifest_path),
                        "--dest", str(dest),
                        "--check",
                    ]),
                    1,
                )
                self.assertEqual(
                    fetch_fixtures.main([
                        "--manifest", str(manifest_path),
                        "--dest", str(dest),
                        "--asset", "missing.mkv",
                    ]),
                    2,
                )


if __name__ == "__main__":
    unittest.main()
