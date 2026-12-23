"""Grain preset parsing, selection and resumable chunk table tests."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from enhancia_realviformer import grain


class GrainTests(unittest.TestCase):
    def test_all_bundled_presets_exist_and_have_infinite_final_segment(self):
        self.assertEqual(grain.DEFAULT_GRAIN_PRESET, "Classic35")
        self.assertEqual(grain.grain_preset_path("Classic35").name,
                         "Classic35_FJ_8543_VD.txt")
        for name, filename in grain.GRAIN_PRESETS.items():
            with self.subTest(name=name):
                path = grain.grain_preset_path(name)
                self.assertEqual(path.name, filename)
                self.assertTrue(path.is_file(), path)
                segments = grain.parse_film_grain_table(path)
                self.assertGreater(len(segments), 0)
                last = segments[-1]
                self.assertGreaterEqual(int(last["end"]), 10**15)
                for tag in ("p", "sY", "sCb", "sCr", "cY", "cCb", "cCr"):
                    self.assertIn(tag, last["lines"])

    def test_parse_grain_preset_case_insensitive_and_none(self):
        self.assertEqual(grain.parse_grain_preset("classic35"), "Classic35")
        self.assertEqual(grain.parse_grain_preset("CLASSIC35-1"), "Classic35-1")
        self.assertEqual(grain.parse_grain_preset("super8"), "Super8")
        for disabled in (None, "None", "NONE", "none", "off", ""):
            self.assertIsNone(grain.parse_grain_preset(disabled))
        with self.assertRaises(ValueError):
            grain.parse_grain_preset("UnknownPreset")
        with self.assertRaises(ValueError):
            grain.parse_grain_preset(123)

    def test_chunk_table_seed_progression(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_segments = grain.parse_film_grain_table(
                grain.grain_preset_path("Classic35")
            )
            base = int(source_segments[0]["seed"]) & 0xFFFF
            if base == 0:
                base = 10956
            p0 = tmp_path / "chunk0.tbl"
            seed0 = grain.write_chunk_grain_table("Classic35", 0, p0)
            self.assertEqual(seed0, base)
            text0 = p0.read_text()
            self.assertTrue(text0.startswith("filmgrn1\n"))
            self.assertIn(f"E 0 9223372036854775807 1 {seed0} 1", text0)
            parsed0 = grain.parse_film_grain_table(p0)
            self.assertEqual(len(parsed0), 1)
            self.assertEqual(parsed0[0]["seed"], seed0)
            self.assertEqual(int(parsed0[0]["end"]), 9223372036854775807)

            p5 = tmp_path / "chunk5.tbl"
            seed5 = grain.write_chunk_grain_table("Classic35", 5, p5)
            expected = seed0
            for _ in range(5):
                expected = (expected + 3381) & 0xFFFF
                if expected == 0:
                    expected = (expected + 7391) & 0xFFFF
            self.assertEqual(seed5, expected)
            self.assertNotEqual(seed0, seed5)

    def test_invalid_grain_tables_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.txt"
            path.write_text("not-a-table\n")
            with self.assertRaises(RuntimeError):
                grain.parse_film_grain_table(path)
            path.write_text("filmgrn1\n")
            with self.assertRaises(RuntimeError):
                grain.parse_film_grain_table(path)
            path.write_text("filmgrn1\nE 0 10 1 5 1\n  p 1 1 1\n")
            with self.assertRaises(RuntimeError):
                grain.write_chunk_grain_table(
                    "Classic35", 0, Path(tmp) / "out.tbl", Path(tmp)
                )
            presets = Path(tmp) / "presets"
            presets.mkdir()
            (presets / "Classic35_FJ_8543_VD.txt").write_text(
                "filmgrn1\nE 0 9223372036854775807 1 5 1\n  p 1 1 1\n"
            )
            with self.assertRaises(RuntimeError):
                grain.write_chunk_grain_table(
                    "Classic35", 0, Path(tmp) / "out2.tbl", presets
                )
            with self.assertRaises(ValueError):
                grain.grain_preset_path("Nope")

    def test_digest_matches_file_sha256(self):
        path = grain.grain_preset_path("Classic35")
        expected = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(grain.grain_table_digest("Classic35"), expected)


if __name__ == "__main__":
    unittest.main()
