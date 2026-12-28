"""Submission validation and default option tests."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from enhancia_realviformer.errors import ValidationError
from enhancia_realviformer.jobspec import JobOptions, resolve_submission, validate_options
from tests.support import make_config, make_mkv


class JobspecTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.mkv = make_mkv(self.config)
        self.output_dir = Path(self.config.output_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_defaults_and_parameter_passthrough(self):
        params = {"input": str(self.mkv)}
        resolved = resolve_submission(params, self.config)
        self.assertEqual(
            resolved.options,
            JobOptions(mode="4x-3x", grain_preset="Classic35", input_pixels="native"),
        )
        self.assertEqual(
            resolved.output_path,
            (self.output_dir / "movie - Upscaled.mkv").resolve(),
        )
        self.assertIs(resolved.parameters, params)
        self.assertEqual(resolved.parameters, {"input": str(self.mkv)})

    def test_explicit_options_and_case_insensitive_grain(self):
        resolved = resolve_submission(
            {
                "input": str(self.mkv),
                "output": str(self.output_dir / "custom.mkv"),
                "options": {
                    "mode": "4x-2x",
                    "grain_preset": "modern35-1",
                    "input_pixels": "square",
                },
            },
            self.config,
        )
        self.assertEqual(
            resolved.options,
            JobOptions(mode="4x-2x", grain_preset="Modern35-1", input_pixels="square"),
        )
        self.assertEqual(
            resolved.output_path, (self.output_dir / "custom.mkv").resolve()
        )
        disabled = resolve_submission(
            {"input": str(self.mkv), "options": {"grain_preset": None}},
            self.config,
        )
        self.assertIsNone(disabled.options.grain_preset)
        disabled2 = resolve_submission(
            {"input": str(self.mkv), "options": {"grain_preset": "None"}},
            self.config,
        )
        self.assertIsNone(disabled2.options.grain_preset)
        nested_dir = self.output_dir / "pipeline" / "outputs"
        nested_dir.mkdir(parents=True)
        nested = resolve_submission(
            {
                "input": str(self.mkv),
                "output": str(nested_dir / "nested.mkv"),
            },
            self.config,
        )
        self.assertEqual(
            nested.output_path, (nested_dir / "nested.mkv").resolve()
        )

    def test_input_validation(self):
        cases = [None, [], {}, {"input": ""}, {"input": "relative.mkv"},
                 {"input": str(self.mkv), "extra": 1},
                 {"input": str(self.root / "missing.mkv")},
                 {"input": str(self.config.output_dir / "x.mkv")}]
        for params in cases:
            with self.subTest(params=params):
                with self.assertRaises(ValidationError):
                    resolve_submission(params, self.config)
        not_mkv = make_mkv(self.config, "movie.avi")
        with self.assertRaises(ValidationError):
            resolve_submission({"input": str(not_mkv)}, self.config)
        directory = Path(self.config.input_dir) / "dir.mkv"
        directory.mkdir()
        with self.assertRaises(ValidationError):
            resolve_submission({"input": str(directory)}, self.config)

    def test_output_validation_and_never_overwrite(self):
        existing = self.output_dir / "exists.mkv"
        existing.write_bytes(b"x")
        invalid_outputs = [
            "relative.mkv",
            str(self.config.input_dir / "out.mkv"),
            str(self.output_dir),
            str(self.output_dir / "out.mp4"),
            str(existing),
        ]
        for output in invalid_outputs:
            with self.subTest(output=output):
                with self.assertRaises(ValidationError):
                    resolve_submission(
                        {"input": str(self.mkv), "output": output}, self.config
                    )
        symlink = self.output_dir / "link.mkv"
        symlink.symlink_to(existing)
        with self.assertRaises(ValidationError):
            resolve_submission(
                {"input": str(self.mkv), "output": str(symlink)}, self.config
            )
        broken = self.output_dir / "broken.mkv"
        broken.symlink_to(self.output_dir / "missing.mkv")
        for check_existing in (True, False):
            with self.subTest(broken_symlink=check_existing):
                with self.assertRaises(ValidationError):
                    resolve_submission(
                        {"input": str(self.mkv), "output": str(broken)},
                        self.config,
                        check_existing=check_existing,
                    )
        alias = Path(self.config.input_dir) / "alias.mkv"
        alias.symlink_to(self.mkv)
        resolved_alias = resolve_submission({"input": str(alias)}, self.config)
        self.assertEqual(
            resolved_alias.output_path,
            (self.output_dir / "alias - Upscaled.mkv").resolve(),
        )
        for bad in ("/input/a\x00b.mkv", "/output/a\x00b.mkv"):
            with self.subTest(nul_path=bad):
                with self.assertRaises(ValidationError):
                    resolve_submission(
                        {"input": str(self.mkv), "output": bad}, self.config
                    )
        # check_existing=False lets the worker adapter resolve its saved job.
        resolved = resolve_submission(
            {"input": str(self.mkv), "output": str(existing)},
            self.config,
            check_existing=False,
        )
        self.assertEqual(resolved.output_path, existing.resolve())

    def test_option_validation(self):
        self.assertEqual(validate_options(None), JobOptions())
        self.assertEqual(validate_options({}), JobOptions())
        invalid = [
            [], "x", 1,
            {"unknown": True},
            {"mode": "2x"}, {"mode": None}, {"mode": 4},
            {"grain_preset": "bogus"}, {"grain_preset": 1},
            {"input_pixels": "anime"}, {"input_pixels": None},
        ]
        for options in invalid:
            with self.subTest(options=options):
                with self.assertRaises(ValidationError):
                    validate_options(options)


if __name__ == "__main__":
    unittest.main()
