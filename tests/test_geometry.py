"""Geometry, layout and filter construction tests (pure, no GPU/media decode)."""
from __future__ import annotations

import unittest
from fractions import Fraction
from unittest import mock

from enhancia_realviformer import media as media_mod
from enhancia_realviformer.media import (
    build_layout,
    decode_filter,
    geometry_from_luma,
    map_display_span_to_storage,
    needs_deinterlace,
    parse_fraction,
    source_color_tone_map,
)
from tests.support import make_media


class GeometryTests(unittest.TestCase):
    def test_parse_fraction(self):
        from fractions import Fraction

        self.assertEqual(parse_fraction("64:45"), Fraction(64, 45))
        self.assertEqual(parse_fraction("30000/1001"), Fraction(30000, 1001))
        self.assertIsNone(parse_fraction("N/A"))
        self.assertIsNone(parse_fraction("0/0"))
        self.assertIsNone(parse_fraction("0:1"))
        self.assertIsNone(parse_fraction("garbage"))

    def test_geometry_detects_static_bars(self):
        rows = [0.0] * 100 + [1.0] * 880 + [0.0] * 100
        cols = [0.0] * 200 + [1.0] * 1520 + [0.0] * 200
        geom = geometry_from_luma(rows, cols, 1920, 1080)
        self.assertEqual((geom.crop_x, geom.crop_y), (200, 100))
        self.assertEqual((geom.crop_w, geom.crop_h), (1520, 880))
        self.assertAlmostEqual(geom.active_aspect, 1520 / 880)
        self.assertIn("bars left/right/top/bottom=200/200/100/100", geom.note)

    def test_geometry_without_samples_uses_full_frame(self):
        geom = geometry_from_luma([], [], 1024, 576)
        self.assertEqual((geom.crop_x, geom.crop_y, geom.crop_w, geom.crop_h),
                         (0, 0, 1024, 576))
        self.assertEqual(geom.note, "no-sample/full frame")
        dim = geometry_from_luma([0.1] * 576, [0.1] * 1024, 1024, 576)
        self.assertEqual((dim.crop_w, dim.crop_h), (1024, 576))

    def test_geometry_threshold_is_exclusive(self):
        rows = [0.5] * 10
        cols = [0.5] * 10
        geom = geometry_from_luma(rows, cols, 10, 10)
        self.assertEqual(geom.crop_w, 10)

    def test_map_display_span_to_storage(self):
        self.assertEqual(map_display_span_to_storage(0, 1024, 720, 1024), (0, 720))
        self.assertEqual(map_display_span_to_storage(0, 512, 720, 1024), (0, 360))
        start, size = map_display_span_to_storage(200, 600, 720, 1024)
        self.assertEqual((start, size), (141, 421))
        self.assertEqual(map_display_span_to_storage(0, 512, 512, 512), (0, 512))

    def test_anamorphic_native_and_square_layout(self):
        media = make_media()
        geom = geometry_from_luma([], [], 1024, 576)
        native = build_layout("4x-3x", geom, media, "native")
        self.assertTrue(native.decode_native)
        self.assertEqual((native.input_w, native.input_h), (720, 576))
        self.assertEqual((native.pad_w, native.pad_h), (0, 0))
        self.assertEqual((native.model_out_w, native.model_out_h), (2880, 2304))
        self.assertEqual((native.output_w, native.output_h), (3072, 1728))
        self.assertEqual((native.active_w, native.active_h), (3072, 1728))
        self.assertEqual((native.decode_crop_x, native.decode_crop_y,
                          native.decode_crop_w, native.decode_crop_h),
                         (0, 0, 720, 576))
        self.assertTrue(native.vf_chain.startswith(
            "scale=3072:1728:flags=lanczos,zscale=matrixin=gbr:matrix=709"
        ))

        square = build_layout("4x-3x", geom, media, "square")
        self.assertFalse(square.decode_native)
        self.assertEqual((square.input_w, square.input_h), (1024, 576))
        self.assertEqual((square.model_out_w, square.model_out_h), (4096, 2304))
        self.assertEqual((square.output_w, square.output_h), (3072, 1728))
        self.assertTrue(square.vf_chain.startswith(
            "scale=3072:1728:flags=lanczos,zscale"
        ))

    def test_all_modes_scale_display_canvas(self):
        media = make_media(width=640, height=480, sar=None, disp_width=640,
                           disp_height=480)
        geom = geometry_from_luma([], [], 640, 480)
        expected = {
            "4x": (2560, 1920),
            "4x-2x": (1280, 960),
            "4x-3x": (1920, 1440),
        }
        for mode, dims in expected.items():
            with self.subTest(mode=mode):
                layout = build_layout(mode, geom, media, "native")
                self.assertEqual((layout.output_w, layout.output_h), dims)
                self.assertEqual((layout.input_w, layout.input_h), (640, 480))
                self.assertEqual((layout.model_out_w, layout.model_out_h), (2560, 1920))
                if dims == (2560, 1920):
                    self.assertTrue(layout.vf_chain.startswith("zscale="))
                else:
                    self.assertIn(f"scale={dims[0]}:{dims[1]}:flags=lanczos", layout.vf_chain)

    def test_letterbox_and_pillarbox_padding(self):
        media = make_media(width=1024, height=576, sar=None, disp_width=1024,
                           disp_height=576)
        letter = geometry_from_luma(
            [0.0] * 64 + [1.0] * 448 + [0.0] * 64,
            [1.0] * 1024,
            1024,
            576,
        )
        layout = build_layout("4x-3x", letter, media, "square")
        self.assertEqual((layout.active_w, layout.active_h), (3072, 1344))
        self.assertEqual((layout.output_w, layout.output_h), (3072, 1728))
        self.assertEqual((layout.pad_x, layout.pad_y), (0, 192))
        self.assertIn("scale=3072:1344:flags=lanczos", layout.vf_chain)
        self.assertIn("pad=3072:1728:0:192:color=black", layout.vf_chain)

        pillar = geometry_from_luma(
            [1.0] * 576,
            [0.0] * 100 + [1.0] * 800 + [0.0] * 124,
            1024,
            576,
        )
        layout = build_layout("4x-3x", pillar, media, "square")
        self.assertEqual((layout.pad_x, layout.pad_y), (300, 0))
        self.assertEqual((layout.active_w, layout.active_h), (2400, 1728))
        self.assertIn("pad=3072:1728:300:0:color=black", layout.vf_chain)

    def test_reflect_padding_for_odd_active_raster(self):
        media = make_media(width=514, height=290, sar=None, disp_width=514,
                           disp_height=290)
        geom = geometry_from_luma(
            [0.0] + [1.0] * 289, [0.0] + [1.0] * 513, 514, 290
        )
        layout = build_layout("4x-3x", geom, media, "square")
        self.assertEqual((layout.input_w, layout.input_h), (513, 289))
        self.assertEqual((layout.pad_w, layout.pad_h), (3, 3))
        self.assertEqual((layout.model_w, layout.model_h), (516, 292))
        self.assertEqual((layout.model_out_w, layout.model_out_h), (2052, 1156))
        self.assertEqual((layout.output_w, layout.output_h), (1542, 870))

    def test_layout_rejects_invalid_inputs(self):
        media = make_media()
        geom = geometry_from_luma([], [], 1024, 576)
        with self.assertRaises(ValueError):
            build_layout("2x", geom, media, "native")
        with self.assertRaises(ValueError):
            build_layout("4x", geom, media, "anime")
        bad = geom.__class__(1024, 576, 0, 0, 0, 0, 1.0, "bad")
        with self.assertRaises(RuntimeError):
            build_layout("4x", bad, media, "native")
        odd = geometry_from_luma([], [], 513, 577)
        with self.assertRaises(RuntimeError):
            build_layout("4x-3x", odd, None, "square")

    def test_deinterlace_detection(self):
        for order in ("tt", "bb", "tb", "bt", "interlaced", "Interlaced"):
            self.assertTrue(needs_deinterlace(make_media(field_order=order)), order)
        for order in ("progressive", "", "unknown"):
            self.assertFalse(needs_deinterlace(make_media(field_order=order)), order)

    def test_probe_uses_duration_tag_without_subtracting_start(self):
        stream = {
            "codec_type": "video",
            "codec_name": "mpeg2video",
            "width": 720,
            "height": 480,
            "sample_aspect_ratio": "853:720",
            "avg_frame_rate": "30000/1001",
            "r_frame_rate": "30000/1001",
            "start_time": "0.084000",
            "nb_read_packets": "240",
            "color_range": "tv",
            "color_space": "smpte170m",
            "color_transfer": "smpte170m",
            "color_primaries": "smpte170m",
            "tags": {"DURATION": "00:00:10.010000000"},
        }
        data = {
            "streams": [stream],
            "format": {"duration": "10.090000", "size": "1000"},
        }
        with mock.patch.object(media_mod, "probe_json", return_value=data):
            probed = media_mod.probe_media(self._dummy_path())
        # DURATION is already the content span: 240 packets / 10.010s = 24000/1001.
        self.assertEqual(probed.fps, Fraction(24000, 1001))
        self.assertAlmostEqual(probed.video_duration, 10.01)
        self.assertEqual((probed.disp_width, probed.disp_height), (854, 480))
        self.assertEqual(probed.color_space, "smpte170m")
        self.assertEqual(probed.color_transfer, "smpte170m")
        self.assertEqual(probed.color_primaries, "smpte170m")

    @staticmethod
    def _dummy_path():
        from pathlib import Path

        return Path("dummy.mkv")

    def test_probe_media_rejects_missing_or_multiple_video_streams(self):
        path = self._dummy_path()
        with mock.patch.object(
            media_mod, "probe_json", return_value={"streams": [], "format": {}}
        ):
            with self.assertRaises(RuntimeError) as ctx:
                media_mod.probe_media(path)
        self.assertIn("No video stream", str(ctx.exception))

        video = {
            "codec_type": "video", "codec_name": "mpeg2video",
            "width": 720, "height": 576, "nb_read_packets": "25",
        }
        data = {
            "streams": [video, dict(video)],
            "format": {"duration": "1.0", "size": "1000"},
        }
        with mock.patch.object(media_mod, "probe_json", return_value=data):
            with self.assertRaises(RuntimeError) as ctx:
                media_mod.probe_media(path)
        self.assertIn("Expected one video stream", str(ctx.exception))

    def test_decode_filter_paths(self):
        media = make_media(field_order="tt")
        geom = geometry_from_luma(
            [0.0] * 64 + [1.0] * 448 + [0.0] * 64, [1.0] * 1024, 1024, 576
        )
        native = build_layout("4x-3x", geom, media, "native")
        vf = decode_filter(media, geom, native, start_frame=100, max_frames=50)
        self.assertIn("fps=25/1", vf)
        self.assertIn("bwdif=mode=send_frame:parity=auto:deint=all", vf)
        self.assertIn("trim=start_frame=100:end_frame=150,setpts=PTS-STARTPTS", vf)
        self.assertIn("format=rgb24,crop=720:448:0:64", vf)

        progressive = make_media(field_order="progressive")
        square = build_layout("4x-2x", geom, progressive, "square")
        vf2 = decode_filter(progressive, geom, square)
        self.assertNotIn("bwdif", vf2)
        self.assertIn("scale=1024:576:flags=bicubic,format=rgb24,crop=1024:448:0:64", vf2)

    def test_decode_filter_converts_explicit_non_bt709_color_to_bt709(self):
        geom = geometry_from_luma([], [], 1024, 576)
        tagged = make_media(
            color_space="bt470bg",
            color_transfer="bt470bg",
            color_primaries="bt470bg",
        )
        native = build_layout("4x-3x", geom, tagged, "native")
        vf = decode_filter(tagged, geom, native)
        self.assertTrue(vf.endswith(
            "crop=720:576:0:0,format=gbrp,"
            "zscale=matrixin=gbr:rangein=full:"
            "primariesin=bt470bg:transferin=bt470bg:"
            "matrix=gbr:range=full:primaries=bt709:transfer=bt709,"
            "format=rgb24"
        ))
        square = build_layout("4x-3x", geom, tagged, "square")
        vf_square = decode_filter(tagged, geom, square)
        self.assertTrue(vf_square.endswith(
            "scale=1024:576:flags=bicubic,format=rgb24,"
            "crop=1024:576:0:0,format=gbrp,"
            "zscale=matrixin=gbr:rangein=full:"
            "primariesin=bt470bg:transferin=bt470bg:"
            "matrix=gbr:range=full:primaries=bt709:transfer=bt709,"
            "format=rgb24"
        ))

        ntsc = make_media(
            color_transfer="smpte170m",
            color_primaries="smpte170m",
        )
        vf_ntsc = decode_filter(ntsc, geom, build_layout("4x-3x", geom, ntsc, "native"))
        self.assertIn(
            "primariesin=smpte170m:transferin=smpte170m:"
            "matrix=gbr:range=full:primaries=bt709:transfer=bt709",
            vf_ntsc,
        )

    def test_decode_filter_tone_maps_hdr_to_sdr_bt709(self):
        geom = geometry_from_luma([], [], 1024, 576)
        for transfer in ("smpte2084", "arib-std-b67"):
            with self.subTest(transfer=transfer):
                hdr = make_media(
                    color_space="bt2020nc",
                    color_transfer=transfer,
                    color_primaries="bt2020",
                )
                self.assertEqual(source_color_tone_map(hdr), "hable")
                layout = build_layout("4x-3x", geom, hdr, "native")
                vf = decode_filter(hdr, geom, layout)
                self.assertTrue(vf.endswith(
                    "crop=720:576:0:0,format=gbrpf32le,"
                    "zscale=matrixin=gbr:rangein=full:"
                    "primariesin=bt2020:"
                    f"transferin={transfer}:"
                    "matrix=gbr:range=full:primaries=bt709:"
                    "transfer=linear:npl=100,"
                    "tonemap=tonemap=hable:desat=0,"
                    "zscale=matrixin=gbr:rangein=full:"
                    "primariesin=bt709:transferin=linear:"
                    "matrix=gbr:range=full:primaries=bt709:transfer=bt709,"
                    "format=rgb24"
                ))
        sdr = make_media()
        self.assertIsNone(source_color_tone_map(sdr))
        tagged = make_media(
            color_transfer="bt470bg", color_primaries="bt470bg"
        )
        self.assertIsNone(source_color_tone_map(tagged))

    def test_decode_filter_leaves_bt709_and_unknown_color_tags_unchanged(self):
        geom = geometry_from_luma([], [], 1024, 576)
        cases = [
            {"color_transfer": "bt709", "color_primaries": "bt709"},
            {"color_transfer": "unknown", "color_primaries": "bt470bg"},
            {"color_transfer": "bt470bg", "color_primaries": ""},
            {"color_transfer": "", "color_primaries": "unknown"},
            {"color_transfer": "smpte428", "color_primaries": "smpte428"},
            {"color_transfer": "bt1361e", "color_primaries": "bt709"},
            {"color_transfer": "bt470bg", "color_primaries": "reserved"},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                media = make_media(**overrides)
                layout = build_layout("4x-3x", geom, media, "native")
                vf = decode_filter(media, geom, layout)
                self.assertNotIn("zscale", vf)
                self.assertNotIn("gbrp", vf)


if __name__ == "__main__":
    unittest.main()
