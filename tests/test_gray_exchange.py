"""Tests for the legacy eight-bit grey PNG exchange and return review."""

import unittest
from io import BytesIO

import numpy as np
from PIL import Image

from pocketfolio.frame import Frame, Scene
from pocketfolio.gray_exchange import (
    GRAY_LEVELS,
    choose_sentinel,
    decode_gray_png,
    encode_gray_png,
    gray_handoff,
    luma_gray,
    return_review,
)
from pocketfolio.values import InputError

def make_frame(rgb, valid, name="grey exchange test"):
    meta = Scene.read({
        "name": name, "orientation": "upright", "light_mode": "reflected",
        "specimen_kind": "liner-reference", "specimen_part": "whole-specimen",
        "mm_per_pixel": 0.025,
    })
    return Frame(np.asarray(rgb, dtype=np.uint8), np.asarray(valid, dtype=bool), meta)


class GreyRuleTests(unittest.TestCase):
    def test_luma_matches_explicit_rounded_srgb_luma(self):
        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 256, size=(37, 51, 3), dtype=np.uint8)
        # The documented rule uses the same summation order on both sides so
        # the deterministic half-tie behaviour is what is being tested.
        expected = np.rint(np.einsum("...k,k->...", rgb.astype(np.float64), (0.299, 0.587, 0.114))).astype(np.uint8)
        self.assertTrue(np.array_equal(luma_gray(rgb), expected))
        # Spot-check an ordinary value against a hand calculation.
        self.assertEqual(int(luma_gray(np.array([[[10, 20, 30]]], dtype=np.uint8))[0, 0]),
                         int(round(0.299 * 10 + 0.587 * 20 + 0.114 * 30)))

    def test_half_tie_rounds_to_even_code(self):
        # 0.299*0 + 0.587*255 + 0.114*0 = 149.685 (not a tie); construct an
        # exact half-tie case and verify banker's rounding.
        rgb = np.zeros((1, 1, 3), dtype=np.uint8)
        # Search a colour whose weighted sum has an exact .5 fractional part.
        found = None
        for r in range(256):
            for g in range(256):
                for b in range(256):
                    value = 0.299 * r + 0.587 * g + 0.114 * b
                    if abs(value - round(value) - 0.5) < 1e-9 or abs(value - round(value) + 0.5) < 1e-9:
                        found = (r, g, b, int(round(value)))
                        break
                if found:
                    break
            if found:
                break
        if found is None:
            self.skipTest("No exact half-tie integer RGB triple exists for these weights.")
        r, g, b, even = found
        rgb[0, 0] = (r, g, b)
        self.assertEqual(int(luma_gray(rgb)[0, 0]), even)
        self.assertEqual(even % 2, 0)

    def test_sentinel_is_least_used_code_lowest_on_tie(self):
        gray = np.array([[0, 0, 1, 1, 2]], dtype=np.uint8)
        valid = np.ones(gray.shape, dtype=bool)
        # Codes 3..255 are unused; the lowest unused code is 3.
        self.assertEqual(choose_sentinel(gray, valid), 3)


class HandoffTests(unittest.TestCase):
    def _frame_with_gap(self):
        rgb = np.zeros((4, 5, 3), dtype=np.uint8)
        rgb[..., 0] = np.arange(20).reshape(4, 5) * 12
        rgb[..., 1] = 100
        rgb[..., 2] = 40
        valid = np.ones((4, 5), dtype=bool)
        valid[0, 0] = False
        valid[3, 4] = False
        return make_frame(rgb, valid)

    def test_handoff_png_is_single_channel_original_size(self):
        frame = self._frame_with_gap()
        report, arrays = gray_handoff(frame, {})
        png = encode_gray_png(arrays["main"])
        with Image.open(BytesIO(png)) as opened:
            self.assertEqual(opened.mode, "L")
            self.assertEqual(opened.size, (5, 4))
            self.assertEqual(opened.format, "PNG")
            decoded = np.array(opened)
        self.assertEqual(decoded.dtype, np.uint8)
        self.assertEqual(decoded.shape, frame.shape)
        # Re-encoding the saved plane reproduces the exact delivered bytes.
        self.assertEqual(hash(encode_gray_png(decoded)), hash(png))
        # Unmeasured positions carry the sentinel.
        sentinel = report["statistics"]["sentinel_code"]
        self.assertEqual(int(decoded[0, 0]), sentinel)
        self.assertEqual(int(decoded[3, 4]), sentinel)

    def test_handoff_keeps_exact_codes_when_sentinel_unused(self):
        frame = self._frame_with_gap()
        report, arrays = gray_handoff(frame, {})
        self.assertEqual(report["statistics"]["sentinel_collision_pixels"], 0)
        gray = luma_gray(frame.rgb)
        delivered = arrays["main"]
        self.assertTrue(np.array_equal(delivered[frame.valid], gray[frame.valid]))
        self.assertEqual(report["statistics"]["exact_deliverable_pixels"], int(frame.valid.sum()))

    def test_forced_collision_displaces_by_one_and_records_pixels(self):
        # Build a frame whose measured pixels exercise all 256 grey codes.
        rng = np.random.default_rng(11)
        rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        gray = luma_gray(rgb)
        missing = set(range(GRAY_LEVELS)) - set(np.unique(gray).tolist())
        if missing:
            # Force every code to appear by directly painting greyscale colours.
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            codes = np.tile(np.arange(256, dtype=np.uint8), 1)[:256].reshape(16, 16)
            rgb[..., 0] = codes
            rgb[..., 1] = codes
            rgb[..., 2] = codes
            gray = luma_gray(rgb)
            self.assertEqual(set(np.unique(gray).tolist()), set(range(256)))
        valid = np.ones(gray.shape, dtype=bool)
        frame = make_frame(rgb, valid)
        report, arrays = gray_handoff(frame, {})
        displaced = report["statistics"]["sentinel_collision_pixels"]
        sentinel = report["statistics"]["sentinel_code"]
        self.assertGreater(displaced, 0)
        nudged = arrays["nudged"]
        self.assertEqual(int(nudged.sum()), displaced)
        self.assertTrue(np.all(nudged == (gray == sentinel)))
        # Every nudged pixel moved by exactly one level and never onto sentinel.
        delta = np.abs(arrays["main"].astype(int) - gray.astype(int))
        self.assertTrue(np.all(delta[nudged] == 1))
        self.assertFalse(np.any(arrays["main"][nudged] == sentinel))
        # All measured positions were retained.
        self.assertEqual(report["statistics"]["measured_pixels"], int(valid.sum()))
        self.assertEqual(report["statistics"]["exact_deliverable_pixels"], int(valid.sum()) - displaced)


class ReturnReviewTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.rgb = rng.integers(0, 256, size=(12, 9, 3), dtype=np.uint8)
        self.valid = np.ones((12, 9), dtype=bool)
        self.valid[0, 0] = False
        self.valid[5, 5] = False
        self.frame = make_frame(self.rgb, self.valid)
        self.report, self.arrays = gray_handoff(self.frame, {})
        self.rule = self.report["rule"]
        self.sentinel = self.rule["sentinel_code"]
        self.gray = luma_gray(self.rgb)

    def _review(self, returned):
        returned = np.asarray(returned, dtype=np.uint8)
        png = encode_gray_png(returned)
        review, planes = return_review(
            self.frame, self.arrays, returned, "x" * 64, png, self.rule
        )
        return review, planes

    def test_exact_round_trip_is_fully_verifiable(self):
        review, planes = self._review(self.arrays["main"])
        stats = review["statistics"]
        self.assertEqual(stats["exact_original_code_pixels"], int(self.valid.sum()))
        self.assertEqual(stats["approximate_within_one_level_pixels"], 0)
        self.assertEqual(stats["actual_conflicts_pixels"], 0)
        self.assertEqual(stats["readings_not_returned_pixels"], 0)
        self.assertEqual(stats["missing_evidence_preserved_pixels"], int((~self.valid).sum()))
        self.assertEqual(stats["introduced_readings_pixels"], 0)
        # Proven range is a single level and equals the original grey.
        self.assertTrue(np.all(planes["proven_low"][planes["exact"]] == self.gray[planes["exact"]]))
        self.assertTrue(np.all(planes["proven_high"][planes["exact"]] == self.gray[planes["exact"]]))

    def test_approximate_return_only_proves_two_level_range(self):
        returned = self.arrays["main"].copy()
        # Nudge one measured pixel by exactly one level away from its original.
        y, x = 2, 3
        original = int(self.gray[y, x])
        shifted = min(GRAY_LEVELS - 1, original + 1) if original < GRAY_LEVELS - 1 else original - 1
        returned[y, x] = shifted
        review, planes = self._review(returned)
        self.assertEqual(review["statistics"]["approximate_within_one_level_pixels"], 1)
        self.assertEqual(review["statistics"]["exact_original_code_pixels"], int(self.valid.sum()) - 1)
        self.assertEqual(int(planes["proven_low"][y, x]), max(0, shifted - 1))
        self.assertEqual(int(planes["proven_high"][y, x]), min(GRAY_LEVELS - 1, shifted + 1))
        self.assertTrue(planes["approximate"][y, x])
        self.assertFalse(planes["exact"][y, x])

    def test_unreturned_and_conflict_and_introduced_are_separated(self):
        returned = self.arrays["main"].copy()
        # A measured pixel answered with the sentinel: not returned.
        returned[1, 1] = self.sentinel
        # A measured pixel shifted by two levels: conflict.
        y, x = 4, 2
        original = int(self.gray[y, x])
        shifted = max(0, original - 2) if original >= 2 else original + 2
        returned[y, x] = shifted
        # An unsupported pixel given a real grey code: introduced evidence.
        returned[0, 0] = 0 if self.sentinel != 0 else 1
        review, planes = self._review(returned)
        stats = review["statistics"]
        self.assertEqual(stats["readings_not_returned_pixels"], 1)
        self.assertGreaterEqual(stats["actual_conflicts_pixels"], 1)
        self.assertEqual(stats["introduced_readings_pixels"], 1)
        self.assertTrue(planes["conflicting"][1, 1])
        self.assertTrue(planes["conflicting"][y, x])
        self.assertTrue(planes["introduced"][0, 0])
        # The other unsupported pixel still preserves missing evidence.
        self.assertTrue(planes["withheld"][5, 5])

    def test_displaced_pixel_exact_return_still_only_proves_range(self):
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        codes = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rgb[..., 0] = rgb[..., 1] = rgb[..., 2] = codes
        valid = np.ones((16, 16), dtype=bool)
        frame = make_frame(rgb, valid)
        report, arrays = gray_handoff(frame, {})
        self.assertGreater(report["statistics"]["sentinel_collision_pixels"], 0)
        review, planes = return_review(
            frame, arrays, arrays["main"].astype(np.uint8), "h", b"png", report["rule"]
        )
        # Nudged pixels cannot be exact; they fall in the approximate class.
        self.assertTrue(np.all(~planes["exact"][arrays["nudged"]]))
        nudged_approx = planes["approximate"] & arrays["nudged"]
        self.assertEqual(int(nudged_approx.sum()), int(arrays["nudged"].sum()))
        # The proven band is the code-only range and always contains the
        # original grey level; it never collapses to a single certified value.
        low = planes["proven_low"][nudged_approx]
        high = planes["proven_high"][nudged_approx]
        original_band = luma_gray(rgb)[nudged_approx]
        self.assertTrue(np.all((low <= original_band) & (original_band <= high)))
        self.assertTrue(np.all(high - low >= 1))

    def test_interior_sentinel_displacement_proves_two_adjacent_levels(self):
        # A plane exercising every 8-bit code leaves no unused code, so the
        # reserved code is genuinely a measured level and one-level
        # displacement is unavoidable and explicitly recorded.
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        codes = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rgb[..., 0] = rgb[..., 1] = rgb[..., 2] = codes
        frame = make_frame(rgb, np.ones((16, 16), dtype=bool))
        report, arrays = gray_handoff(frame, {})
        sentinel = report["rule"]["sentinel_code"]
        self.assertGreater(report["statistics"]["sentinel_collision_pixels"], 0)
        nudged = arrays["nudged"]
        # Every displaced pixel moved exactly one level toward an interior
        # neighbour (the only direction the sentinel's position permits).
        original = luma_gray(rgb)
        self.assertTrue(np.all(original[nudged] == sentinel))
        expected_target = sentinel + 1 if sentinel < GRAY_LEVELS - 1 else sentinel - 1
        self.assertTrue(np.all(arrays["main"][nudged] == expected_target))
        review, planes = return_review(
            frame, arrays, arrays["main"].astype(np.uint8), "h", b"png", report["rule"]
        )
        self.assertTrue(np.all(planes["approximate"][nudged]))
        low, high = planes["proven_low"][nudged], planes["proven_high"][nudged]
        # The code-only range always covers the original level and never
        # certifies a single exact value for the displaced pixel.
        self.assertTrue(np.all((low <= sentinel) & (sentinel <= high)))
        self.assertTrue(np.all(high - low >= 1))

    def test_interior_unused_sentinel_keeps_every_measurement_exact(self):
        # Measured greys occupy 0..10; the lowest unused interior code 11 is
        # reserved, which cannot collide with any measured pixel.
        rgb = np.zeros((3, 4, 3), dtype=np.uint8)
        gray_levels = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 10]], dtype=np.uint8)
        rgb[..., 0] = rgb[..., 1] = rgb[..., 2] = gray_levels
        frame = make_frame(rgb, np.ones((3, 4), dtype=bool))
        report, arrays = gray_handoff(frame, {})
        self.assertEqual(report["rule"]["sentinel_code"], 11)
        self.assertEqual(report["statistics"]["sentinel_collision_pixels"], 0)
        self.assertTrue(np.array_equal(arrays["main"][frame.valid], luma_gray(rgb)[frame.valid]))
        review, planes = return_review(
            frame, arrays, arrays["main"].astype(np.uint8), "h", b"png", report["rule"]
        )
        self.assertEqual(review["statistics"]["exact_original_code_pixels"], int(frame.valid.sum()))
        self.assertEqual(review["statistics"]["approximate_within_one_level_pixels"], 0)

    def test_classification_partitions_every_pixel_once(self):
        rng = np.random.default_rng(21)
        returned = rng.integers(0, 256, size=self.frame.shape, dtype=np.uint8)
        # Keep unsupported positions mostly at sentinel.
        returned[~self.valid] = self.sentinel
        review, planes = self._review(returned)
        partition = planes["exact"].astype(int) + planes["approximate"].astype(int) + planes["conflicting"].astype(int)
        self.assertTrue(np.all(partition[self.valid] == 1))
        gap_partition = planes["withheld"].astype(int) + planes["introduced"].astype(int)
        self.assertTrue(np.all(gap_partition[~self.valid] == 1))
        totals = review["statistics"]
        measured = totals["exact_original_code_pixels"] + totals["approximate_within_one_level_pixels"] + totals["actual_conflicts_pixels"]
        self.assertEqual(measured, int(self.valid.sum()))


class DecodeTests(unittest.TestCase):
    def test_rejects_rgb_png(self):
        png = BytesIO()
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8), mode="RGB").save(png, format="PNG")
        with self.assertRaises(InputError):
            decode_gray_png(png.getvalue())

    def test_rejects_palette_png(self):
        image = Image.fromarray(np.zeros((4, 4), dtype=np.uint8), mode="L").convert("P")
        png = BytesIO()
        image.save(png, format="PNG")
        with self.assertRaises(InputError):
            decode_gray_png(png.getvalue())

    def test_rejects_non_png_bytes(self):
        with self.assertRaises(InputError):
            decode_gray_png(b"not a png file at all")

    def test_accepts_mode_l_png_round_trip(self):
        codes = np.arange(64, dtype=np.uint8).reshape(8, 8)
        decoded = decode_gray_png(encode_gray_png(codes))
        self.assertTrue(np.array_equal(decoded, codes))


if __name__ == "__main__":
    unittest.main()
