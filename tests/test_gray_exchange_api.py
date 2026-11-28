"""End-to-end workflow tests for the legacy grey detector exchange."""

import io
import tempfile
import unittest

import numpy as np
from PIL import Image

from pocketfolio.demo import survey_frames
from pocketfolio.gray_exchange import decode_gray_png, encode_gray_png
from pocketfolio.store import WorkspaceStore
from pocketfolio.web import create_app


class GrayExchangeApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = create_app(self.temp.name)
        self.client = self.app.test_client()
        created = self.client.post("/api/workspaces", json={"title": "Grey round trip", "location": "Bench 2"})
        self.assertEqual(created.status_code, 201)
        self.workspace_id = created.get_json()["id"]
        frame = survey_frames()[0]
        frame.valid[30:33, 40:44] = False
        self.gap = (31, 42)
        buf = io.BytesIO()
        Image.fromarray(frame.rgb).save(buf, format="PNG")
        buf.seek(0)
        mask = io.BytesIO()
        Image.fromarray((frame.valid * 255).astype(np.uint8), mode="L").save(mask, format="PNG")
        mask.seek(0)
        response = self.client.post(
            f"/api/workspaces/{self.workspace_id}/captures",
            data={"photo": (buf, "photo.png"), "support": (mask, "support.png"),
                  "name": "C-7 source", "mm_per_pixel": "0.025", "orientation": "upright",
                  "light_mode": "reflected", "specimen_kind": "liner-reference",
                  "specimen_part": "whole-specimen"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        self.capture = response.get_json()

    def tearDown(self):
        self.temp.cleanup()

    def _measure(self, operation, capture_id, save=True):
        response = self.client.post(
            f"/api/workspaces/{self.workspace_id}/measure",
            json={"operation": operation, "captures": [capture_id], "params": {}, "save": save},
        )
        expected = 201 if save else 200
        self.assertEqual(response.status_code, expected, response.get_data(as_text=True))
        return response.get_json()

    def test_hidden_gray_return_is_not_offered_as_a_tool(self):
        tools = self.client.get("/api/tools").get_json()["tools"]
        self.assertIn("gray-handoff", tools)
        self.assertNotIn("gray-return", tools)

    def test_full_gray_round_trip_and_reproduction(self):
        # 1. Preview and save the grey handoff as an ordinary finding.
        preview = self._measure("gray-handoff", self.capture["id"], save=False)
        report = preview["report"]
        self.assertEqual(report["rule"]["grace_steps"], 1)
        saved = self._measure("gray-handoff", self.capture["id"], save=True)
        handoff_id = saved["id"]
        delivery = saved["report"]["delivery"]
        self.assertEqual(delivery["mode"], "L")
        self.assertEqual((delivery["width"], delivery["height"]),
                         (self.capture["width"], self.capture["height"]))

        # 2. Download the actual deliverable PNG and check its physical form.
        download = self.client.get(f"/api/results/{handoff_id}/gray-handoff.png")
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.mimetype, "image/png")
        handoff_bytes = download.get_data()
        with Image.open(io.BytesIO(handoff_bytes)) as opened:
            self.assertEqual(opened.mode, "L")
            self.assertEqual(opened.size, (self.capture["width"], self.capture["height"]))
            handoff_codes = np.array(opened)
        import hashlib
        self.assertEqual(hashlib.sha256(handoff_bytes).hexdigest(), delivery["sha256"])

        # 3. Simulate the outside instrument: exact return, one shifted pixel,
        #    one unreturned measured pixel and one introduced reading.
        returned = handoff_codes.copy()
        sentinel = report["rule"]["sentinel_code"]
        measured_y, measured_x = 10, 10
        shifted_y, shifted_x = 12, 12
        returned[measured_y, measured_x] = sentinel  # reading not returned
        original_grey = int(handoff_codes[shifted_y, shifted_x])
        returned[shifted_y, shifted_x] = (
            min(255, original_grey + 1) if original_grey < 255 else original_grey - 1
        )
        gap_y, gap_x = self.gap
        introduced_code = 0 if sentinel != 0 else 1
        returned[gap_y, gap_x] = introduced_code
        return_png = encode_gray_png(returned)

        # 4. Import the return and receive the four-way review finding.
        upload = self.client.post(
            f"/api/results/{handoff_id}/gray-return",
            data={"return": (io.BytesIO(return_png), "return.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload.status_code, 201, upload.get_data(as_text=True))
        body = upload.get_json()
        self.assertEqual(body["operation"], "gray-return")
        stats = body["report"]["statistics"]
        self.assertEqual(stats["readings_not_returned_pixels"], 1)
        self.assertGreaterEqual(stats["actual_conflicts_pixels"], 1)
        self.assertEqual(stats["introduced_readings_pixels"], 1)
        self.assertGreater(stats["exact_original_code_pixels"], 0)
        # All other unsupported positions kept their reserved no-evidence code.
        store = WorkspaceStore(self.temp.name)
        frame = store.load_frame(store.find_capture(self.capture["id"]))
        self.assertEqual(stats["missing_evidence_preserved_pixels"], int((~frame.valid).sum()) - 1)
        return_id = body["id"]

        # 5. The saved review reproduces exactly from the stored return PNG.
        reproduced = self.client.post(f"/api/results/{return_id}/reproduce", json={})
        self.assertEqual(reproduced.status_code, 200)
        self.assertTrue(reproduced.get_json()["match"])

        # 6. Re-uploading a colour PNG is rejected at the instrument boundary.
        colour_png = io.BytesIO()
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8), mode="RGB").save(colour_png, format="PNG")
        bad = self.client.post(
            f"/api/results/{handoff_id}/gray-return",
            data={"return": (colour_png, "colour.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad.status_code, 400)

        # 7. A wrong-size grey PNG is rejected.
        wrong = io.BytesIO()
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8), mode="L").save(wrong, format="PNG")
        bad_size = self.client.post(
            f"/api/results/{handoff_id}/gray-return",
            data={"return": (wrong, "small.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_size.status_code, 400)

        # 8. The handoff endpoint refuses non-handoff findings.
        other = self._measure("gray-handoff", self.capture["id"], save=True)
        wrong_endpoint = self.client.get(f"/api/results/{other['id']}/gray-handoff.png")
        self.assertEqual(wrong_endpoint.status_code, 200)
        not_handoff = self.client.post(
            f"/api/results/{return_id}/gray-return",
            data={"return": (io.BytesIO(return_png), "return.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(not_handoff.status_code, 400)

    def test_decoded_handoff_matches_the_saved_numeric_record(self):
        saved = self._measure("gray-handoff", self.capture["id"], save=True)
        handoff_id = saved["id"]
        data = self.client.get(f"/api/results/{handoff_id}/gray-handoff.png").get_data()
        decoded = decode_gray_png(data)
        store = WorkspaceStore(self.temp.name)
        arrays = store.load_result_arrays(store.find_result(handoff_id))
        self.assertTrue(np.array_equal(decoded.astype(np.int32), arrays["main"]))

    def test_full_256_level_frame_keeps_every_measured_position(self):
        # A 16x16 capture whose greys exercise all 256 codes at measured
        # positions: no code is free, so displacement is unavoidable.
        codes = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        rgb[..., 0] = rgb[..., 1] = rgb[..., 2] = codes
        valid = np.ones((16, 16), dtype=bool)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        buf.seek(0)
        mask = io.BytesIO()
        Image.fromarray((valid * 255).astype(np.uint8), mode="L").save(mask, format="PNG")
        mask.seek(0)
        cap = self.client.post(
            f"/api/workspaces/{self.workspace_id}/captures",
            data={"photo": (buf, "full.png"), "support": (mask, "full-mask.png"),
                  "name": "Full grey ramp", "mm_per_pixel": "0.025", "orientation": "upright",
                  "light_mode": "reflected", "specimen_kind": "liner-reference",
                  "specimen_part": "whole-specimen"},
            content_type="multipart/form-data",
        ).get_json()
        handoff = self._measure("gray-handoff", cap["id"], save=True)
        stats = handoff["report"]["statistics"]
        self.assertEqual(stats["measured_pixels"], 256)
        self.assertGreater(stats["sentinel_collision_pixels"], 0)
        self.assertEqual(
            stats["exact_deliverable_pixels"] + stats["sentinel_collision_pixels"],
            stats["measured_pixels"],
        )
        png = self.client.get(f"/api/results/{handoff['id']}/gray-handoff.png").get_data()
        decoded = decode_gray_png(png)
        # No border or extra channel changed the original 16x16 geometry.
        self.assertEqual(decoded.shape, (16, 16))
        upload = self.client.post(
            f"/api/results/{handoff['id']}/gray-return",
            data={"return": (io.BytesIO(png), "return.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload.status_code, 201, upload.get_data(as_text=True))
        review = upload.get_json()["report"]["statistics"]
        # Every measured position is answered: exact answers plus two-level
        # evidence for the displaced pixels; nothing was silently dropped.
        self.assertEqual(
            review["exact_original_code_pixels"] + review["approximate_within_one_level_pixels"],
            256,
        )
        self.assertEqual(review["actual_conflicts_pixels"], 0)
        self.assertEqual(review["missing_evidence_preserved_pixels"], 0)


if __name__ == "__main__":
    unittest.main()
