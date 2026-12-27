"""Unit and API tests for optional InsightFace/ArcFace screening plugin."""

from __future__ import annotations

import csv
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from lora_captioner.face_filter import (
    FaceResult,
    compute_centroid_embedding,
    cosine_similarity,
    estimate_framing_and_angle,
    install_missing_face_packages,
    probe_face_backend,
    run_face_scan,
)
from lora_captioner.prep import (
    PrepExportOptions,
    PrepItem,
    PrepSampleOptions,
    apply_sampling_rules,
    build_prep_snapshot,
    export_prep_selection,
    recompute_face_similarities,
)
from lora_captioner.web.app import (
    OpenFolderBody,
    PrepFaceRefBody,
    PrepFaceScanBody,
    PrepSampleBody,
    PrepScanBody,
    create_app,
)


class _FakeFaceAnalyzer:
    def __init__(self, mapping: dict[str, FaceResult]) -> None:
        self.mapping = mapping

    def analyze_image(self, path: Path, min_det_score: float = 0.5) -> FaceResult:
        return self.mapping[path.name]


class FaceFilterCoreTests(unittest.TestCase):
    def test_estimate_framing_and_angle(self) -> None:
        self.assertEqual(estimate_framing_and_angle(0.25, 0.0, 0.0), ("extreme_close_up", "front"))
        self.assertEqual(estimate_framing_and_angle(0.10, 30.0, 0.0), ("close_up", "three_quarter"))
        self.assertEqual(estimate_framing_and_angle(0.04, -62.0, 0.0), ("medium", "side"))
        self.assertEqual(estimate_framing_and_angle(0.01, 5.0, -25.0), ("full_body", "low_angle"))
        self.assertEqual(estimate_framing_and_angle(0.01, 5.0, 22.0), ("full_body", "top_down"))

    def test_centroid_and_cosine_similarity(self) -> None:
        c = compute_centroid_embedding([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]])
        self.assertIsNotNone(c)
        assert c is not None
        self.assertGreater(cosine_similarity(c, [1.0, 0.0, 0.0]), 0.99)
        self.assertAlmostEqual(cosine_similarity(c, [0.0, 0.0, 1.0]), 0.0, places=5)

    def test_probe_reports_missing_gracefully(self) -> None:
        with patch("lora_captioner.face_filter.importlib.util.find_spec", return_value=None):
            status = probe_face_backend()
        self.assertFalse(status["available"])
        self.assertIn("insightface", status["missing"])
        self.assertIn(".[face]", status["install_hint"])

    def test_install_missing_only_installs_allowlisted_packages(self) -> None:
        class _FakeProc:
            def __init__(self, cmd, **kwargs):
                self.cmd = cmd
                self.stdout = iter(["Successfully installed insightface\n"])

            def wait(self):
                return 0

        captured = {}

        def _fake_popen(cmd, **kwargs):
            captured["cmd"] = cmd
            return _FakeProc(cmd, **kwargs)

        with (
            patch(
                "lora_captioner.face_filter.probe_face_backend",
                side_effect=[
                    {"available": False, "missing": ["insightface", "not_allowed"], "providers": [], "model_name": "buffalo_l", "install_hint": "", "message": ""},
                    {"available": True, "missing": [], "providers": ["CPUExecutionProvider"], "model_name": "buffalo_l", "install_hint": "", "message": ""},
                ],
            ),
            patch("lora_captioner.face_filter.subprocess.Popen", side_effect=_fake_popen),
        ):
            ok, tail, refreshed = install_missing_face_packages(missing=["insightface", "not_allowed"])

        self.assertTrue(ok)
        self.assertTrue(refreshed["available"])
        self.assertIn("insightface>=0.7.3", captured["cmd"])
        self.assertNotIn("not_allowed", captured["cmd"])
        self.assertIn("Successfully installed", tail)

    def test_sampling_filters_and_manifest_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            out = Path(tmp) / "out"
            root.mkdir()
            names = ["main.jpg", "no_face.jpg", "multi.jpg", "other.jpg", "tiny.jpg", "side.jpg"]
            for n in names:
                Image.new("RGB", (400, 400), (100, 120, 140)).save(root / n, format="JPEG")

            items = [
                PrepItem(rel_path=n, group_dir=".", size_bytes=1024, width=400, height=400, orientation="square")
                for n in names
            ]
            mapping = {
                "main.jpg": FaceResult(1, 1, 0.12, 0.95, 5.0, 2.0, "close_up", "front", [1.0, 0.0, 0.0]),
                "no_face.jpg": FaceResult(0, 0, 0.0, 0.0, 0.0, 0.0, "", "", None),
                "multi.jpg": FaceResult(2, 2, 0.09, 0.92, 0.0, 0.0, "close_up", "front", [0.98, 0.1, 0.0]),
                "other.jpg": FaceResult(1, 1, 0.11, 0.93, 2.0, 0.0, "close_up", "front", [0.0, 1.0, 0.0]),
                "tiny.jpg": FaceResult(1, 1, 0.01, 0.85, 0.0, 0.0, "full_body", "front", [0.99, 0.05, 0.0]),
                "side.jpg": FaceResult(1, 1, 0.10, 0.91, 78.0, 0.0, "close_up", "side", [0.97, 0.05, 0.0]),
            }
            res_map, cancelled = run_face_scan(root, names, analyzer=_FakeFaceAnalyzer(mapping))
            self.assertFalse(cancelled)
            for it in items:
                fr = res_map[it.rel_path]
                it.face_scanned = True
                it.face_count = fr.face_count
                it.significant_face_count = fr.significant_face_count
                it.face_area_ratio = fr.face_area_ratio
                it.face_det_score = fr.det_score
                it.face_yaw = fr.yaw
                it.face_pitch = fr.pitch
                it.face_est_framing = fr.est_framing
                it.face_est_angle = fr.est_angle
                it.face_embedding = fr.embedding

            used = recompute_face_similarities(items, ["main.jpg"])
            self.assertEqual(used, ["main.jpg"])
            opts = PrepSampleOptions(
                drop_no_face=True,
                drop_multi_face=True,
                min_face_sim=0.5,
                min_face_area_pct=2.0,
                max_abs_yaw=65.0,
            )
            apply_sampling_rules(items, opts)
            by_rel = {it.rel_path: it for it in items}
            self.assertEqual(by_rel["main.jpg"].status, "keep")
            self.assertEqual(by_rel["no_face.jpg"].face_flag, "no_face")
            self.assertEqual(by_rel["multi.jpg"].face_flag, "multi_face")
            self.assertEqual(by_rel["other.jpg"].face_flag, "low_sim")
            self.assertEqual(by_rel["tiny.jpg"].face_flag, "small_face")
            self.assertEqual(by_rel["side.jpg"].face_flag, "high_yaw")
            self.assertEqual(
                sum(1 for it in items if it.status == "face_filtered"),
                5,
            )

            snap = build_prep_snapshot(root, items, False, PrepScanOptionsStub(), opts, face_ref_paths=used)
            self.assertEqual(snap["counts"]["face_scanned"], 6)
            self.assertEqual(snap["counts"]["face_filtered"], 5)

            exp = export_prep_selection(root, items, PrepExportOptions(output_dir=str(out), mode="copy", write_manifest=True))
            self.assertEqual(exp["exported_count"], 1)
            with (out / "prep_manifest.csv").open("r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["est_framing"], "close_up")
            self.assertEqual(rows[0]["est_angle"], "front")
            self.assertEqual(rows[0]["face_count"], "1")


def PrepScanOptionsStub():
    from lora_captioner.prep import PrepScanOptions
    return PrepScanOptions()


class FaceFilterApiTests(unittest.TestCase):
    def test_face_api_endpoints_with_mocked_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ds = base / "demo_dataset"
            ds.mkdir()
            for idx, color in enumerate(((120, 40, 40), (40, 120, 40))):
                Image.new("RGB", (320, 320), color).save(ds / f"0{idx + 1}.jpg", format="JPEG")

            app = create_app(config_path=base / "config.local.json")
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            # Verify status endpoint reports unavailable cleanly when not installed
            with patch(
                "lora_captioner.web.app.probe_face_backend",
                return_value={"available": False, "missing": ["insightface"], "providers": [], "model_name": "buffalo_l", "install_hint": 'pip install -e ".[face]"', "message": "missing"},
            ):
                st = routes[(("GET",), "/api/prep/face/status")]()
                self.assertFalse(st["available"])

            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(ds), recursive=False))
            routes[(("POST",), "/api/prep/scan")](PrepScanBody(exact_only=True))
            deadline = time.time() + 10.0
            while time.time() < deadline:
                jr = routes[(("GET",), "/api/prep/job")]()["job"]
                if jr and jr["status"] != "running":
                    break
                time.sleep(0.05)

            fake_results = {
                "01.jpg": FaceResult(1, 1, 0.12, 0.96, 4.0, 1.0, "close_up", "front", [1.0, 0.0]),
                "02.jpg": FaceResult(0, 0, 0.0, 0.0, 0.0, 0.0, "", "", None),
            }
            with (
                patch(
                    "lora_captioner.web.app.probe_face_backend",
                    return_value={"available": True, "missing": [], "providers": ["CPUExecutionProvider"], "model_name": "buffalo_l", "install_hint": "", "message": ""},
                ),
                patch(
                    "lora_captioner.web.app.run_face_scan",
                    return_value=(fake_results, False),
                ),
            ):
                routes[(("POST",), "/api/prep/face/scan")](PrepFaceScanBody(drop_no_face=True, drop_multi_face=True))
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    fjr = routes[(("GET",), "/api/prep/face/job")]()["job"]
                    if fjr and fjr["status"] != "running":
                        self.assertEqual(fjr["status"], "done")
                        break
                    time.sleep(0.05)

            snap = routes[(("GET",), "/api/prep/state")]()
            self.assertEqual(snap["counts"]["face_scanned"], 2)
            self.assertEqual(snap["counts"]["face_filtered"], 1)
            self.assertEqual(snap["counts"]["keep"], 1)

            ref_snap = routes[(("POST",), "/api/prep/face/reference")](PrepFaceRefBody(rel_paths=["01.jpg"], mode="set"))
            self.assertEqual(ref_snap["face_ref_paths"], ["01.jpg"])

            relaxed = routes[(("POST",), "/api/prep/sample")](PrepSampleBody(drop_no_face=False))
            self.assertEqual(relaxed["counts"]["keep"], 2)

            # Verify one-click install endpoint runs and reports refreshed status
            with (
                patch(
                    "lora_captioner.web.app.probe_face_backend",
                    side_effect=[
                        {"available": False, "missing": ["insightface"], "install_packages": ["insightface>=0.7.3"], "providers": [], "model_name": "buffalo_l", "install_hint": "", "python_executable": "python", "message": "missing"},
                        {"available": True, "missing": [], "install_packages": [], "providers": ["CPUExecutionProvider"], "model_name": "buffalo_l", "install_hint": "", "python_executable": "python", "message": ""},
                    ],
                ),
                patch(
                    "lora_captioner.web.app.install_missing_face_packages",
                    return_value=(True, "ok", {"available": True, "missing": [], "providers": ["CPUExecutionProvider"]}),
                ),
            ):
                started = routes[(("POST",), "/api/prep/face/install")]()
                self.assertIn(started["status"], ("running", "done"))
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    ij = routes[(("GET",), "/api/prep/face/install-job")]()
                    if ij["job"] and ij["job"]["status"] != "running":
                        self.assertEqual(ij["job"]["status"], "done")
                        self.assertTrue(ij["face_backend"]["available"])
                        break
                    time.sleep(0.05)


if __name__ == "__main__":
    unittest.main()
