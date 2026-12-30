"""Unit and API tests for lora_captioner.prep and /api/prep/* routes."""

from __future__ import annotations

import csv
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from lora_captioner.prep import (
    PrepExportOptions,
    PrepMoveDupesOptions,
    PrepSampleOptions,
    PrepScanOptions,
    analyze_images,
    apply_sampling_rules,
    build_prep_snapshot,
    export_prep_selection,
    move_prep_duplicates,
    prune_moved_items,
)
from lora_captioner.web.app import (
    OpenFolderBody,
    PrepDecisionBody,
    PrepExportBody,
    PrepMoveDupesBody,
    PrepSampleBody,
    PrepScanBody,
    create_app,
)


def _make_patterned_image(path: Path, size: tuple[int, int], variant: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (40 + (variant * 17) % 180, 70, 120))
    draw = ImageDraw.Draw(img)
    w, h = size
    # Draw distinct asymmetric blocks so dHash differentiates variants reliably.
    if variant == 0:
        draw.rectangle((0, 0, w // 2, h // 2), fill=(240, 220, 180))
        draw.ellipse((w // 2, h // 2, w - 4, h - 4), fill=(20, 210, 190))
    elif variant == 1:
        draw.rectangle((w // 2, 0, w, h // 2), fill=(230, 80, 90))
        draw.rectangle((0, h // 2, w // 2, h), fill=(50, 200, 70))
    elif variant == 2:
        draw.polygon([(0, 0), (w, 0), (w // 2, h)], fill=(250, 240, 60))
    else:
        for i in range(0, w, max(8, w // 8)):
            shade = (i * 5 + variant * 31) % 255
            draw.rectangle((i, 0, i + max(4, w // 16), h), fill=(shade, 255 - shade, 100))
    img.save(path, format="JPEG", quality=92)


class PrepCoreTests(unittest.TestCase):
    def test_exact_and_near_dedupe_keeps_highest_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_hi = root / "set_a" / "01_hi.jpg"
            a_dup = root / "set_b" / "01_dup.jpg"
            a_lo = root / "set_b" / "01_lo.jpg"
            uniq = root / "set_a" / "02_uniq.jpg"

            _make_patterned_image(a_hi, (600, 800), variant=0)
            a_dup.parent.mkdir(parents=True, exist_ok=True)
            a_dup.write_bytes(a_hi.read_bytes())  # exact duplicate
            with Image.open(a_hi) as im:
                im.resize((300, 400), Image.Resampling.LANCZOS).save(a_lo, format="JPEG", quality=85)
            _make_patterned_image(uniq, (800, 600), variant=1)

            paths = sorted(p for p in root.rglob("*.jpg"))
            items, cancelled = analyze_images(root, paths, PrepScanOptions(dhash_threshold=6))
            self.assertFalse(cancelled)
            self.assertEqual(len(items), 4)

            by_rel = {it.rel_path: it for it in items}
            self.assertTrue(by_rel["set_a/01_hi.jpg"].is_cluster_primary)
            self.assertEqual(by_rel["set_a/01_hi.jpg"].status, "keep")
            self.assertEqual(by_rel["set_b/01_dup.jpg"].dup_kind, "exact")
            self.assertEqual(by_rel["set_b/01_dup.jpg"].status, "dup")
            self.assertEqual(by_rel["set_b/01_lo.jpg"].dup_kind, "near")
            self.assertEqual(by_rel["set_b/01_lo.jpg"].status, "dup")
            self.assertEqual(by_rel["set_a/02_uniq.jpg"].dup_kind, "unique")
            self.assertEqual(by_rel["set_a/02_uniq.jpg"].status, "keep")

            snap = build_prep_snapshot(root, items, True, PrepScanOptions(), PrepSampleOptions())
            self.assertEqual(snap["counts"]["clusters"], 1)
            self.assertEqual(snap["counts"]["dup_exact"], 1)
            self.assertEqual(snap["counts"]["dup_near"], 1)
            self.assertEqual(snap["counts"]["keep"], 2)

    def test_sampling_exclusions_quotas_and_landscape_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(4):
                _make_patterned_image(root / "set_a" / f"p_{i}.jpg", (300, 400), variant=i + 1)
            for i in range(2):
                _make_patterned_image(root / "set_a" / f"l_{i}.jpg", (400, 300), variant=i + 10)
            _make_patterned_image(root / "set_excl" / "x_0.jpg", (300, 400), variant=20)

            paths = sorted(p for p in root.rglob("*.jpg"))
            items, _ = analyze_images(root, paths, PrepScanOptions(exact_only=True))
            apply_sampling_rules(
                items,
                PrepSampleOptions(
                    target_total=0,
                    default_dir_cap=3,
                    landscape_ratio_pct=34.0,
                    strategy="fps",
                    excluded_dirs=["set_excl"],
                ),
            )
            kept = [it for it in items if it.status == "keep"]
            excl = [it for it in items if it.status == "excluded_dir"]
            self.assertEqual(len(excl), 1)
            self.assertEqual(len(kept), 3)
            self.assertGreaterEqual(sum(1 for it in kept if it.orientation == "landscape"), 1)

    def test_export_resize_manifest_and_safety_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src_root = base / "src"
            out_dir = base / "out"
            img_a = src_root / "group_a" / "orig_01.jpg"
            _make_patterned_image(img_a, (1200, 800), variant=0)
            orig_bytes = img_a.read_bytes()

            items, _ = analyze_images(src_root, [img_a], PrepScanOptions())

            # Reject exporting into source root
            with self.assertRaises(ValueError):
                export_prep_selection(src_root, items, PrepExportOptions(output_dir=str(src_root)))
            with self.assertRaises(ValueError):
                export_prep_selection(src_root, items, PrepExportOptions(output_dir=str(src_root / "nested")))

            res = export_prep_selection(
                src_root,
                items,
                PrepExportOptions(
                    output_dir=str(out_dir),
                    mode="resize",
                    max_side=640,
                    jpeg_quality=92,
                    naming="group_seq",
                    write_manifest=True,
                ),
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["exported_count"], 1)
            out_img = out_dir / "g01_001.jpg"
            self.assertTrue(out_img.exists())
            with Image.open(out_img) as im:
                self.assertEqual(max(im.size), 640)
            # Source stays strictly untouched
            self.assertEqual(img_a.read_bytes(), orig_bytes)

            manifest = out_dir / "prep_manifest.csv"
            self.assertTrue(manifest.exists())
            with manifest.open("r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["src_rel_path"], "group_a/orig_01.jpg")

            # Non-empty conflict guard without overwrite/append
            conflict = export_prep_selection(
                src_root,
                items,
                PrepExportOptions(output_dir=str(out_dir), overwrite=False),
            )
            self.assertEqual(conflict["status"], "conflict")

            # Append mode keeps existing files, auto-renames collisions (including mixed extensions), and merges manifest
            existing_bytes = out_img.read_bytes()
            appended = export_prep_selection(
                src_root,
                items,
                PrepExportOptions(
                    output_dir=str(out_dir),
                    mode="resize",
                    max_side=640,
                    jpeg_quality=92,
                    naming="group_seq",
                    write_manifest=True,
                    append=True,
                ),
            )
            self.assertEqual(appended["status"], "ok")
            self.assertTrue(appended["append"])
            self.assertEqual(appended["exported_count"], 1)
            self.assertEqual(out_img.read_bytes(), existing_bytes)
            self.assertTrue((out_dir / "g01_002.jpg").exists())
            with manifest.open("r", encoding="utf-8-sig") as f:
                merged_rows = list(csv.DictReader(f))
            self.assertEqual(len(merged_rows), 2)
            self.assertEqual([r["dst_name"] for r in merged_rows], ["g01_001.jpg", "g01_002.jpg"])

            # Append mode with preserve naming adds _2 suffix and avoids cross-extension stem collision
            preserve_dir = base / "out_preserve"
            first_p = export_prep_selection(
                src_root,
                items,
                PrepExportOptions(
                    output_dir=str(preserve_dir),
                    mode="copy",
                    naming="preserve",
                    write_manifest=True,
                ),
            )
            self.assertEqual(first_p["status"], "ok")
            self.assertTrue((preserve_dir / "group_a" / "orig_01.jpg").exists())
            second_p = export_prep_selection(
                src_root,
                items,
                PrepExportOptions(
                    output_dir=str(preserve_dir),
                    mode="resize",
                    max_side=512,
                    naming="preserve",
                    write_manifest=True,
                    append=True,
                ),
            )
            self.assertEqual(second_p["status"], "ok")
            self.assertTrue((preserve_dir / "group_a" / "orig_01.jpg").exists())
            self.assertTrue((preserve_dir / "group_a" / "orig_01_2.jpg").exists())

            # Append mode takes precedence over overwrite=True (never wipes destination)
            safe_dir = base / "out_safe_append"
            safe_dir.mkdir(parents=True, exist_ok=True)
            sentinel = safe_dir / "keep_me.txt"
            sentinel.write_text("keep", encoding="utf-8")
            safe_res = export_prep_selection(
                src_root,
                items,
                PrepExportOptions(
                    output_dir=str(safe_dir),
                    mode="resize",
                    max_side=512,
                    naming="group_seq",
                    overwrite=True,
                    append=True,
                ),
            )
            self.assertEqual(safe_res["status"], "ok")
            self.assertTrue(sentinel.exists())
            self.assertTrue((safe_dir / "g01_001.jpg").exists())

    def test_move_duplicates_reuses_script_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src_root = base / "src"
            dupes_dir = base / "dupes"
            p1 = src_root / "a" / "01.jpg"
            p2 = src_root / "b" / "01_copy.jpg"
            _make_patterned_image(p1, (640, 480), variant=0)
            p2.parent.mkdir(parents=True, exist_ok=True)
            p2.write_bytes(p1.read_bytes())
            p2.with_suffix(".txt").write_text("demo caption", encoding="utf-8")

            items, _ = analyze_images(src_root, [p1, p2], PrepScanOptions(exact_only=True))
            with self.assertRaises(ValueError):
                move_prep_duplicates(src_root, items, PrepMoveDupesOptions(move_to=str(src_root)))

            res = move_prep_duplicates(
                src_root,
                items,
                PrepMoveDupesOptions(move_to=str(dupes_dir), exact_only=True, include_sidecar=True),
            )
            self.assertEqual(res["moved_count"], 1)
            self.assertEqual(res["exact_count"], 1)
            self.assertEqual(res["sidecar_count"], 1)
            self.assertFalse(p2.exists())
            self.assertTrue(p1.exists())
            self.assertTrue((dupes_dir / "b" / "01_copy.jpg").exists())
            self.assertTrue((dupes_dir / "b" / "01_copy.txt").exists())
            self.assertTrue((dupes_dir / "dedupe_move_report.csv").exists())

            remaining = prune_moved_items(items, res["moved_rel_paths"])
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0].cluster_id, "")
            self.assertEqual(remaining[0].dup_kind, "unique")


class PrepApiTests(unittest.TestCase):
    def test_prep_endpoints_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ds = base / "demo_dataset"
            out_dir = base / "demo_out"
            cfg_path = base / "config.local.json"
            p1 = ds / "a" / "01.jpg"
            p2 = ds / "b" / "01_copy.jpg"
            p3 = ds / "b" / "02.jpg"
            _make_patterned_image(p1, (640, 480), variant=0)
            p2.parent.mkdir(parents=True, exist_ok=True)
            p2.write_bytes(p1.read_bytes())
            _make_patterned_image(p3, (640, 480), variant=1)

            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            boot = routes[(("GET",), "/api/bootstrap")]()
            self.assertIn("prep_job", boot)

            opened = routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(ds), recursive=True))
            self.assertEqual(opened["total"], 3)

            started = routes[(("POST",), "/api/prep/scan")](PrepScanBody(dhash_threshold=6, exact_only=False))
            self.assertIn(started["status"], ("running", "done"))

            # Wait briefly for background scan thread to finish
            deadline = time.time() + 10.0
            while time.time() < deadline:
                jr = routes[(("GET",), "/api/prep/job")]()["job"]
                if jr and jr["status"] != "running":
                    self.assertEqual(jr["status"], "done")
                    break
                time.sleep(0.05)
            else:
                self.fail("prep scan did not finish in time")

            snap = routes[(("GET",), "/api/prep/state")]()
            self.assertTrue(snap["scanned"])
            self.assertEqual(snap["counts"]["clusters"], 1)
            self.assertEqual(snap["counts"]["keep"], 2)

            # Promote the duplicate inside cluster and confirm override works
            dup_rel = next(it["rel_path"] for it in snap["items"] if it["status"] == "dup")
            prom_snap = routes[(("POST",), "/api/prep/decision")](
                PrepDecisionBody(rel_paths=[dup_rel], action="promote")
            )
            promoted = next(it for it in prom_snap["items"] if it["rel_path"] == dup_rel)
            self.assertTrue(promoted["is_cluster_primary"])
            self.assertEqual(promoted["status"], "keep")

            # Apply sampling cap
            sampled_snap = routes[(("POST",), "/api/prep/sample")](
                PrepSampleBody(target_total=1, strategy="fps")
            )
            # Manual promote sets manual_override=keep so total keep stays >= 1
            self.assertGreaterEqual(sampled_snap["counts"]["keep"], 1)

            # Export selected copies
            exp = routes[(("POST",), "/api/prep/export")](
                PrepExportBody(output_dir=str(out_dir), mode="resize", max_side=512, write_manifest=True)
            )
            self.assertEqual(exp["status"], "ok")
            self.assertTrue((out_dir / "prep_manifest.csv").exists())

            # Test moving duplicates via /api/prep/move-dupes (re-promote primary not needed; add a dup copy)
            extra_dup = ds / "c" / "02_dup.jpg"
            extra_dup.parent.mkdir(parents=True, exist_ok=True)
            extra_dup.write_bytes(p3.read_bytes())
            routes[(("POST",), "/api/prep/scan")](PrepScanBody(exact_only=True))
            deadline = time.time() + 10.0
            while time.time() < deadline:
                jr = routes[(("GET",), "/api/prep/job")]()["job"]
                if jr and jr["status"] != "running":
                    break
                time.sleep(0.05)
            dupes_out = base / "demo_dupes"
            mv = routes[(("POST",), "/api/prep/move-dupes")](
                PrepMoveDupesBody(move_to=str(dupes_out), exact_only=True, include_sidecar=True)
            )
            self.assertEqual(mv["status"], "ok")
            self.assertGreaterEqual(mv["moved_count"], 1)
            self.assertTrue((dupes_out / "dedupe_move_report.csv").exists())

            # Async export job endpoints + progress reporting + conflict guard
            async_out = base / "demo_async_out"
            exp_job = routes[(("POST",), "/api/prep/export/start")](
                PrepExportBody(output_dir=str(async_out), mode="resize", max_side=512, write_manifest=True)
            )
            self.assertIn(exp_job["status"], ("running", "done"))
            deadline = time.time() + 10.0
            while time.time() < deadline:
                ej = routes[(("GET",), "/api/prep/export/job")]()
                if ej["job"] and ej["job"]["status"] != "running":
                    self.assertEqual(ej["job"]["status"], "done")
                    self.assertEqual(ej["job"]["completed"], ej["job"]["total"])
                    self.assertEqual(ej["result"]["status"], "ok")
                    break
                time.sleep(0.05)
            else:
                self.fail("async prep export did not finish in time")
            self.assertTrue((async_out / "prep_manifest.csv").exists())
            conflict = routes[(("POST",), "/api/prep/export/start")](
                PrepExportBody(output_dir=str(async_out), overwrite=False)
            )
            self.assertEqual(conflict["status"], "conflict")

            # Async move-dupes job endpoints + default folder isolation when switching dataset
            extra_dup2 = ds / "d" / "02_dup_async.jpg"
            extra_dup2.parent.mkdir(parents=True, exist_ok=True)
            extra_dup2.write_bytes(p3.read_bytes())
            routes[(("POST",), "/api/prep/scan")](PrepScanBody(exact_only=True))
            deadline = time.time() + 10.0
            while time.time() < deadline:
                jr = routes[(("GET",), "/api/prep/job")]()["job"]
                if jr and jr["status"] != "running":
                    break
                time.sleep(0.05)
            async_dupes = base / "demo_dupes_async"
            mv_job = routes[(("POST",), "/api/prep/move-dupes/start")](
                PrepMoveDupesBody(move_to=str(async_dupes), exact_only=True, include_sidecar=True)
            )
            self.assertIn(mv_job["status"], ("running", "done"))
            deadline = time.time() + 10.0
            while time.time() < deadline:
                mj = routes[(("GET",), "/api/prep/move-dupes/job")]()
                if mj["job"] and mj["job"]["status"] != "running":
                    self.assertEqual(mj["job"]["status"], "done")
                    self.assertGreaterEqual(mj["result"]["moved_count"], 1)
                    break
                time.sleep(0.05)
            else:
                self.fail("async prep move-dupes did not finish in time")
            self.assertTrue((async_dupes / "dedupe_move_report.csv").exists())

            # Opening a new folder updates default export/quarantine paths and hides previous refs
            ds2 = base / "demo_dataset_two"
            _make_patterned_image(ds2 / "01.jpg", (640, 480), variant=2)
            _make_patterned_image(ds2 / "02.jpg", (480, 640), variant=3)
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(ds2), recursive=True))
            snap2 = routes[(("GET",), "/api/prep/state")]()
            self.assertTrue(snap2["default_export_dir"].endswith("demo_dataset_two_prep"))
            self.assertTrue(snap2["default_dupes_dir"].endswith("demo_dataset_two_dupes"))
            self.assertEqual(snap2["face_ref_paths"], [])
            # Face backend probe must stay lazy on /api/prep/state
            self.assertIsNone(snap2["face_backend"])

            # Export works independently without running dedupe scan first
            indep_out = base / "demo_indep_out"
            indep_exp = routes[(("POST",), "/api/prep/export")](
                PrepExportBody(output_dir=str(indep_out), mode="copy", naming="group_seq", write_manifest=True)
            )
            self.assertEqual(indep_exp["status"], "ok")
            self.assertEqual(indep_exp["exported_count"], 2)
            self.assertTrue((indep_out / "prep_manifest.csv").exists())

            # Sampling also works independently without running dedupe scan first
            indep_sample = routes[(("POST",), "/api/prep/sample")](
                PrepSampleBody(target_total=1, strategy="fps")
            )
            self.assertEqual(indep_sample["counts"]["keep"], 1)
            self.assertEqual(indep_sample["counts"]["total"], 2)


if __name__ == "__main__":
    unittest.main()
