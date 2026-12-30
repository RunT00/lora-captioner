"""Automated unit + end-to-end tests (sandbox-safe, no TCP sockets required)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from lora_captioner.config import (
    AppConfig,
    normalize_chat_completions_url,
    normalize_models_url,
)
from lora_captioner.curation import (
    CurationOptions,
    build_curation_snapshot,
    classify_row,
    compute_image_metrics,
    export_buckets,
    export_selection,
    load_curation_csv,
    load_decisions,
    run_curation_batch,
    save_decisions_atomic,
    selection_path_for_csv,
)
from lora_captioner.engine import CaptionOptions, resolve_prompts, run_batch
from lora_captioner.image_utils import encode_image_for_vlm, resolve_safe_path
from lora_captioner.text_utils import (
    apply_bulk_edit_to_text,
    apply_trigger_word,
    clean_caption,
    is_valid_zh_translation,
    parse_bilingual_caption,
    run_qc,
    write_caption_atomic,
)
from lora_captioner.web.app import create_app


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


class _FakeVLM:
    def __init__(self) -> None:
        self.call_count = 0
        self.last_request = None

    def __call__(self, req, timeout: int = 120) -> _FakeHTTPResponse:
        self.last_request = req
        if req.full_url.endswith("/models"):
            return _FakeHTTPResponse({"data": [{"id": "mock-vl-1"}, {"id": "qwen2.5vl:7b"}]})
        payload = json.loads(req.data.decode("utf-8"))
        assert payload["model"] == "mock-vl-1"
        assert payload["messages"][1]["content"][1]["type"] == "image_url"
        self.call_count += 1
        reply = (
            "<think>checking visible details</think>\n"
            'Caption: "A medium shot photograph of a person wearing a navy jacket '
            'standing beside a sunlit window with soft shadows."'
        )
        return _FakeHTTPResponse({"choices": [{"message": {"content": reply}}]})


def _make_sample_image(path: Path, size: tuple[int, int] = (1400, 900), mode: str = "RGBA") -> None:
    color = (40, 120, 200, 180) if mode == "RGBA" else (40, 120, 200)
    img = Image.new(mode, size, color)
    img.save(path)


class CoreTests(unittest.TestCase):
    def test_url_normalization(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434/v1/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("http://127.0.0.1:11434/v1/"),
            "http://127.0.0.1:11434/v1/chat/completions",
        )
        self.assertEqual(
            normalize_models_url("http://127.0.0.1:11434/v1/chat/completions"),
            "http://127.0.0.1:11434/v1/models",
        )

    def test_clean_and_trigger(self) -> None:
        raw = '<think>hmm</think>\n```text\nHere is the caption: "A sunny park bench."\n```'
        self.assertEqual(clean_caption(raw), "A sunny park bench.")
        self.assertEqual(
            apply_trigger_word("A sunny park bench.", "ohwx_style"),
            "ohwx_style, A sunny park bench.",
        )
        self.assertEqual(
            apply_trigger_word("ohwx_style, A sunny park bench.", "ohwx_style"),
            "ohwx_style, A sunny park bench.",
        )
        self.assertEqual(
            apply_trigger_word("A portrait of {trigger} in daylight.", "linchar", mode="placeholder"),
            "A portrait of linchar in daylight.",
        )

    def test_bulk_edit_and_safe_path(self) -> None:
        edited = apply_bulk_edit_to_text(
            "A portrait, masterpiece, best quality, looking left.",
            remove_phrases=["masterpiece", "best quality"],
            prepend_trigger="ohwx_char",
        )
        self.assertEqual(edited, "ohwx_char, A portrait, looking left.")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                resolve_safe_path(root, "../secret.txt")

    def test_encode_does_not_modify_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "rgba.png"
            _make_sample_image(img_path, size=(1500, 1000), mode="RGBA")
            before = img_path.read_bytes()
            url = encode_image_for_vlm(img_path, max_image_side=512, image_format="JPEG")
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))
            self.assertEqual(img_path.read_bytes(), before)

    def test_batch_engine_and_resume(self) -> None:
        fake = _FakeVLM()
        with patch("lora_captioner.vlm_client.urllib.request.urlopen", side_effect=fake):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _make_sample_image(root / "a.png", size=(800, 600), mode="RGB")
                _make_sample_image(root / "b.png", size=(800, 600), mode="RGBA")
                write_caption_atomic(root / "b.png", "ohwx_char, existing caption here for resume test.")

                cfg = AppConfig(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1", max_image_side=512)
                opts = CaptionOptions(folder=str(root), preset_id="krea2_character", trigger_word="ohwx_char")
                summary = run_batch(cfg, opts)
                self.assertEqual(summary.total, 2)
                self.assertEqual(summary.done, 1)
                self.assertEqual(summary.skipped, 1)
                self.assertEqual(summary.failed, 0)
                self.assertEqual(fake.call_count, 1)

                a_txt = (root / "a.txt").read_text(encoding="utf-8").strip()
                self.assertTrue(a_txt.startswith("ohwx_char, A medium shot photograph"))
                self.assertNotIn("<think>", a_txt)

                qc = run_qc(root, [root / "a.png", root / "b.png"], trigger_word="ohwx_char")
                self.assertEqual(qc.issue_count, 0)

    def test_web_api_flow(self) -> None:
        from lora_captioner.web.app import (
            BulkEditBody,
            ConfigUpdateBody,
            OpenFolderBody,
            RecaptionOneBody,
            SaveCaptionBody,
            StartJobBody,
        )

        fake = _FakeVLM()
        with patch("lora_captioner.vlm_client.urllib.request.urlopen", side_effect=fake):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "dataset"
                root.mkdir()
                _make_sample_image(root / "01.png", size=(640, 480), mode="RGB")
                _make_sample_image(root / "02.png", size=(640, 480), mode="RGB")
                cfg_path = Path(tmp) / "config.local.json"

                app = create_app(config_path=cfg_path)
                routes = {
                    (tuple(sorted(r.methods or ())), r.path): r.endpoint
                    for r in app.routes
                    if hasattr(r, "endpoint") and hasattr(r, "methods")
                }

                boot = routes[(("GET",), "/api/bootstrap")]()
                self.assertGreaterEqual(len(boot["presets"]), 6)

                page = routes[(("GET",), "/")]()
                self.assertTrue(Path(page.path).exists())
                self.assertIn("LoRA Captioner", Path(page.path).read_text(encoding="utf-8"))

                routes[(("POST",), "/api/config")](
                    ConfigUpdateBody(api_url="http://127.0.0.1:11434/v1", api_key="sk-test-secret", model="mock-vl-1")
                )
                pub_cfg = routes[(("GET",), "/api/config")]()
                self.assertTrue(pub_cfg["has_api_key"])
                self.assertEqual(pub_cfg["api_key"], "****")
                models = routes[(("GET",), "/api/models")](api_url=None, api_key=None)
                self.assertIn("mock-vl-1", models["models"])

                opened = routes[(("POST",), "/api/folder/open")](
                    OpenFolderBody(folder=str(root), trigger_word="linchar")
                )
                self.assertEqual(opened["total"], 2)

                thumb = routes[(("GET",), "/api/thumb")](path="01.png")
                self.assertEqual(thumb.status_code, 200)
                self.assertGreater(len(thumb.body), 100)

                img = routes[(("GET",), "/api/image")](path="01.png")
                self.assertTrue(Path(img.path).exists())

                with self.assertRaises(HTTPException) as ctx:
                    routes[(("GET",), "/api/image")](path="../config.local.json")
                self.assertEqual(ctx.exception.status_code, 403)

                one = routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(
                        rel_path="01.png",
                        preset_id="moss_character",
                        trigger_word="linchar",
                    )
                )
                self.assertTrue(one["item"]["caption"].startswith("linchar, "))

                saved = routes[(("POST",), "/api/caption/save")](
                    SaveCaptionBody(
                        rel_path="02.png",
                        caption="A bright street, masterpiece.",
                        trigger_word="linchar",
                    )
                )
                self.assertIn("missing_trigger", saved["issues"])

                bulk = routes[(("POST",), "/api/bulk-edit")](
                    BulkEditBody(
                        prepend_trigger="linchar",
                        remove_phrases=["masterpiece"],
                        dry_run=False,
                    )
                )
                self.assertEqual(bulk["changed_count"], 1)

                qc = routes[(("GET",), "/api/qc")](
                    trigger_word="linchar",
                    min_chars=20,
                    max_chars=1200,
                )
                self.assertEqual(qc["issue_count"], 0)

                # Verify per-job overrides (including 0 values) apply without mutating global config.
                import time as _time
                before_calls = fake.call_count
                routes[(("POST",), "/api/jobs/start")](
                    StartJobBody(
                        preset_id="moss_character",
                        trigger_word="linchar",
                        overwrite=True,
                        max_image_side=0,
                        temperature=0.0,
                        max_tokens=768,
                        only_rel_paths=["01.png"],
                    )
                )
                for _ in range(50):
                    cur = routes[(("GET",), "/api/jobs/current")]()["job"]
                    if cur and cur["status"] != "running":
                        break
                    _time.sleep(0.05)
                self.assertEqual(cur["status"], "done")
                self.assertEqual(fake.call_count, before_calls + 1)
                last_payload = json.loads(fake.last_request.data.decode("utf-8"))
                self.assertEqual(last_payload["temperature"], 0.0)
                self.assertEqual(last_payload["max_tokens"], 768)
                cfg_after = routes[(("GET",), "/api/config")]()
                self.assertEqual(cfg_after["max_tokens"], 2048)
                self.assertEqual(cfg_after["temperature"], 0.2)

    def test_curation_metrics_resume_matrix_and_export(self) -> None:
        from PIL import ImageDraw

        class _FakeQC:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, req, timeout: int = 120) -> _FakeHTTPResponse:
                self.calls += 1
                payload = json.loads(req.data.decode("utf-8"))
                assert payload["response_format"]["type"] == "json_schema"
                result = {
                    "action_clear": True,
                    "occluded_or_cropped": False,
                    "blur_or_artifact": False,
                    "has_watermark_or_text": False,
                    "framing": "medium",
                    "angle": "top_down",
                    "note": "",
                    "caption": "A medium top-down photograph of a subject on a wooden floor.",
                }
                return _FakeHTTPResponse({"choices": [{"message": {"content": json.dumps(result)}, "finish_reason": "stop"}]})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            sub = root / "set_a"
            sub.mkdir(parents=True)

            # Flat (blurry) image vs sharp striped image
            flat = sub / "flat.png"
            _make_sample_image(flat, size=(800, 600), mode="RGB")
            sharp = sub / "sharp.png"
            img = Image.new("RGB", (800, 600), (20, 20, 20))
            draw = ImageDraw.Draw(img)
            for x in range(0, 800, 12):
                draw.rectangle([x, 0, x + 5, 600], fill=(240, 240, 240))
            img.save(sharp)
            tiny = sub / "tiny.png"
            _make_sample_image(tiny, size=(300, 300), mode="RGB")

            _w, _h, s_flat = compute_image_metrics(flat, norm_max_side=1024)
            _w2, _h2, s_sharp = compute_image_metrics(sharp, norm_max_side=1024)
            self.assertGreater(s_sharp, s_flat)

            # Bucket classification checks (orthogonal decision tree, structured fields only)
            self.assertEqual(
                classify_row({"has_watermark_or_text": False, "occluded_or_cropped": False, "sharpness": 40}, 25.0),
                "train_candidates",
            )
            self.assertEqual(
                classify_row({"has_watermark_or_text": True, "occluded_or_cropped": False, "note": "small corner text", "sharpness": 40}, 25.0),
                "watermark_review",
            )
            self.assertEqual(
                classify_row({"has_watermark_or_text": True, "occluded_or_cropped": False, "note": "居中横跨水印，顶部文字", "sharpness": 40}, 25.0),
                "watermark_review",
            )
            self.assertEqual(
                classify_row(
                    {"has_watermark_or_text": True, "occluded_or_cropped": False, "blur_or_artifact": True, "target_match": True, "sharpness": 40},
                    25.0,
                ),
                "rejected",
            )
            self.assertEqual(
                classify_row(
                    {"has_watermark_or_text": True, "occluded_or_cropped": True, "blur_or_artifact": False, "target_match": True, "sharpness": 40},
                    25.0,
                ),
                "rejected",
            )
            self.assertEqual(
                classify_row(
                    {"has_watermark_or_text": True, "occluded_or_cropped": False, "blur_or_artifact": False, "target_match": False, "sharpness": 40},
                    25.0,
                ),
                "rejected",
            )
            self.assertEqual(
                classify_row(
                    {"has_watermark_or_text": False, "occluded_or_cropped": False, "blur_or_artifact": True, "target_match": True, "sharpness": 80.0},
                    25.0,
                ),
                "needs_review",
            )
            self.assertEqual(
                classify_row(
                    {"has_watermark_or_text": False, "occluded_or_cropped": True, "blur_or_artifact": False, "target_match": True, "sharpness": 80.0},
                    25.0,
                ),
                "needs_review",
            )
            self.assertEqual(
                classify_row(
                    {"has_watermark_or_text": False, "occluded_or_cropped": False, "blur_or_artifact": False, "target_match": False, "sharpness": 80.0},
                    25.0,
                ),
                "target_mismatch",
            )
            self.assertEqual(
                classify_row(
                    {"has_watermark_or_text": False, "occluded_or_cropped": True, "blur_or_artifact": False, "target_match": False, "sharpness": 80.0},
                    25.0,
                ),
                "rejected",
            )
            self.assertEqual(
                selection_path_for_csv(Path(tmp) / "styleA.csv").name,
                "styleA.selection.json",
            )
            self.assertNotEqual(
                selection_path_for_csv(Path(tmp) / "styleA.csv"),
                selection_path_for_csv(Path(tmp) / "styleB.csv"),
            )
            self.assertEqual(
                classify_row({"has_watermark_or_text": True, "occluded_or_cropped": False, "angle": "back", "sharpness": 40}, 25.0),
                "watermark_review",
            )

            csv_path = Path(tmp) / "report.csv"
            sel_path = Path(tmp) / "selection.json"
            export_dir = Path(tmp) / "final"
            cfg = AppConfig(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1")
            opts = CurationOptions(folder=str(root), csv_path=str(csv_path), recursive=True, min_side=512, max_side=1024)

            fake = _FakeQC()
            with patch("lora_captioner.vlm_client.urllib.request.urlopen", side_effect=fake):
                st1 = run_curation_batch(cfg, opts)
                self.assertEqual(st1["done"], 2)
                self.assertEqual(st1["low_res"], 1)
                self.assertEqual(fake.calls, 2)

                # Resume skips already-processed and low_res rows
                st2 = run_curation_batch(cfg, opts)
                self.assertEqual(st2["done"], 0)
                self.assertEqual(st2["skipped"], 3)
                self.assertEqual(fake.calls, 2)

                # Full overwrite resets CSV up front and re-runs all targets (incl. removing stale rows)
                csv_path.write_text(
                    "file,w,h,sharpness,skip,action_clear,occluded_or_cropped,blur_or_artifact,has_watermark_or_text,framing,angle,note,caption\n"
                    "stale_old.png,800,600,50,,true,false,false,false,medium,front,,old\n",
                    encoding="utf-8-sig",
                )
                opts_ov = CurationOptions(
                    folder=str(root),
                    csv_path=str(csv_path),
                    recursive=True,
                    min_side=512,
                    max_side=1024,
                    overwrite=True,
                )
                st3 = run_curation_batch(cfg, opts_ov)
                self.assertEqual(st3["done"], 2)
                self.assertEqual(fake.calls, 4)
                self.assertNotIn("stale_old.png", load_curation_csv(csv_path))

            rows = load_curation_csv(csv_path)
            save_decisions_atomic(sel_path, {"set_a/sharp.png": "train", "set_a/flat.png": "val"})
            decisions = load_decisions(sel_path)
            snap = build_curation_snapshot(root, [flat, sharp, tiny], rows, decisions, sharp_threshold=25.0)
            self.assertEqual(snap["matrix"]["medium"]["top_down"], 2)
            self.assertEqual(snap["bucket_counts"]["train_candidates"], 1)
            self.assertEqual(snap["bucket_counts"]["needs_review"], 1)

            exp = export_selection(root, [flat, sharp, tiny], rows, decisions, export_dir, copy_mode="copy", write_captions=True)
            self.assertEqual(exp["train_count"], 1)
            self.assertEqual(exp["val_count"], 1)
            self.assertTrue((export_dir / "train" / "sharp.png").exists())
            self.assertTrue((export_dir / "train" / "sharp.txt").exists())
            self.assertTrue((export_dir / "val" / "flat.png").exists())

            buckets_dir = Path(tmp) / "buckets"
            b_res = export_buckets(root, [flat, sharp, tiny], rows, buckets_dir, sharp_threshold=25.0, copy_mode="copy")
            self.assertEqual(b_res["total_exported"], 3)
            self.assertTrue((buckets_dir / "train_candidates" / "sharp.png").exists())
            self.assertTrue((buckets_dir / "needs_review" / "flat.png").exists())
            self.assertTrue((buckets_dir / "skipped" / "tiny.png").exists())

    def test_curation_web_api_flow(self) -> None:
        from lora_captioner.web.app import (
            CurationDecisionBody,
            CurationExportBody,
            CurationLoadCsvBody,
            OpenFolderBody,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            (root / "sub").mkdir(parents=True)
            _make_sample_image(root / "sub" / "img1.png", size=(800, 600), mode="RGB")
            csv_path = Path(tmp) / "existing.csv"
            csv_path.write_text(
                "file,w,h,sharpness,skip,action_clear,occluded_or_cropped,blur_or_artifact,has_watermark_or_text,framing,angle,note,caption\n"
                "sub/img1.png,800,600,55.2,,true,false,false,false,full_body,top_down,,A full-body top-down shot.\n",
                encoding="utf-8-sig",
            )
            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root), recursive=True))
            snap = routes[(("POST",), "/api/curation/load-csv")](
                CurationLoadCsvBody(csv_path=str(csv_path), sharp_threshold=25.0)
            )
            self.assertEqual(snap["checked_count"], 1)
            self.assertEqual(snap["bucket_counts"]["train_candidates"], 1)

            dec = routes[(("POST",), "/api/curation/decision")](
                CurationDecisionBody(rel_paths=["sub/img1.png"], decision="train")
            )
            self.assertEqual(dec["decision_counts"]["train"], 1)

            out_dir = Path(tmp) / "exported"
            exp = routes[(("POST",), "/api/curation/export")](
                CurationExportBody(dataset_out=str(out_dir), copy_mode="copy", write_captions=True)
            )
            self.assertEqual(exp["train_count"], 1)
            self.assertTrue((out_dir / "train" / "img1.png").exists())
            self.assertTrue((out_dir / "train" / "img1.txt").exists())

    def test_curation_start_endpoint(self) -> None:
        import time as _time

        from lora_captioner.web.app import (
            ConfigUpdateBody,
            CurationStartBody,
            OpenFolderBody,
        )

        class _FakeQC:
            def __call__(self, req, timeout: int = 120) -> _FakeHTTPResponse:
                result = {
                    "action_clear": True,
                    "target_match": True,
                    "target_score": 5,
                    "match_reason": "Clear match",
                    "occluded_or_cropped": False,
                    "blur_or_artifact": False,
                    "has_watermark_or_text": False,
                    "framing": "medium",
                    "angle": "front",
                    "note": "",
                    "caption": "A medium front-angle photograph.",
                }
                return _FakeHTTPResponse(
                    {"choices": [{"message": {"content": json.dumps(result)}, "finish_reason": "stop"}]}
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir(parents=True)
            _make_sample_image(root / "img1.png", size=(800, 600), mode="RGB")
            csv_path = Path(tmp) / "run.csv"
            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            routes[(("POST",), "/api/config")](
                ConfigUpdateBody(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1")
            )
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root), recursive=False))

            with patch("lora_captioner.vlm_client.urllib.request.urlopen", side_effect=_FakeQC()):
                routes[(("POST",), "/api/curation/start")](
                    CurationStartBody(
                        csv_path=str(csv_path),
                        min_side=512,
                        max_side=0,
                        sharp_threshold=25.0,
                        max_tokens=1024,
                        overwrite=True,
                    )
                )
                cur = None
                for _ in range(50):
                    cur = routes[(("GET",), "/api/curation/job")]()["job"]
                    if cur and cur["status"] != "running":
                        break
                    _time.sleep(0.05)

            self.assertIsNotNone(cur)
            self.assertEqual(cur["status"], "done")
            self.assertEqual(cur["done"], 1)
            self.assertEqual(cur["failed"], 0)
            self.assertTrue(csv_path.exists())

    def test_backend_i18n_and_review_gallery_lang(self) -> None:
        from lora_captioner.i18n import get_lang, parse_lang, reset_lang, set_lang, tr
        from scripts import build_review_gallery as brg

        self.assertEqual(get_lang(), "en")
        self.assertEqual(tr("Hello", "你好"), "Hello")
        self.assertEqual(parse_lang("zh-CN"), "zh-CN")
        self.assertEqual(parse_lang("zh-TW,zh;q=0.9,en;q=0.8"), "zh-CN")
        self.assertEqual(parse_lang("en-US"), "en")
        tok = set_lang("zh-CN")
        try:
            self.assertEqual(tr("Hello", "你好"), "你好")
        finally:
            reset_lang(tok)
        self.assertEqual(get_lang(), "en")

        self.assertEqual(brg.output_html_filename("en"), "review_gallery.html")
        self.assertEqual(brg.output_html_filename("zh"), "review_gallery_zh.html")
        sample_items = [
            {
                "file": "a.png",
                "w": 1024,
                "h": 1024,
                "res_key": "1024x1024",
                "res_group_count": 1,
                "sharpness": 50.0,
                "has_wm": False,
                "occluded": False,
                "framing": "medium",
                "angle": "front",
                "note": "",
                "caption": "A medium front shot.",
                "bucket": "train_candidates",
                "src": "train_candidates/a.png",
            }
        ]
        meta = {"csv_name": "report.csv", "sharp_threshold": 25.0}
        html_en = brg.build_html(sample_items, meta, lang="en")
        html_zh = brg.build_html(sample_items, meta, lang="zh")
        self.assertIn('<html lang="en">', html_en)
        self.assertIn("LoRA Dataset Review Gallery", html_en)
        self.assertIn('<html lang="zh-CN">', html_zh)
        self.assertIn("LoRA 数据集人工点选台", html_zh)

    def test_delete_image_endpoint(self) -> None:
        from fastapi import HTTPException
        from lora_captioner.web.app import (
            CurationDecisionBody,
            CurationLoadCsvBody,
            DeleteImageBody,
            OpenFolderBody,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            (root / "sub").mkdir(parents=True)
            img1 = root / "sub" / "img1.png"
            _make_sample_image(img1, size=(800, 600), mode="RGB")
            txt1 = img1.with_suffix(".txt")
            txt1.write_text("sample caption\n", encoding="utf-8")
            note_file = root / "keep.txt"
            note_file.write_text("not an image\n", encoding="utf-8")

            csv_path = Path(tmp) / "existing.csv"
            csv_path.write_text(
                "file,w,h,sharpness,skip,action_clear,occluded_or_cropped,blur_or_artifact,has_watermark_or_text,framing,angle,note,caption\n"
                "sub/img1.png,800,600,55.2,,true,false,false,false,full_body,top_down,,A shot.\n",
                encoding="utf-8-sig",
            )
            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root), recursive=True))
            routes[(("POST",), "/api/curation/load-csv")](
                CurationLoadCsvBody(csv_path=str(csv_path), sharp_threshold=25.0)
            )
            routes[(("POST",), "/api/curation/decision")](
                CurationDecisionBody(rel_paths=["sub/img1.png"], decision="train")
            )

            with self.assertRaises(HTTPException) as ctx_trav:
                routes[(("POST",), "/api/image/delete")](DeleteImageBody(rel_path="../existing.csv"))
            self.assertEqual(ctx_trav.exception.status_code, 403)

            with self.assertRaises(HTTPException) as ctx_nonimg:
                routes[(("POST",), "/api/image/delete")](DeleteImageBody(rel_path="keep.txt"))
            self.assertEqual(ctx_nonimg.exception.status_code, 400)

            res = routes[(("POST",), "/api/image/delete")](DeleteImageBody(rel_path="sub/img1.png"))
            self.assertTrue(res["ok"])
            self.assertTrue(res["deleted_sidecar"])
            self.assertTrue(res["csv_cleaned"])
            self.assertTrue(res["decision_cleaned"])
            self.assertFalse(img1.exists())
            self.assertFalse(txt1.exists())
            self.assertTrue(note_file.exists())
            self.assertEqual(load_curation_csv(csv_path), {})

    def test_saved_prompts_and_csv_meta(self) -> None:
        from lora_captioner.curation import meta_path_for_csv, save_curation_meta_atomic
        from lora_captioner.web.app import ConfigUpdateBody, CurationLoadCsvBody, OpenFolderBody

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            _make_sample_image(root / "a.png", size=(640, 640), mode="RGB")
            csv_path = Path(tmp) / "report_theme.csv"
            csv_path.write_text(
                "file,w,h,sharpness,skip,action_clear,occluded_or_cropped,blur_or_artifact,has_watermark_or_text,framing,angle,note,caption\n"
                "a.png,640,640,40.0,,true,false,false,false,medium,front,,A shot.\n",
                encoding="utf-8-sig",
            )
            save_curation_meta_atomic(
                csv_path,
                {"preset_id": "custom", "extra_prompt": "keep natural lighting", "updated_at": "2026-12-26T00:00:00"},
            )
            self.assertTrue(meta_path_for_csv(csv_path).exists())

            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            saved = routes[(("POST",), "/api/config")](
                ConfigUpdateBody(
                    curation_saved_prompts=[
                        {"id": "t1", "name": "自然光", "preset_id": "custom", "extra_prompt": "natural light"},
                        {"id": "t1", "name": "", "preset_id": "action_pose", "extra_prompt": "second prompt text"},
                        {"id": "empty", "name": "skip", "preset_id": "custom", "extra_prompt": "   "},
                    ],
                    batch_saved_extra_instructions=[
                        {"id": "e1", "name": "Focus Lighting", "extra_instructions": "Focus on lighting and clothing."},
                        {"id": "e1", "name": "", "extra_instructions": "Do not mention hair color or eye color."},
                        {"id": "e_empty", "name": "skip", "extra_instructions": "   "},
                    ],
                )
            )
            self.assertEqual(len(saved["curation_saved_prompts"]), 2)
            self.assertEqual(saved["curation_saved_prompts"][0]["id"], "t1")
            self.assertEqual(saved["curation_saved_prompts"][1]["id"], "t1_2")
            self.assertTrue(saved["curation_saved_prompts"][1]["name"])
            self.assertEqual(len(saved["batch_saved_extra_instructions"]), 2)
            self.assertEqual(saved["batch_saved_extra_instructions"][0]["id"], "e1")
            self.assertEqual(saved["batch_saved_extra_instructions"][0]["name"], "Focus Lighting")
            self.assertEqual(saved["batch_saved_extra_instructions"][1]["id"], "e1_2")
            self.assertTrue(saved["batch_saved_extra_instructions"][1]["name"])
            cfg_reloaded = routes[(("GET",), "/api/config")]()
            self.assertEqual(len(cfg_reloaded["batch_saved_extra_instructions"]), 2)

            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root), recursive=False))
            snap = routes[(("POST",), "/api/curation/load-csv")](
                CurationLoadCsvBody(csv_path=str(csv_path))
            )
            self.assertEqual(snap["meta"]["preset_id"], "custom")
            self.assertEqual(snap["meta"]["extra_prompt"], "keep natural lighting")

    def test_local_presets_crud_and_api(self) -> None:
        from fastapi import HTTPException
        from lora_captioner.presets import (
            delete_local_preset,
            list_presets_with_meta,
            upsert_local_preset,
        )
        from lora_captioner.web.app import UpsertPresetBody

        with tempfile.TemporaryDirectory() as tmp:
            presets_path = Path(tmp) / "presets.local.json"
            cfg_path = Path(tmp) / "config.local.json"

            # Reject invalid ID / empty prompt
            with self.assertRaises(ValueError):
                upsert_local_preset({"id": "bad id!", "name": "Bad", "system_prompt": "x"}, extra_path=presets_path)
            with self.assertRaises(ValueError):
                upsert_local_preset({"id": "ok_id", "name": "Empty", "system_prompt": "   "}, extra_path=presets_path)
            # Refuse deleting pure built-in
            with self.assertRaises(ValueError):
                delete_local_preset("krea2_character", extra_path=presets_path)

            app = create_app(config_path=cfg_path, presets_path=presets_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            # Create custom preset via API
            created = routes[(("POST",), "/api/presets")](
                UpsertPresetBody(
                    id="film_portrait",
                    name="Custom · Film Portrait",
                    model_family="krea2",
                    category="character",
                    description="Warm film portrait",
                    system_prompt="Write a natural caption.",
                )
            )
            self.assertEqual(created["preset"]["id"], "film_portrait")
            self.assertTrue(presets_path.exists())
            by_id = {p["id"]: p for p in created["presets"]}
            self.assertEqual(by_id["film_portrait"]["source"], "custom")
            self.assertEqual(by_id["krea2_character"]["source"], "builtin")

            # Override built-in preset locally and restore on delete
            overridden = routes[(("POST",), "/api/presets")](
                UpsertPresetBody(
                    id="krea2_character",
                    name="My Krea2 Char",
                    system_prompt="Override system prompt.",
                )
            )
            by_id2 = {p["id"]: p for p in overridden["presets"]}
            self.assertEqual(by_id2["krea2_character"]["source"], "override")
            self.assertEqual(by_id2["krea2_character"]["name"], "My Krea2 Char")

            restored = routes[(("DELETE",), "/api/presets/{preset_id}")]("krea2_character")
            self.assertEqual(restored["outcome"], "restored_builtin")
            by_id3 = {p["id"]: p for p in restored["presets"]}
            self.assertEqual(by_id3["krea2_character"]["source"], "builtin")

            # Delete custom preset
            deleted = routes[(("DELETE",), "/api/presets/{preset_id}")]("film_portrait")
            self.assertEqual(deleted["outcome"], "deleted")
            self.assertNotIn("film_portrait", {p["id"] for p in list_presets_with_meta(presets_path)})

            # Deleting missing custom preset raises 404
            with self.assertRaises(HTTPException) as ctx_404:
                routes[(("DELETE",), "/api/presets/{preset_id}")]("nonexistent_preset")
            self.assertEqual(ctx_404.exception.status_code, 404)

    def test_lora_metadata_web_api_flow(self) -> None:
        import struct
        from lora_captioner.web.app import (
            LoraGenerateMetaBody,
            LoraInspectBody,
            LoraSaveMetaBody,
            LoraScanBody,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loras = root / "loras"
            loras.mkdir()
            payload = b"\x01" * (4 * 8 * 2)
            hdr = {
                "__metadata__": {
                    "modelspec.architecture": "Krea-2/lora",
                    "modelspec.hash_sha256": "0xdeadbeef",
                    "ot_config": '{"transformer":{"model_name":"/path/to/base.safetensors"}}',
                    "ss_datasets": '[{"subsets":[{"image_dir":"/home/user/data"}]}]',
                },
                "blocks.0.attn.lora_A.weight": {
                    "dtype": "BF16",
                    "shape": [64, 12],
                    "data_offsets": [0, len(payload)],
                },
            }
            hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            hb += b" " * ((-len(hb)) % 8)
            st = loras / "sample.safetensors"
            st.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)

            train_dir = root / "train"
            train_dir.mkdir()
            (train_dir / "a.txt").write_text("my_trig, a photo of a room.\n", encoding="utf-8")
            (train_dir / "b.txt").write_text("my_trig, a photo of a chair.\n", encoding="utf-8")

            app = create_app(config_path=root / "config.local.json")
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            scan = routes[(("POST",), "/api/lora/scan")](LoraScanBody(path=str(loras)))
            self.assertEqual(scan["total"], 1)
            self.assertTrue(scan["items"][0]["has_embedded_config"])
            self.assertEqual(sorted(scan["items"][0]["embedded_config_keys"]), ["ot_config", "ss_datasets"])
            self.assertFalse(scan["items"][0]["has_trigger"])

            insp = routes[(("POST",), "/api/lora/inspect")](LoraInspectBody(path=str(st)))
            self.assertEqual(insp["detected_ranks"], [64])

            gen = routes[(("POST",), "/api/lora/generate-meta")](
                LoraGenerateMetaBody(
                    lora_path=str(st),
                    dataset=str(train_dir),
                    trainer="ai-toolkit",
                    use_vlm=False,
                )
            )
            self.assertEqual(gen["trigger_word"], "my_trig")
            self.assertEqual(gen["caption_count"], 2)
            self.assertEqual(gen["val_images"], 0)
            self.assertFalse(gen["used_vlm"])

            # Verify extra_instructions reaches VLM prompt payload (and is omitted when blank)
            captured_prompts: list[str] = []

            def _fake_meta_vlm(req, timeout: int = 120) -> _FakeHTTPResponse:
                body = json.loads(req.data.decode("utf-8"))
                captured_prompts.append(body["messages"][0]["content"][0]["text"])
                return _FakeHTTPResponse(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "title": "Sample LoRA",
                                            "description": "Emphasizes lighting and fabric textures.",
                                            "usage_hint": "Use my_trig with lighting cues.",
                                        }
                                    )
                                }
                            }
                        ]
                    }
                )

            from lora_captioner.web.app import ConfigUpdateBody
            from lora_captioner.lora_metadata import build_parser as _build_meta_parser

            routes[(("POST",), "/api/config")](
                ConfigUpdateBody(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1")
            )
            with patch("lora_captioner.lora_metadata.urllib.request.urlopen", side_effect=_fake_meta_vlm):
                gen_no_extra = routes[(("POST",), "/api/lora/generate-meta")](
                    LoraGenerateMetaBody(
                        lora_path=str(st),
                        dataset=str(train_dir),
                        use_vlm=True,
                        extra_instructions="   ",
                    )
                )
                gen_with_extra = routes[(("POST",), "/api/lora/generate-meta")](
                    LoraGenerateMetaBody(
                        lora_path=str(st),
                        dataset=str(train_dir),
                        use_vlm=True,
                        extra_instructions="Emphasize fabric textures and rim lighting.",
                    )
                )
            self.assertTrue(gen_no_extra["used_vlm"])
            self.assertTrue(gen_with_extra["used_vlm"])
            self.assertNotIn("Additional user focus instructions", captured_prompts[0])
            self.assertIn("Additional user focus instructions", captured_prompts[1])
            self.assertIn("Emphasize fabric textures and rim lighting.", captured_prompts[1])
            parsed_cli = _build_meta_parser().parse_args(
                [str(st), "--extra-instructions", "Focus on camera angle."]
            )
            self.assertEqual(parsed_cli.extra_instructions, "Focus on camera angle.")

            # Verify bootstrap exposes default rules and Metadata Settings overrides reach VLM payload
            boot = routes[(("GET",), "/api/bootstrap")]()
            self.assertIn("Rules:", boot["meta_default_rules"])

            val_dir = root / "val_meta_test"
            val_dir.mkdir()
            _make_sample_image(val_dir / "v1.png", size=(64, 64), mode="RGB")
            (val_dir / "v1.txt").write_text("my_trig, validation caption text here.\n", encoding="utf-8")

            captured_payloads: list[dict] = []

            def _fake_meta_vlm_capture(req, timeout: int = 120) -> _FakeHTTPResponse:
                body = json.loads(req.data.decode("utf-8"))
                captured_payloads.append(body)
                return _FakeHTTPResponse(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "title": "Sample LoRA",
                                            "description": "Test summary.",
                                            "usage_hint": "Use my_trig.",
                                        }
                                    )
                                }
                            }
                        ]
                    }
                )

            with patch("lora_captioner.lora_metadata.urllib.request.urlopen", side_effect=_fake_meta_vlm_capture):
                gen_cfg = routes[(("POST",), "/api/lora/generate-meta")](
                    LoraGenerateMetaBody(
                        lora_path=str(st),
                        dataset=str(train_dir),
                        val_dataset=str(val_dir),
                        use_vlm=True,
                        temperature=0.45,
                        max_tokens=2048,
                        output_language="zh-CN",
                        title_max_chars=40,
                        description_sentences="4-5",
                        usage_hint_sentences="2-3",
                        caption_max_chars=12,
                        include_val_captions=True,
                        include_val_images=True,
                        default_author="demo_author",
                        default_license="MIT",
                        default_recommended_weight="0.85",
                    )
                )
            self.assertEqual(gen_cfg["val_caption_count"], 1)
            self.assertEqual(gen_cfg["sample_count"], 1)
            self.assertEqual(gen_cfg["extra_kv"]["modelspec.author"], "demo_author")
            self.assertEqual(gen_cfg["extra_kv"]["modelspec.license"], "MIT")
            self.assertEqual(gen_cfg["recommended_weight"], "0.85")
            last_body = captured_payloads[-1]
            self.assertEqual(last_body["temperature"], 0.45)
            self.assertEqual(last_body["max_tokens"], 2048)
            last_text = last_body["messages"][0]["content"][0]["text"]
            self.assertIn("Simplified Chinese", last_text)
            self.assertIn("<= 40 chars", last_text)
            self.assertIn("4-5 clear Simplified Chinese sentences", last_text)
            self.assertIn("2-3 actionable Simplified Chinese sentences", last_text)
            self.assertIn("Representative validation captions:", last_text)
            self.assertIn("my_trig, val", last_text)
            self.assertNotIn("validation caption text", last_text)

            with patch("lora_captioner.lora_metadata.urllib.request.urlopen", side_effect=_fake_meta_vlm_capture):
                routes[(("POST",), "/api/lora/generate-meta")](
                    LoraGenerateMetaBody(
                        lora_path=str(st),
                        dataset=str(train_dir),
                        use_vlm=True,
                        custom_prompt_rules="CUSTOM_RULE_MARKER: keep it ultra brief.",
                    )
                )
            self.assertIn("CUSTOM_RULE_MARKER: keep it ultra brief.", captured_payloads[-1]["messages"][0]["content"][0]["text"])

            saved = routes[(("POST",), "/api/lora/save-meta")](
                LoraSaveMetaBody(
                    lora_path=str(st),
                    updates={
                        "modelspec.title": "My Test LoRA",
                        "modelspec.description": "Test description.",
                        "trigger_word": "my_trig",
                        "modelspec.hash_sha256": "0xBAD",  # must be ignored (protected)
                    },
                    delete_keys=["ot_config", "ss_datasets", "modelspec.hash_sha256"],
                )
            )
            self.assertTrue(saved["ok"])
            meta = saved["metadata"]
            self.assertEqual(meta["modelspec.title"], "My Test LoRA")
            self.assertEqual(meta["trigger_word"], "my_trig")
            self.assertEqual(meta["modelspec.hash_sha256"], "0xdeadbeef")
            self.assertNotIn("ot_config", meta)
            self.assertNotIn("ss_datasets", meta)

            raw = st.read_bytes()
            hl = struct.unpack("<Q", raw[:8])[0]
            self.assertEqual(raw[8 + hl :], payload)

            # Auto-match workspace & dataset train/val by LoRA stem + trigger word
            from lora_captioner.web.app import LoraAutoMatchBody, LoraCheckPathsBody, LoraRefreshBody
            ws_root = root / "workspace"
            ds_root = root / "datasets_final"
            ws_match = ws_root / "my_trig_run"
            (ws_match / "config").mkdir(parents=True)
            (ws_match / "config" / "run.json").write_text("{}", encoding="utf-8")
            (ws_match / "samples").mkdir(parents=True)
            _make_sample_image(ws_match / "samples" / "s1.png", size=(64, 64), mode="RGB")
            (ws_root / "other_unrelated").mkdir(parents=True)
            ds_match = ds_root / "my_trig"
            (ds_match / "train").mkdir(parents=True)
            (ds_match / "val").mkdir(parents=True)
            (ds_root / "other_ds").mkdir(parents=True)
            _make_sample_image(train_dir / "a.png", size=(64, 64), mode="RGB")

            checked = routes[(("POST",), "/api/lora/check-paths")](
                LoraCheckPathsBody(
                    workspace=str(ws_match),
                    dataset=str(train_dir),
                    val_dataset=str(root / "does_not_exist"),
                    samples_dir=str(ws_match / "samples"),
                    workspace_root=str(ws_root),
                    datasets_root=str(ds_match / "val"),  # exists but empty (no subdirs)
                )
            )
            self.assertEqual(checked["workspace"]["state"], "ok")
            self.assertEqual(checked["workspace"]["config_name"], "run.json")
            self.assertTrue(checked["workspace"]["has_samples"])
            self.assertEqual(checked["dataset"]["state"], "ok")
            self.assertEqual(checked["dataset"]["image_count"], 1)
            self.assertEqual(checked["dataset"]["caption_count"], 2)
            self.assertEqual(checked["val_dataset"]["state"], "missing")
            self.assertEqual(checked["samples_dir"]["state"], "ok")
            self.assertEqual(checked["samples_dir"]["sample_count"], 1)
            self.assertEqual(checked["workspace_root"]["state"], "ok")
            self.assertEqual(checked["workspace_root"]["subdir_count"], 2)
            self.assertEqual(checked["datasets_root"]["state"], "warn")
            self.assertEqual(checked["datasets_root"]["subdir_count"], 0)

            # pick_sample_images treats max_samples=0 as all images (matching check-paths count)
            from lora_captioner.lora_metadata import pick_sample_images
            _make_sample_image(ws_match / "samples" / "s2.png", size=(64, 64), mode="RGB")
            sub_s = ws_match / "samples" / "prompt_2"
            sub_s.mkdir(parents=True)
            _make_sample_image(sub_s / "s3.png", size=(64, 64), mode="RGB")
            self.assertEqual(len(pick_sample_images(ws_match / "samples", max_samples=0)), 1)
            sub_s1 = ws_match / "samples" / "prompt_1"
            sub_s1.mkdir(parents=True)
            _make_sample_image(sub_s1 / "s1a.png", size=(64, 64), mode="RGB")
            _make_sample_image(sub_s1 / "s1b.png", size=(64, 64), mode="RGB")
            self.assertEqual(len(pick_sample_images(ws_match / "samples", max_samples=0)), 3)
            self.assertEqual(len(pick_sample_images(ws_match / "samples", max_samples=1)), 1)
            self.assertEqual(len(pick_sample_images(ws_match / "samples", max_samples=2)), 2)

            matched = routes[(("POST",), "/api/lora/auto-match")](
                LoraAutoMatchBody(
                    lora_path=str(st),
                    workspace_root=str(ws_root),
                    datasets_root=str(ds_root),
                )
            )
            self.assertEqual(matched["workspace"], str(ws_match.resolve()))
            self.assertEqual(matched["samples_dir"], str((ws_match / "samples").resolve()))
            self.assertEqual(matched["dataset"], str((ds_match / "train").resolve()))
            self.assertEqual(matched["val_dataset"], str((ds_match / "val").resolve()))

            # Refresh removes missing entries and picks up newly added .safetensors files
            added_st = loras / "added.safetensors"
            added_st.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)
            missing_st = loras / "gone.safetensors"
            refreshed = routes[(("POST",), "/api/lora/refresh")](
                LoraRefreshBody(
                    paths=[str(st), str(missing_st)],
                    scan_paths=[str(loras)],
                    recursive=True,
                )
            )
            self.assertEqual(refreshed["total"], 2)
            self.assertEqual(refreshed["removed_count"], 1)
            self.assertEqual(refreshed["added_count"], 1)
            refreshed_names = [it["name"] for it in refreshed["items"]]
            self.assertEqual(refreshed_names, ["sample.safetensors", "added.safetensors"])

    def test_curation_report_naming_cjk_and_increment(self) -> None:
        from lora_captioner.curation import default_curation_paths, folder_slug, next_curation_csv_path

        with tempfile.TemporaryDirectory() as tmp:
            reports = Path(tmp) / "reports"
            reports.mkdir()
            folder = Path(tmp) / "raw" / "demo_dataset"
            folder.mkdir(parents=True)

            csv1, _ = default_curation_paths(folder, reports_dir=reports)
            self.assertEqual(csv1.name, "curation_report_demo_dataset_1.csv")
            csv1.write_text("", encoding="utf-8")

            csv2 = next_curation_csv_path(folder, reports_dir=reports)
            self.assertEqual(csv2.name, "curation_report_demo_dataset_2.csv")
            csv2.write_text("", encoding="utf-8")

            latest, _ = default_curation_paths(folder, reports_dir=reports)
            self.assertEqual(latest.name, "curation_report_demo_dataset_2.csv")
            self.assertEqual(next_curation_csv_path(folder, reports_dir=reports).name, "curation_report_demo_dataset_3.csv")

            # Legacy hash-named report is still reused when no numbered report exists
            folder2 = Path(tmp) / "raw" / "sample_set"
            folder2.mkdir(parents=True)
            legacy = reports / f"curation_{folder_slug(folder2)}.csv"
            legacy.write_text("", encoding="utf-8")
            got, _ = default_curation_paths(folder2, reports_dir=reports)
            self.assertEqual(got, legacy)

    def test_export_overwrite_confirm_and_safety_guards(self) -> None:
        from fastapi import HTTPException
        from lora_captioner.curation import validate_overwrite_target
        from lora_captioner.web.app import (
            CurationDecisionBody,
            CurationExportBody,
            CurationExportBucketsBody,
            CurationLoadCsvBody,
            OpenFolderBody,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            img1 = root / "img1.png"
            _make_sample_image(img1, size=(800, 600), mode="RGB")

            csv_path = Path(tmp) / "report.csv"
            csv_path.write_text(
                "file,w,h,sharpness,skip,action_clear,occluded_or_cropped,blur_or_artifact,has_watermark_or_text,framing,angle,note,caption\n"
                "img1.png,800,600,55.2,,true,false,false,false,full_body,front,,A front shot.\n",
                encoding="utf-8-sig",
            )
            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root), recursive=True))
            routes[(("POST",), "/api/curation/load-csv")](
                CurationLoadCsvBody(csv_path=str(csv_path), sharp_threshold=25.0)
            )
            routes[(("POST",), "/api/curation/decision")](
                CurationDecisionBody(rel_paths=["img1.png"], decision="train")
            )

            # Train/Val export conflict returns 409, then overwrite=True clears stale files in train/ and val/
            split_out = Path(tmp) / "final_set"
            (split_out / "train").mkdir(parents=True)
            (split_out / "val").mkdir(parents=True)
            stale_train = split_out / "train" / "stale.png"
            stale_val = split_out / "val" / "stale_val.png"
            stale_train.write_bytes(b"old")
            stale_val.write_bytes(b"old")

            with self.assertRaises(HTTPException) as ctx:
                routes[(("POST",), "/api/curation/export")](
                    CurationExportBody(dataset_out=str(split_out), overwrite=False)
                )
            self.assertEqual(ctx.exception.status_code, 409)
            self.assertEqual(ctx.exception.detail["code"], "export_exists")
            self.assertEqual(len(ctx.exception.detail["conflicts"]), 2)
            self.assertTrue(stale_train.exists())

            exp = routes[(("POST",), "/api/curation/export")](
                CurationExportBody(dataset_out=str(split_out), overwrite=True)
            )
            self.assertEqual(exp["train_count"], 1)
            self.assertEqual(exp["val_count"], 0)
            self.assertFalse(stale_train.exists())
            self.assertFalse((split_out / "val").exists())
            self.assertTrue((split_out / "train" / "img1.png").exists())

            # Bucket export: scoped overwrite keeps unselected/legacy dirs intact
            buckets_out = Path(tmp) / "review_set"
            (buckets_out / "train_candidates").mkdir(parents=True)
            (buckets_out / "legacy_bucket").mkdir(parents=True)
            (buckets_out / "watermark_review").mkdir(parents=True)
            stale_cand = buckets_out / "train_candidates" / "old.png"
            keep_legacy = buckets_out / "legacy_bucket" / "keep.png"
            keep_wm = buckets_out / "watermark_review" / "keep_wm.png"
            stale_cand.write_bytes(b"old")
            keep_legacy.write_bytes(b"keep")
            keep_wm.write_bytes(b"keep")

            with self.assertRaises(HTTPException) as ctx_b:
                routes[(("POST",), "/api/curation/export-buckets")](
                    CurationExportBucketsBody(
                        out_dir=str(buckets_out),
                        only_buckets=["train_candidates"],
                        overwrite=False,
                        clean_all=False,
                    )
                )
            self.assertEqual(ctx_b.exception.status_code, 409)
            self.assertEqual(len(ctx_b.exception.detail["conflicts"]), 1)

            b_res = routes[(("POST",), "/api/curation/export-buckets")](
                CurationExportBucketsBody(
                    out_dir=str(buckets_out),
                    only_buckets=["train_candidates"],
                    overwrite=True,
                    clean_all=False,
                )
            )
            self.assertEqual(b_res["total_exported"], 1)
            self.assertFalse(stale_cand.exists())
            self.assertTrue(keep_legacy.exists())
            self.assertTrue(keep_wm.exists())
            self.assertTrue((buckets_out / "train_candidates" / "img1.png").exists())

            # clean_all=True clears entire output folder including legacy/unselected dirs
            routes[(("POST",), "/api/curation/export-buckets")](
                CurationExportBucketsBody(
                    out_dir=str(buckets_out),
                    only_buckets=["train_candidates"],
                    overwrite=True,
                    clean_all=True,
                )
            )
            self.assertFalse(keep_legacy.exists())
            self.assertFalse(keep_wm.exists())
            self.assertTrue((buckets_out / "train_candidates" / "img1.png").exists())

            # Append mode on Train/Val preserves existing files (even with overwrite=True) and auto-renames image + .txt
            exp_app = routes[(("POST",), "/api/curation/export")](
                CurationExportBody(dataset_out=str(split_out), overwrite=True, append=True)
            )
            self.assertTrue(exp_app["append"])
            self.assertEqual(exp_app["train_count"], 1)
            self.assertTrue((split_out / "train" / "img1.png").exists())
            self.assertTrue((split_out / "train" / "img1_2.png").exists())
            self.assertTrue((split_out / "train" / "img1_2.txt").exists())

            # Append mode on bucket export preserves existing files (even with overwrite=True, clean_all=True) and auto-renames
            sentinel = buckets_out / "keep_other.txt"
            sentinel.write_text("stay", encoding="utf-8")
            b_app = routes[(("POST",), "/api/curation/export-buckets")](
                CurationExportBucketsBody(
                    out_dir=str(buckets_out),
                    only_buckets=["train_candidates"],
                    overwrite=True,
                    clean_all=True,
                    append=True,
                )
            )
            self.assertTrue(b_app["append"])
            self.assertEqual(b_app["total_exported"], 1)
            self.assertTrue(sentinel.exists())
            self.assertTrue((buckets_out / "train_candidates" / "img1.png").exists())
            self.assertTrue((buckets_out / "train_candidates" / "img1_2.png").exists())

            # Safety guards reject source root, parent of source root, and protected dirs
            prot = Path(tmp) / "protected_root"
            prot.mkdir()
            with self.assertRaises(ValueError):
                validate_overwrite_target(root, source_root=root)
            with self.assertRaises(ValueError):
                validate_overwrite_target(Path(tmp), source_root=root)
            with self.assertRaises(ValueError):
                validate_overwrite_target(prot, source_root=root, protected_dirs=(prot,))

            # Unsafe target returns 400 directly instead of prompting overwrite
            (root / "train").mkdir()
            (root / "train" / "nested.png").write_bytes(b"src")
            with self.assertRaises(HTTPException) as ctx_safe:
                routes[(("POST",), "/api/curation/export")](
                    CurationExportBody(dataset_out=str(root), overwrite=False)
                )
            self.assertEqual(ctx_safe.exception.status_code, 400)

    def test_best_subdir_match_prefers_matching_version(self) -> None:
        from lora_captioner.web.app import _best_subdir_match, _match_tokens

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d_base = root / "demo_char"
            d_v2 = root / "demo_char_v2"
            d_v3 = root / "demo_char_v3"
            for d in (d_base, d_v2, d_v3):
                d.mkdir()

            self.assertEqual(
                _best_subdir_match(root, _match_tokens("demo_char_v2"), raw_query="demo_char_v2"),
                d_v2,
            )
            self.assertEqual(
                _best_subdir_match(root, _match_tokens("demo_char_v2_step500"), raw_query="demo_char_v2_step500"),
                d_v2,
            )
            self.assertEqual(
                _best_subdir_match(root, _match_tokens("demo_char"), raw_query="demo_char"),
                d_base,
            )
            # Version token alone must not match an unrelated subject folder.
            self.assertIsNone(
                _best_subdir_match(root, _match_tokens("other_v2"), raw_query="other_v2")
            )

    def test_save_curation_csv_atomic_retries_permission_error(self) -> None:
        import os as _os
        from lora_captioner.curation import save_curation_csv_atomic

        real_replace = _os.replace
        calls = {"n": 0}

        def flaky_replace(src, dst):
            calls["n"] += 1
            if calls["n"] < 3:
                raise PermissionError(5, "Access is denied")
            return real_replace(src, dst)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "report.csv"
            with patch("lora_captioner.curation.os.replace", side_effect=flaky_replace):
                save_curation_csv_atomic(csv_path, [{"file": "demo.jpg", "w": 1024, "h": 1024, "sharpness": 50.0}])
            self.assertEqual(calls["n"], 3)
            rows = load_curation_csv(csv_path)
            self.assertIn("demo.jpg", rows)

    def test_cancelled_items_do_not_advance_completed_progress(self) -> None:
        import threading
        from lora_captioner.curation import CurationOptions, run_curation_batch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            root.mkdir()
            for i in range(3):
                _make_sample_image(root / f"{i}.png", size=(640, 480), mode="RGB")
            cfg = AppConfig(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1")
            cancel = threading.Event()
            cancel.set()
            seen: list[tuple[str, int, int]] = []

            run_curation_batch(
                cfg=cfg,
                options=CurationOptions(folder=str(root), csv_path=str(Path(tmp) / "r.csv"), min_side=512, concurrency=1),
                cancel_event=cancel,
                progress_cb=lambda res, done_n, total_n: seen.append((res.status, done_n, total_n)),
            )
            self.assertEqual(len(seen), 3)
            self.assertTrue(all(st == "cancelled" and d == 0 and tot == 3 for st, d, tot in seen))

            b_seen: list[tuple[str, int, int]] = []
            run_batch(
                cfg=cfg,
                options=CaptionOptions(folder=str(root), preset_id="moss_character", concurrency=1),
                cancel_event=cancel,
                progress_cb=lambda res, done_n, total_n: b_seen.append((res.status, done_n, total_n)),
            )
            self.assertEqual(len(b_seen), 3)
            self.assertTrue(all(st == "cancelled" and d == 0 and tot == 3 for st, d, tot in b_seen))

    def test_manual_bucket_override_classification_and_api(self) -> None:
        from fastapi import HTTPException
        from lora_captioner.curation import (
            classify_row,
            classify_row_auto,
            load_curation_csv,
            save_curation_csv_atomic,
        )
        from lora_captioner.web.app import CurationBucketBody, OpenFolderBody

        row = {
            "file": "checked.png",
            "w": 1024,
            "h": 1024,
            "sharpness": 10.0,
            "skip": "",
            "target_match": True,
            "action_clear": True,
            "occluded_or_cropped": False,
            "blur_or_artifact": False,
            "has_watermark_or_text": False,
        }
        self.assertEqual(classify_row_auto(row, sharp_threshold=25.0), "needs_review")
        self.assertEqual(classify_row(row, sharp_threshold=25.0), "needs_review")
        row["bucket_override"] = "train_candidates"
        self.assertEqual(classify_row(row, sharp_threshold=25.0), "train_candidates")
        row["bucket_override"] = "invalid_bucket"
        self.assertEqual(classify_row(row, sharp_threshold=25.0), "needs_review")
        row["skip"] = "low_res"
        row["bucket_override"] = "watermark_review"
        self.assertEqual(classify_row_auto(row, sharp_threshold=25.0), "skipped")
        self.assertEqual(classify_row(row, sharp_threshold=25.0), "watermark_review")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            root.mkdir()
            _make_sample_image(root / "checked.png", size=(640, 640), mode="RGB")
            _make_sample_image(root / "unchecked.png", size=(640, 640), mode="RGB")

            # Legacy CSV without bucket_override column must load cleanly
            legacy_csv = Path(tmp) / "legacy.csv"
            legacy_csv.write_text(
                "file,w,h,sharpness,skip,action_clear,target_match,occluded_or_cropped,blur_or_artifact,has_watermark_or_text\n"
                "checked.png,640,640,10.0,,true,true,false,false,false\n",
                encoding="utf-8-sig",
            )
            loaded = load_curation_csv(legacy_csv)
            self.assertEqual(classify_row(loaded["checked.png"], sharp_threshold=25.0), "needs_review")

            save_curation_csv_atomic(
                legacy_csv,
                [{**loaded["checked.png"], "bucket_override": "watermark_review"}],
            )
            reloaded = load_curation_csv(legacy_csv)
            self.assertEqual(reloaded["checked.png"]["bucket_override"], "watermark_review")

            app = create_app(config_path=Path(tmp) / "cfg.json", initial_folder=None)
            routes = {(tuple(sorted(r.methods)), r.path): r.endpoint for r in app.routes if hasattr(r, "methods")}
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root)))

            from lora_captioner.web.app import CurationLoadCsvBody
            routes[(("POST",), "/api/curation/load-csv")](CurationLoadCsvBody(csv_path=str(legacy_csv)))

            # Invalid bucket -> 400
            with self.assertRaises(HTTPException) as ctx:
                routes[(("POST",), "/api/curation/bucket")](
                    CurationBucketBody(rel_paths=["checked.png"], bucket="nope")
                )
            self.assertEqual(ctx.exception.status_code, 400)

            # Unchecked image -> 400
            with self.assertRaises(HTTPException) as ctx:
                routes[(("POST",), "/api/curation/bucket")](
                    CurationBucketBody(rel_paths=["unchecked.png"], bucket="rejected")
                )
            self.assertEqual(ctx.exception.status_code, 400)

            # Set override -> persisted and reflected in snapshot
            snap = routes[(("POST",), "/api/curation/bucket")](
                CurationBucketBody(rel_paths=["checked.png"], bucket="train_candidates")
            )
            item = next(x for x in snap["items"] if x["rel_path"] == "checked.png")
            self.assertEqual(item["bucket"], "train_candidates")
            self.assertEqual(item["auto_bucket"], "needs_review")
            self.assertEqual(item["bucket_override"], "train_candidates")
            self.assertEqual(snap["bucket_counts"]["train_candidates"], 1)
            self.assertEqual(load_curation_csv(legacy_csv)["checked.png"]["bucket_override"], "train_candidates")

            # Reset to auto -> empty override
            snap_reset = routes[(("POST",), "/api/curation/bucket")](
                CurationBucketBody(rel_paths=["checked.png"], bucket="")
            )
            item_reset = next(x for x in snap_reset["items"] if x["rel_path"] == "checked.png")
            self.assertEqual(item_reset["bucket"], "needs_review")
            self.assertEqual(item_reset["bucket_override"], "")

    def test_caption_reasoning_budget_and_recaption_overrides(self) -> None:
        from lora_captioner.web.app import ConfigUpdateBody, OpenFolderBody, RecaptionOneBody

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            root.mkdir()
            _make_sample_image(root / "a.png", size=(640, 480), mode="RGB")

            app = create_app(config_path=Path(tmp) / "cfg.json", initial_folder=None)
            routes = {(tuple(sorted(r.methods)), r.path): r.endpoint for r in app.routes if hasattr(r, "methods")}
            routes[(("POST",), "/api/config")](
                ConfigUpdateBody(
                    api_url="http://127.0.0.1:11434/v1",
                    model="mock-vl-1",
                    max_tokens=512,
                    temperature=0.2,
                    max_image_side=1024,
                )
            )
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root)))

            captured: list[dict] = []

            def _fake_urlopen(req, timeout: int = 120) -> _FakeHTTPResponse:
                captured.append(json.loads(req.data.decode("utf-8")))
                return _FakeHTTPResponse({"choices": [{"message": {"content": "A clear test scene."}, "finish_reason": "stop"}]})

            with patch("lora_captioner.vlm_client.urllib.request.urlopen", side_effect=_fake_urlopen):
                routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(
                        rel_path="a.png",
                        preset_id="krea2_character",
                        trigger_word="ohwx_demo",
                        extra_instructions="FOCUS_MARKER: describe hands clearly.",
                        max_image_side=768,
                        temperature=0.35,
                        max_tokens=1024,
                        reasoning_budget_tokens=512,
                    )
                )
                routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(
                        rel_path="a.png",
                        preset_id="krea2_character",
                        trigger_word="ohwx_demo",
                        disable_reasoning=True,
                        reasoning_budget_tokens=2048,
                    )
                )

            p1, p2 = captured[0], captured[1]
            self.assertEqual(p1["max_tokens"], 1024)
            self.assertEqual(p1["temperature"], 0.35)
            self.assertEqual(p1["reasoning_budget_tokens"], 512)
            self.assertNotIn("reasoning_effort", p1)
            self.assertIn("FOCUS_MARKER: describe hands clearly.", p1["messages"][1]["content"][0]["text"])

            self.assertEqual(p2["reasoning_effort"], "none")
            self.assertEqual(p2["reasoning_budget_tokens"], 0)
            self.assertEqual(p2["max_tokens"], 512)

            # Global config must stay untouched
            cfg_now = routes[(("GET",), "/api/bootstrap")]()["config"]
            self.assertEqual(cfg_now["max_tokens"], 512)
            self.assertEqual(cfg_now["max_image_side"], 1024)

    def test_caption_job_tracks_per_item_run_statuses(self) -> None:
        from lora_captioner.web.app import ConfigUpdateBody, OpenFolderBody, RecaptionOneBody, StartJobBody

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            root.mkdir()
            _make_sample_image(root / "a_ok.png", size=(640, 480), mode="RGB")
            _make_sample_image(root / "b_fail.png", size=(640, 480), mode="RGB")
            (root / "a_ok.txt").write_text("old caption", encoding="utf-8")
            (root / "b_fail.txt").write_text("old caption", encoding="utf-8")

            app = create_app(config_path=Path(tmp) / "cfg.json", initial_folder=None)
            routes = {(tuple(sorted(r.methods)), r.path): r.endpoint for r in app.routes if hasattr(r, "methods")}
            routes[(("POST",), "/api/config")](
                ConfigUpdateBody(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1", retries=0)
            )
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root)))

            calls = {"n": 0}

            def _fake_urlopen(req, timeout: int = 120) -> _FakeHTTPResponse:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("boom")
                return _FakeHTTPResponse({"choices": [{"message": {"content": "Fresh caption."}, "finish_reason": "stop"}]})

            with patch("lora_captioner.vlm_client.urllib.request.urlopen", side_effect=_fake_urlopen):
                started = routes[(("POST",), "/api/jobs/start")](
                    StartJobBody(preset_id="krea2_character", overwrite=True, concurrency=1)
                )
                self.assertEqual(set(started["item_statuses"].keys()), {"a_ok.png", "b_fail.png"})
                import time as _t
                for _ in range(50):
                    cur = routes[(("GET",), "/api/jobs/current")]()["job"]
                    if cur and cur["status"] != "running":
                        break
                    _t.sleep(0.05)

            cur = routes[(("GET",), "/api/jobs/current")]()["job"]
            self.assertEqual(cur["status"], "done")
            self.assertEqual(cur["item_statuses"]["a_ok.png"], "done")
            self.assertEqual(cur["item_statuses"]["b_fail.png"], "error")

            # Single-image recaption updates the latest matching job's status map
            with patch("lora_captioner.vlm_client.urllib.request.urlopen", side_effect=lambda *a, **k: _FakeHTTPResponse({"choices": [{"message": {"content": "Fixed caption."}, "finish_reason": "stop"}]})):
                routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(rel_path="b_fail.png", preset_id="krea2_character")
                )
            cur_after = routes[(("GET",), "/api/jobs/current")]()["job"]
            self.assertEqual(cur_after["item_statuses"]["b_fail.png"], "done")

    def test_quoted_cjk_and_manual_ignore_issues(self) -> None:
        from lora_captioner.text_utils import check_caption_issues
        from lora_captioner.web.app import CaptionIgnoreIssuesBody, OpenFolderBody, SaveCaptionBody

        quoted_ok = 'my_trig, A portrait with red characters reading "新年" and "快乐" on the sleeve.'
        self.assertEqual(check_caption_issues(quoted_ok, exists=True, trigger_word="my_trig"), [])
        curly_ok = "my_trig, A banner displaying “欢迎光临” in the background."
        self.assertEqual(check_caption_issues(curly_ok, exists=True, trigger_word="my_trig"), [])
        unquoted_bad = "my_trig, 这是一段直接写出来的中文描述。"
        self.assertIn("contains_cjk", check_caption_issues(unquoted_bad, exists=True, trigger_word="my_trig"))
        single_quote_ok = "my_trig, A woman's shirt reads '测试' near her friend's bag."
        self.assertEqual(check_caption_issues(single_quote_ok, exists=True, trigger_word="my_trig"), [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            root.mkdir()
            _make_sample_image(root / "a.png", size=(640, 480), mode="RGB")
            (root / "a.txt").write_text("my_trig, 中文内容需要人工确认。", encoding="utf-8")

            app = create_app(config_path=Path(tmp) / "cfg.json", initial_folder=None)
            routes = {(tuple(sorted(r.methods)), r.path): r.endpoint for r in app.routes if hasattr(r, "methods")}
            opened = routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root), trigger_word="my_trig"))
            self.assertEqual(opened["items"][0]["status"], "issue")
            self.assertIn("contains_cjk", opened["items"][0]["issues"])

            # Mark OK (persisted in caption_overrides.local.json beside cfg.json, .txt untouched)
            res = routes[(("POST",), "/api/caption/ignore-issues")](
                CaptionIgnoreIssuesBody(rel_path="a.png", ignore=True, trigger_word="my_trig")
            )
            self.assertEqual(res["item"]["status"], "ok")
            self.assertTrue(res["item"]["issue_ignored"])
            self.assertIn("contains_cjk", res["item"]["ignored_issues"])
            self.assertTrue((Path(tmp) / "caption_overrides.local.json").exists())
            self.assertFalse(any(p.name.endswith(".json") for p in root.iterdir()))

            # Editing the .txt invalidates the hash so issues are re-checked automatically
            edited = routes[(("POST",), "/api/caption/save")](
                SaveCaptionBody(rel_path="a.png", caption="my_trig, 另一段需要重检的中文。", trigger_word="my_trig")
            )
            self.assertEqual(edited["status"], "issue")
            self.assertFalse(edited["issue_ignored"])

            # Re-ignore and then explicitly restore check
            routes[(("POST",), "/api/caption/ignore-issues")](
                CaptionIgnoreIssuesBody(rel_path="a.png", ignore=True, trigger_word="my_trig")
            )
            restored = routes[(("POST",), "/api/caption/ignore-issues")](
                CaptionIgnoreIssuesBody(rel_path="a.png", ignore=False, trigger_word="my_trig")
            )
            self.assertEqual(restored["item"]["status"], "issue")
            self.assertFalse(restored["item"]["issue_ignored"])

    def test_get_image_size_malformed_exif_and_orientation(self) -> None:
        from lora_captioner.image_utils import get_image_size

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.jpg"
            Image.new("RGB", (800, 600), (10, 20, 30)).save(p, format="JPEG")
            self.assertEqual(get_image_size(p), (800, 600))

            # EXIF orientation 6 swaps width and height
            exif = Image.Exif()
            exif[274] = 6
            p_rot = Path(tmp) / "rot.jpg"
            Image.new("RGB", (800, 600), (10, 20, 30)).save(p_rot, format="JPEG", exif=exif)
            self.assertEqual(get_image_size(p_rot), (600, 800))

            # Malformed EXIF parser failure must not drop valid image dimensions
            with patch.object(Image.Image, "getexif", side_effect=ValueError("corrupt exif")):
                self.assertEqual(get_image_size(p), (800, 600))

            # Non-numeric orientation tag falls back cleanly
            with patch.object(Image.Image, "getexif", return_value={274: "bad"}):
                self.assertEqual(get_image_size(p), (800, 600))

    def test_size_and_thumbnail_caches_and_etag(self) -> None:
        import os
        from starlette.requests import Request
        from lora_captioner.web.app import OpenFolderBody

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            root.mkdir()
            img_path = root / "01.png"
            _make_sample_image(img_path, size=(640, 480), mode="RGB")

            app = create_app(config_path=Path(tmp) / "cfg.json")
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }

            def _make_req(headers: list[tuple[bytes, bytes]]) -> Request:
                return Request({"type": "http", "method": "GET", "path": "/api/thumb", "headers": headers})

            with patch("lora_captioner.web.app.get_image_size", return_value=(640, 480)) as mock_size:
                opened = routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root)))
                self.assertEqual(mock_size.call_count, 0)
                self.assertEqual((opened["items"][0]["width"], opened["items"][0]["height"]), (0, 0))
                ds_cold = routes[(("GET",), "/api/dataset")]()
                self.assertEqual(mock_size.call_count, 0)
                self.assertEqual((ds_cold["items"][0]["width"], ds_cold["items"][0]["height"]), (0, 0))

                # Thumbnail cache: MISS (populates size cache lazily) -> HIT -> 304
                with patch("lora_captioner.web.app.make_thumbnail_bytes", return_value=(b"jpg1", "image/jpeg")) as mock_thumb:
                    r1 = routes[(("GET",), "/api/thumb")](request=_make_req([]), path="01.png")
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r1.headers.get("x-thumb-cache"), "MISS")
                    etag = r1.headers.get("etag")
                    self.assertTrue(etag)
                    self.assertEqual(mock_thumb.call_count, 1)
                    self.assertEqual(mock_size.call_count, 1)

                    ds_warm = routes[(("GET",), "/api/dataset")]()
                    self.assertEqual(mock_size.call_count, 1)
                    self.assertEqual((ds_warm["items"][0]["width"], ds_warm["items"][0]["height"]), (640, 480))

                    r2 = routes[(("GET",), "/api/thumb")](request=_make_req([]), path="01.png")
                    self.assertEqual(r2.status_code, 200)
                    self.assertEqual(r2.headers.get("x-thumb-cache"), "HIT")
                    self.assertEqual(r2.body, b"jpg1")
                    self.assertEqual(mock_thumb.call_count, 1)

                    r3 = routes[(("GET",), "/api/thumb")](
                        request=_make_req([(b"if-none-match", etag.encode("latin-1"))]),
                        path="01.png",
                    )
                    self.assertEqual(r3.status_code, 304)
                    self.assertEqual(mock_thumb.call_count, 1)

                # Fresh app instance (simulating server restart) hits disk cache without regenerating thumbnail
                app2 = create_app(config_path=Path(tmp) / "cfg.json")
                routes2 = {
                    (tuple(sorted(r.methods or ())), r.path): r.endpoint
                    for r in app2.routes
                    if hasattr(r, "endpoint") and hasattr(r, "methods")
                }
                routes2[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root)))
                with patch("lora_captioner.web.app.make_thumbnail_bytes", return_value=(b"jpg2", "image/jpeg")) as mock_thumb2:
                    rd = routes2[(("GET",), "/api/thumb")](request=_make_req([]), path="01.png")
                    self.assertEqual(rd.status_code, 200)
                    self.assertEqual(rd.headers.get("x-thumb-cache"), "DISK-HIT")
                    self.assertEqual(rd.body, b"jpg1")
                    self.assertEqual(mock_thumb2.call_count, 0)

                # Changing file size/mtime invalidates cached size peek and thumbnail cache key automatically
                _make_sample_image(img_path, size=(800, 600), mode="RGB")
                st = img_path.stat()
                os.utime(img_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
                ds_after = routes[(("GET",), "/api/dataset")]()
                self.assertEqual((ds_after["items"][0]["width"], ds_after["items"][0]["height"]), (0, 0))
                mock_size.return_value = (800, 600)
                with patch("lora_captioner.web.app.make_thumbnail_bytes", return_value=(b"jpg3", "image/jpeg")) as mock_thumb3:
                    r4 = routes[(("GET",), "/api/thumb")](request=_make_req([]), path="01.png")
                    self.assertEqual(r4.status_code, 200)
                    self.assertEqual(r4.headers.get("x-thumb-cache"), "MISS")
                    self.assertEqual(mock_thumb3.call_count, 1)
                ds_after2 = routes[(("GET",), "/api/dataset")]()
                self.assertEqual((ds_after2["items"][0]["width"], ds_after2["items"][0]["height"]), (800, 600))

    def test_parse_bilingual_caption_variants(self) -> None:
        raw_xml = (
            "<think>checking details</think>\n"
            "<caption_en>\n"
            'A medium shot of a sign reading "OPEN" beside a blue bicycle.\n'
            "</caption_en>\n"
            "<caption_zh>\n"
            '一张中景照片，一辆蓝色自行车旁有一块写着“OPEN”的牌子。\n'
            "</caption_zh>"
        )
        en, zh = parse_bilingual_caption(raw_xml)
        self.assertEqual(en, 'A medium shot of a sign reading "OPEN" beside a blue bicycle.')
        self.assertEqual(zh, "一张中景照片，一辆蓝色自行车旁有一块写着“OPEN”的牌子。")

        fenced = (
            "```xml\n"
            "<caption_en>A sunny park bench.</caption_en>\n"
            "<caption_zh>阳光明媚的公园长椅。</caption_zh>\n"
            "```"
        )
        self.assertEqual(parse_bilingual_caption(fenced), ("A sunny park bench.", "阳光明媚的公园长椅。"))

        raw_json = '{"caption_en": "A calm lake at dawn.", "caption_zh": "黎明时分平静的湖面。"}'
        self.assertEqual(parse_bilingual_caption(raw_json), ("A calm lake at dawn.", "黎明时分平静的湖面。"))

        raw_labeled = "CAPTION_EN: A wooden cabin in snow.\nCAPTION_ZH: 雪中的小木屋。"
        self.assertEqual(parse_bilingual_caption(raw_labeled), ("A wooden cabin in snow.", "雪中的小木屋。"))

        plain = "Just an English caption with no Chinese block."
        self.assertEqual(parse_bilingual_caption(plain), (plain, ""))

        only_zh = "<caption_zh>仅有中文</caption_zh>"
        self.assertEqual(parse_bilingual_caption(only_zh), ("", "仅有中文"))

        # Unlabeled multi-line EN + ZH (no XML tags, no labels)
        unlabeled_multiline = (
            "A medium shot of a ceramic lamp resting on a wooden desk in warm light.\n"
            "一张中景照片，一盏陶瓷台灯放在温暖光线下的木桌上。"
        )
        self.assertEqual(
            parse_bilingual_caption(unlabeled_multiline),
            (
                "A medium shot of a ceramic lamp resting on a wooden desk in warm light.",
                "一张中景照片，一盏陶瓷台灯放在温暖光线下的木桌上。",
            ),
        )

        # Unlabeled same-line EN + ZH separated by sentence end
        unlabeled_oneline = (
            "A wooden cabin stands beside a calm lake at sunset with soft orange reflections. "
            "一座小木屋在日落时分矗立在平静的湖边，倒映着柔和的橙色光芒。"
        )
        self.assertEqual(
            parse_bilingual_caption(unlabeled_oneline),
            (
                "A wooden cabin stands beside a calm lake at sunset with soft orange reflections.",
                "一座小木屋在日落时分矗立在平静的湖边，倒映着柔和的橙色光芒。",
            ),
        )

        # Partially tagged: missing closing tag on en or missing zh tag
        partial_en = "<caption_en>A red umbrella in the rain.\n<caption_zh>雨中的一把红伞。</caption_zh>"
        self.assertEqual(
            parse_bilingual_caption(partial_en),
            ("A red umbrella in the rain.", "雨中的一把红伞。"),
        )
        partial_zh = "<caption_en>A red umbrella in the rain.</caption_en>\n雨中的一把红伞，画面清晰。"
        self.assertEqual(
            parse_bilingual_caption(partial_zh),
            ("A red umbrella in the rain.", "雨中的一把红伞，画面清晰。"),
        )

        # Short quoted Chinese text must NOT trigger false splitting
        quoted_sign = 'A street photo showing a neon sign reading "深夜食堂" above the wooden doorway.'
        self.assertEqual(parse_bilingual_caption(quoted_sign), (quoted_sign, ""))

    def test_bilingual_caption_api_and_storage_isolation(self) -> None:
        from lora_captioner.web.app import (
            ClearTranslationBody,
            ConfigUpdateBody,
            DeleteImageBody,
            OpenFolderBody,
            RecaptionOneBody,
            SaveCaptionBody,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo_dataset"
            root.mkdir()
            img_path = root / "01.png"
            _make_sample_image(img_path, size=(640, 480), mode="RGB")

            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }
            routes[(("POST",), "/api/config")](
                ConfigUpdateBody(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1")
            )
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root)))

            # resolve_prompts only adds bilingual instruction when enabled
            _, usr_off = resolve_prompts(CaptionOptions(folder=str(root), include_zh_translation=False))
            _, usr_on = resolve_prompts(CaptionOptions(folder=str(root), include_zh_translation=True))
            self.assertNotIn("<caption_zh>", usr_off)
            self.assertIn("<caption_zh>", usr_on)

            bilingual_reply = (
                "<caption_en>A ceramic mug on a wooden desk beside a notebook.</caption_en>\n"
                "<caption_zh>木桌上笔记本旁边放着一只陶瓷马克杯。</caption_zh>"
            )

            with patch("lora_captioner.engine.call_vision_caption", return_value=bilingual_reply) as mock_vlm:
                res = routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(
                        rel_path="01.png",
                        trigger_word="ohwx_obj",
                        include_zh_translation=True,
                    )
                )
                self.assertIn("<caption_zh>", mock_vlm.call_args.kwargs["user_prompt"])

            # Training .txt stays strictly English; no extra files created in dataset folder
            dataset_files = sorted(p.name for p in root.iterdir())
            self.assertEqual(dataset_files, ["01.png", "01.txt"])
            txt_content = (root / "01.txt").read_text(encoding="utf-8").strip()
            self.assertEqual(txt_content, "ohwx_obj, A ceramic mug on a wooden desk beside a notebook.")
            self.assertEqual(res["item"]["zh_translation"], "木桌上笔记本旁边放着一只陶瓷马克杯。")
            self.assertFalse(res["item"]["zh_outdated"])

            # Editing English caption preserves translation and flags it outdated
            edited = routes[(("POST",), "/api/caption/save")](
                SaveCaptionBody(
                    rel_path="01.png",
                    caption="ohwx_obj, A blue ceramic mug on a wooden desk.",
                    trigger_word="ohwx_obj",
                )
            )
            self.assertEqual(edited["zh_translation"], "木桌上笔记本旁边放着一只陶瓷马克杯。")
            self.assertTrue(edited["zh_outdated"])

            # Reverting English caption clears outdated flag
            reverted = routes[(("POST",), "/api/caption/save")](
                SaveCaptionBody(
                    rel_path="01.png",
                    caption="ohwx_obj, A ceramic mug on a wooden desk beside a notebook.",
                    trigger_word="ohwx_obj",
                )
            )
            self.assertFalse(reverted["zh_outdated"])

            # Re-captioning without translation clears stale translation
            with patch(
                "lora_captioner.engine.call_vision_caption",
                return_value="A studio shot of a red teapot.",
            ):
                en_only = routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(
                        rel_path="01.png",
                        trigger_word="ohwx_obj",
                        include_zh_translation=False,
                    )
                )
            self.assertEqual(en_only["item"]["caption"], "ohwx_obj, A studio shot of a red teapot.")
            self.assertEqual(en_only["item"]["zh_translation"], "")
            self.assertFalse(en_only["item"]["zh_outdated"])

            # Explicit clear endpoint works
            with patch("lora_captioner.engine.call_vision_caption", return_value=bilingual_reply):
                routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(rel_path="01.png", trigger_word="ohwx_obj", include_zh_translation=True)
                )
            cleared = routes[(("POST",), "/api/caption/clear-translation")](
                ClearTranslationBody(rel_path="01.png", trigger_word="ohwx_obj")
            )
            self.assertEqual(cleared["item"]["zh_translation"], "")

            # Deleting an image also cleans up its translation record
            with patch("lora_captioner.engine.call_vision_caption", return_value=bilingual_reply):
                routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(rel_path="01.png", trigger_word="ohwx_obj", include_zh_translation=True)
                )
            trans_path = cfg_path.with_name("caption_translations.local.json")
            self.assertTrue(trans_path.exists())
            routes[(("POST",), "/api/image/delete")](DeleteImageBody(rel_path="01.png"))
            saved_after_del = json.loads(trans_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_after_del, {})

    def test_zh_translation_cross_folder_hash_fallback_and_export_propagation(self) -> None:
        from lora_captioner.web.app import (
            ClearTranslationBody,
            ConfigUpdateBody,
            CurationDecisionBody,
            CurationExportBody,
            OpenFolderBody,
            RecaptionOneBody,
            SaveCaptionBody,
        )

        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw" / "demo_dataset"
            copied_dir = Path(tmp) / "copied" / "demo_dataset"
            export_dir = Path(tmp) / "final" / "demo_dataset"
            raw_dir.mkdir(parents=True)
            copied_dir.mkdir(parents=True)
            _make_sample_image(raw_dir / "01.png", size=(640, 480), mode="RGB")
            _make_sample_image(raw_dir / "02.png", size=(640, 480), mode="RGB")

            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }
            routes[(("POST",), "/api/config")](
                ConfigUpdateBody(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1")
            )
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(raw_dir)))
            bilingual_reply = (
                "<caption_en>A ceramic mug on a wooden desk.</caption_en>\n"
                "<caption_zh>木桌上放着一只陶瓷马克杯。</caption_zh>"
            )
            with patch("lora_captioner.engine.call_vision_caption", return_value=bilingual_reply):
                routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(rel_path="01.png", trigger_word="ohwx_obj", include_zh_translation=True)
                )
            bilingual_reply_2 = (
                "<caption_en>A green lamp beside a window.</caption_en>\n"
                "<caption_zh>窗边放着一盏绿色台灯。</caption_zh>"
            )
            with patch("lora_captioner.engine.call_vision_caption", return_value=bilingual_reply_2):
                routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(rel_path="02.png", trigger_word="ohwx_obj", include_zh_translation=True)
                )
            # Slightly edit 02.txt so its translation becomes outdated in raw_dir
            routes[(("POST",), "/api/caption/save")](
                SaveCaptionBody(
                    rel_path="02.png",
                    caption="ohwx_obj, A bright green lamp beside a window.",
                    trigger_word="ohwx_obj",
                )
            )

            # 1) Copy 01.png + 01.txt into a totally different folder -> exact hash fallback recovers ZH
            (copied_dir / "01.png").write_bytes((raw_dir / "01.png").read_bytes())
            (copied_dir / "01.txt").write_text((raw_dir / "01.txt").read_text(encoding="utf-8"), encoding="utf-8")
            opened_copy = routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(copied_dir)))
            self.assertEqual(opened_copy["items"][0]["zh_translation"], "木桌上放着一只陶瓷马克杯。")
            self.assertFalse(opened_copy["items"][0]["zh_outdated"])

            # Explicit clear in copied folder hides it only there via tombstone
            cleared_copy = routes[(("POST",), "/api/caption/clear-translation")](
                ClearTranslationBody(rel_path="01.png", trigger_word="ohwx_obj")
            )
            self.assertEqual(cleared_copy["item"]["zh_translation"], "")
            reopened_copy = routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(copied_dir)))
            self.assertEqual(reopened_copy["items"][0]["zh_translation"], "")
            reopened_raw = routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(raw_dir)))
            raw_by_name = {it["name"]: it for it in reopened_raw["items"]}
            self.assertEqual(raw_by_name["01.png"]["zh_translation"], "木桌上放着一只陶瓷马克杯。")

            # 2) Curation export propagates both fresh and outdated translations into final/train
            routes[(("POST",), "/api/curation/decision")](
                CurationDecisionBody(rel_paths=["01.png", "02.png"], decision="train")
            )
            routes[(("POST",), "/api/curation/export")](
                CurationExportBody(dataset_out=str(export_dir), copy_mode="copy", write_captions=False)
            )
            train_dir = export_dir / "train"
            (train_dir / "01.txt").write_text((raw_dir / "01.txt").read_text(encoding="utf-8"), encoding="utf-8")
            (train_dir / "02.txt").write_text((raw_dir / "02.txt").read_text(encoding="utf-8"), encoding="utf-8")
            opened_train = routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(train_dir)))
            train_by_name = {it["name"]: it for it in opened_train["items"]}
            self.assertEqual(train_by_name["01.png"]["zh_translation"], "木桌上放着一只陶瓷马克杯。")
            self.assertFalse(train_by_name["01.png"]["zh_outdated"])
            self.assertEqual(train_by_name["02.png"]["zh_translation"], "窗边放着一盏绿色台灯。")
            self.assertTrue(train_by_name["02.png"]["zh_outdated"])

    def test_bilingual_prompt_override_and_english_fallback(self) -> None:
        from lora_captioner.engine import caption_single_image

        self.assertTrue(is_valid_zh_translation("A red bicycle.", "一辆红色的自行车。"))
        self.assertTrue(is_valid_zh_translation('A sign reading "OPEN".', '写着“OPEN”的牌子。'))
        self.assertFalse(is_valid_zh_translation("A red bicycle.", ""))
        self.assertFalse(is_valid_zh_translation("A red bicycle.", "A red bicycle."))
        self.assertFalse(is_valid_zh_translation("A red bicycle.", "A bicycle painted red."))

        sys_off, usr_off = resolve_prompts(CaptionOptions(folder=".", include_zh_translation=False))
        sys_on, usr_on = resolve_prompts(CaptionOptions(folder=".", include_zh_translation=True))
        self.assertIn("Output ONLY the final English caption text.", sys_off)
        self.assertNotIn("Output ONLY the final English caption text.", sys_on)
        self.assertIn("IMPORTANT OUTPUT OVERRIDE", sys_on)
        self.assertIn("<caption_zh>", sys_on)
        self.assertIn("<caption_zh>", usr_on)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo_dataset"
            root.mkdir()
            img_path = root / "01.png"
            _make_sample_image(img_path, size=(640, 480), mode="RGB")
            cfg = AppConfig(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1")
            opts = CaptionOptions(folder=str(root), include_zh_translation=True, overwrite=True, skip_existing=False)

            bad_english_zh = (
                "<caption_en>A wooden desk with a ceramic lamp.</caption_en>\n"
                "<caption_zh>A wooden desk with a ceramic lamp.</caption_zh>"
            )
            with (
                patch("lora_captioner.engine.call_vision_caption", return_value=bad_english_zh),
                patch("lora_captioner.engine.call_text_completion", return_value="一张放着陶瓷台灯的木桌。") as mock_tx,
            ):
                res = caption_single_image(root, img_path, cfg, opts, sys_on, usr_on)
            self.assertEqual(mock_tx.call_count, 1)
            self.assertEqual(res.status, "done")
            self.assertEqual(res.caption, "A wooden desk with a ceramic lamp.")
            self.assertEqual(res.zh_translation, "一张放着陶瓷台灯的木桌。")

            # If even the fallback returns pure English, save empty string instead of English
            with (
                patch("lora_captioner.engine.call_vision_caption", return_value=bad_english_zh),
                patch("lora_captioner.engine.call_text_completion", return_value="Still only English text."),
            ):
                res2 = caption_single_image(root, img_path, cfg, opts, sys_on, usr_on)
            self.assertEqual(res2.status, "done")
            self.assertEqual(res2.zh_translation, "")

    def test_revision_feedback_prompt_and_api(self) -> None:
        from lora_captioner.web.app import ConfigUpdateBody, OpenFolderBody, RecaptionOneBody

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo_dataset"
            root.mkdir()
            img_path = root / "01.png"
            _make_sample_image(img_path, size=(640, 480), mode="RGB")

            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }
            routes[(("POST",), "/api/config")](
                ConfigUpdateBody(api_url="http://127.0.0.1:11434/v1", model="mock-vl-1")
            )
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root)))

            sys_p, usr_p = resolve_prompts(
                CaptionOptions(
                    folder=str(root),
                    trigger_word="ohwx_char",
                    current_caption="ohwx_char, A woman wearing a black jacket.",
                    revision_feedback="外套是深蓝色不是黑色",
                    include_zh_translation=True,
                )
            )
            self.assertIn("IMPORTANT OUTPUT OVERRIDE", sys_p)
            self.assertIn("Revision task:", usr_p)
            self.assertIn("A woman wearing a black jacket.", usr_p)
            self.assertNotIn("ohwx_char, A woman", usr_p)
            self.assertIn("外套是深蓝色不是黑色", usr_p)
            # Bilingual format block must appear after revision block
            self.assertLess(usr_p.index("Revision task:"), usr_p.index("<caption_zh>"))

            # Empty current caption uses guidance phrasing without empty triple-quoted block
            _, usr_empty = resolve_prompts(
                CaptionOptions(
                    folder=str(root),
                    revision_feedback="强调木桌和暖光",
                )
            )
            self.assertNotIn("Current caption to revise:", usr_empty)
            self.assertIn("User guidance", usr_empty)
            self.assertIn("强调木桌和暖光", usr_empty)

            revised_reply = (
                "<caption_en>A woman wearing a navy blue jacket beside a window.</caption_en>\n"
                "<caption_zh>一名穿着深蓝色夹克的女子站在窗边。</caption_zh>"
            )
            with patch("lora_captioner.engine.call_vision_caption", return_value=revised_reply) as mock_vlm:
                res = routes[(("POST",), "/api/caption/one")](
                    RecaptionOneBody(
                        rel_path="01.png",
                        trigger_word="ohwx_char",
                        current_caption="ohwx_char, A woman wearing a black jacket.",
                        revision_feedback="外套是深蓝色不是黑色",
                        include_zh_translation=True,
                    )
                )
                self.assertIn("外套是深蓝色不是黑色", mock_vlm.call_args.kwargs["user_prompt"])
            self.assertEqual(
                res["item"]["caption"],
                "ohwx_char, A woman wearing a navy blue jacket beside a window.",
            )
            self.assertEqual(res["item"]["zh_translation"], "一名穿着深蓝色夹克的女子站在窗边。")

    def test_priority_recaption_queue_preempts_batch_and_skips_duplicate(self) -> None:
        import threading
        import time
        from unittest.mock import patch
        from lora_captioner.web.app import (
            CancelRecaptionBody,
            ConfigUpdateBody,
            OpenFolderBody,
            RecaptionOneBody,
            StartJobBody,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            root.mkdir()
            for name in ("01.png", "02.png", "03.png", "04.png"):
                _make_sample_image(root / name, size=(256, 256))
            cfg_path = Path(tmp) / "config.local.json"
            app = create_app(config_path=cfg_path)
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }
            routes[(("POST",), "/api/config")](ConfigUpdateBody(model="demo-vlm", concurrency=1))
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root), recursive=False))

            started_01 = threading.Event()
            release_01 = threading.Event()
            call_order: list[str] = []

            def _fake_caption_single(r, image_path, cfg, opts, sys_p, usr_p, cancel_event=None):
                from lora_captioner.engine import ItemResult

                rel = image_path.relative_to(r).as_posix()
                is_recap = bool(opts.revision_feedback)
                label = f"{'recap' if is_recap else 'batch'}:{rel}"
                call_order.append(label)
                if rel == "01.png" and not is_recap:
                    started_01.set()
                    release_01.wait(timeout=5.0)
                text = f"caption from {label}"
                image_path.with_suffix(".txt").write_text(text, encoding="utf-8")
                return ItemResult(rel_path=rel, status="done", caption=text, elapsed_sec=0.01)

            with patch("lora_captioner.web.app.caption_single_image", side_effect=_fake_caption_single), patch(
                "lora_captioner.engine.caption_single_image", side_effect=_fake_caption_single
            ):
                routes[(("POST",), "/api/jobs/start")](StartJobBody(concurrency=1, overwrite=True))
                self.assertTrue(started_01.wait(timeout=5.0))

                # Enqueue 03.png (should preempt before 02.png) and 04.png (then cancel 04.png)
                enq3 = routes[(("POST",), "/api/caption/one/enqueue")](
                    RecaptionOneBody(rel_path="03.png", revision_feedback="fix pose")
                )
                self.assertFalse(enq3["already_queued"])
                self.assertEqual(enq3["task"]["status"], "queued")
                self.assertEqual(enq3["task"]["queue_position"], 1)
                self.assertTrue(enq3["task"]["waiting_for_batch"])
                self.assertEqual(enq3["task"]["blocking_item"], "01.png")

                # Double-enqueue returns existing task idempotently
                dup = routes[(("POST",), "/api/caption/one/enqueue")](
                    RecaptionOneBody(rel_path="03.png", revision_feedback="fix pose")
                )
                self.assertTrue(dup["already_queued"])
                self.assertEqual(dup["task"]["task_id"], enq3["task"]["task_id"])

                enq4 = routes[(("POST",), "/api/caption/one/enqueue")](
                    RecaptionOneBody(rel_path="04.png", revision_feedback="fix lighting")
                )
                self.assertEqual(enq4["task"]["queue_position"], 2)
                cancelled = routes[(("POST",), "/api/caption/recaption/cancel")](
                    CancelRecaptionBody(task_id=enq4["task"]["task_id"])
                )
                self.assertTrue(cancelled["ok"])
                self.assertEqual(cancelled["task"]["status"], "cancelled")

                release_01.set()
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    job = routes[(("GET",), "/api/jobs/current")]()["job"]
                    if job and job["status"] != "running":
                        self.assertEqual(job["status"], "done")
                        break
                    time.sleep(0.05)
                else:
                    self.fail("batch job did not finish in time")

                # 03.png ran immediately after 01.png and before 02.png, and batch skipped overwriting 03.png
                self.assertEqual(call_order, ["batch:01.png", "recap:03.png", "batch:02.png", "batch:04.png"])
                self.assertEqual((root / "03.txt").read_text(encoding="utf-8"), "caption from recap:03.png")
                final_job = routes[(("GET",), "/api/jobs/current")]()["job"]
                self.assertEqual(final_job["item_statuses"]["03.png"], "done")

    def test_curation_only_non_candidates_and_recheck_queue(self) -> None:
        import threading
        import time
        from fastapi import HTTPException
        from lora_captioner.curation import CurationItemResult, load_curation_csv
        from lora_captioner.web.app import (
            CancelRecaptionBody,
            ConfigUpdateBody,
            CurationLoadCsvBody,
            CurationRecheckOneBody,
            CurationStartBody,
            OpenFolderBody,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            root.mkdir()
            for name in ("cand.png", "rej.png", "unseen.png"):
                _make_sample_image(root / name, size=(640, 480), mode="RGB")

            csv_path = Path(tmp) / "report.csv"
            csv_path.write_text(
                "file,w,h,sharpness,skip,action_clear,occluded_or_cropped,blur_or_artifact,has_watermark_or_text,framing,angle,note,caption\n"
                "cand.png,640,480,55.0,,true,false,false,false,full_body,front,,Keep me.\n"
                "rej.png,640,480,10.0,,false,true,true,false,full_body,front,,Bad shot.\n",
                encoding="utf-8-sig",
            )

            app = create_app(config_path=Path(tmp) / "cfg.json")
            routes = {
                (tuple(sorted(r.methods or ())), r.path): r.endpoint
                for r in app.routes
                if hasattr(r, "endpoint") and hasattr(r, "methods")
            }
            routes[(("POST",), "/api/config")](ConfigUpdateBody(model="demo-vlm"))
            routes[(("POST",), "/api/folder/open")](OpenFolderBody(folder=str(root)))
            routes[(("POST",), "/api/curation/load-csv")](
                CurationLoadCsvBody(csv_path=str(csv_path), sharp_threshold=25.0)
            )

            # 1) only_non_candidates processes ONLY rej.png + unseen.png and preserves cand.png
            seen_batches: list[list[str]] = []

            def _fake_batch(_cfg, opts, progress_cb=None, cancel_event=None, images=None):
                names = sorted(Path(p).name for p in (images or []))
                seen_batches.append(names)
                if progress_cb:
                    for i, name in enumerate(names, 1):
                        progress_cb(CurationItemResult(rel_path=name, status="done"), i, len(names))
                return []

            with patch("lora_captioner.web.app.run_curation_batch", side_effect=_fake_batch):
                job = routes[(("POST",), "/api/curation/start")](
                    CurationStartBody(
                        csv_path=str(csv_path),
                        sharp_threshold=25.0,
                        overwrite=True,
                        only_non_candidates=True,
                    )
                )
                self.assertEqual(job["total"], 2)
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    cur = routes[(("GET",), "/api/curation/job")]()["job"]
                    if cur and cur["status"] != "running":
                        self.assertEqual(cur["status"], "done")
                        break
                    time.sleep(0.03)
                else:
                    self.fail("non-candidate curation job timed out")

            self.assertEqual(seen_batches, [["rej.png", "unseen.png"]])
            # cand.png row is still intact in the CSV (never wiped even with overwrite=True)
            rows_after = load_curation_csv(csv_path)
            self.assertIn("cand.png", rows_after)
            self.assertEqual(rows_after["cand.png"]["caption"], "Keep me.")

            # If all images are candidates, return 400 clearly
            csv_all = Path(tmp) / "report_all_cand.csv"
            csv_all.write_text(
                "file,w,h,sharpness,skip,action_clear,occluded_or_cropped,blur_or_artifact,has_watermark_or_text,framing,angle,note,caption\n"
                "cand.png,640,480,55.0,,true,false,false,false,full_body,front,,A.\n"
                "rej.png,640,480,55.0,,true,false,false,false,full_body,front,,B.\n"
                "unseen.png,640,480,55.0,,true,false,false,false,full_body,front,,C.\n",
                encoding="utf-8-sig",
            )
            with self.assertRaises(HTTPException) as ctx:
                routes[(("POST",), "/api/curation/start")](
                    CurationStartBody(csv_path=str(csv_all), sharp_threshold=25.0, only_non_candidates=True)
                )
            self.assertEqual(ctx.exception.status_code, 400)

            # 2) Single-image recheck queue serializes multiple requests, deduplicates, and supports cancel
            started_first = threading.Event()
            release_first = threading.Event()
            recheck_order: list[str] = []

            def _slow_recheck(_cfg, opts, progress_cb=None, cancel_event=None, images=None):
                name = Path(images[0]).name
                recheck_order.append(name)
                if name == "cand.png":
                    started_first.set()
                    release_first.wait(timeout=5.0)
                if progress_cb:
                    progress_cb(CurationItemResult(rel_path=name, status="done"), 1, 1)
                return []

            with patch("lora_captioner.web.app.run_curation_batch", side_effect=_slow_recheck):
                e1 = routes[(("POST",), "/api/curation/one/enqueue")](
                    CurationRecheckOneBody(rel_path="cand.png", csv_path=str(csv_path))
                )
                self.assertFalse(e1["already_queued"])
                self.assertTrue(started_first.wait(timeout=5.0))

                e2 = routes[(("POST",), "/api/curation/one/enqueue")](
                    CurationRecheckOneBody(rel_path="rej.png", csv_path=str(csv_path))
                )
                self.assertFalse(e2["already_queued"])
                self.assertEqual(e2["task"]["status"], "queued")
                self.assertEqual(e2["task"]["queue_position"], 1)

                dup = routes[(("POST",), "/api/curation/one/enqueue")](
                    CurationRecheckOneBody(rel_path="rej.png", csv_path=str(csv_path))
                )
                self.assertTrue(dup["already_queued"])
                self.assertEqual(dup["task"]["task_id"], e2["task"]["task_id"])

                e3 = routes[(("POST",), "/api/curation/one/enqueue")](
                    CurationRecheckOneBody(rel_path="unseen.png", csv_path=str(csv_path))
                )
                self.assertEqual(e3["task"]["queue_position"], 2)
                cancelled = routes[(("POST",), "/api/curation/recheck/cancel")](
                    CancelRecaptionBody(task_id=e3["task"]["task_id"])
                )
                self.assertTrue(cancelled["ok"])
                self.assertEqual(cancelled["task"]["status"], "cancelled")

                release_first.set()
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    q = routes[(("GET",), "/api/curation/recheck/queue")]()["tasks"]
                    active = [t for t in q if t["status"] in ("queued", "running")]
                    if not active:
                        break
                    time.sleep(0.03)
                else:
                    self.fail("curation recheck queue did not drain in time")

            self.assertEqual(recheck_order, ["cand.png", "rej.png"])


if __name__ == "__main__":
    unittest.main()
