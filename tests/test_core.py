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
from lora_captioner.engine import CaptionOptions, run_batch
from lora_captioner.image_utils import encode_image_for_vlm, resolve_safe_path
from lora_captioner.text_utils import (
    apply_bulk_edit_to_text,
    apply_trigger_word,
    clean_caption,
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


if __name__ == "__main__":
    unittest.main()
