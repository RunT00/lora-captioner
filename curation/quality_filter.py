#!/usr/bin/env python3
"""Pre-screen LoRA candidate images by resolution/sharpness and VLM structured QC.

Requires optional dependencies: opencv-python, numpy, requests.
Install via: pip install -r requirements-filter.txt  (or: pip install ".[filter]")
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

SCHEMA = {
    "type": "object",
    "properties": {
        "action_clear": {"type": "boolean"},
        "occluded_or_cropped": {"type": "boolean"},
        "blur_or_artifact": {"type": "boolean"},
        "has_watermark_or_text": {"type": "boolean"},
        "framing": {
            "type": "string",
            "enum": ["extreme_close_up", "close_up", "medium", "full_body"],
        },
        "angle": {
            "type": "string",
            "enum": ["front", "three_quarter", "side", "back", "top_down", "low_angle"],
        },
        "note": {"type": "string"},
        "caption": {"type": "string"},
    },
    "required": [
        "action_clear",
        "occluded_or_cropped",
        "blur_or_artifact",
        "has_watermark_or_text",
        "framing",
        "angle",
        "note",
        "caption",
    ],
    "additionalProperties": False,
}


def normalize_chat_url(raw_url: str) -> str:
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    if "/v1/" in url:
        return url
    return f"{url}/v1/chat/completions"


def compute_metrics(path: Path, norm_max_side: int = 1024) -> tuple[int, int, float] | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = norm_max_side / max(h, w)
    if scale != 1.0:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=interp)
    nh, nw = img.shape[:2]
    y0, y1 = int(nh * 0.2), int(nh * 0.8)
    x0, x1 = int(nw * 0.2), int(nw * 0.8)
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return w, h, round(sharpness, 2)


def encode_image_b64(path: Path, max_side: int = 1024) -> str:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError(f"Encode failed: {path}")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def inspect_with_vlm(
    path: Path,
    endpoint_url: str,
    model: str,
    api_key: str = "EMPTY",
    max_side: int = 1024,
    timeout_sec: int = 120,
    max_retries: int = 2,
    disable_reasoning: bool = False,
) -> dict:
    b64 = encode_image_b64(path, max_side=max_side)
    headers = {"Content-Type": "application/json"}
    key = (api_key or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    last_err: Exception | None = None
    for attempt in range(max_retries):
        payload: dict = {
            "model": model,
            "temperature": 0 if attempt == 0 else 0.2,
            "frequency_penalty": 0.0 if attempt == 0 else 0.2,
            "max_tokens": 1024 if attempt == 0 else 1536,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "curation_check",
                    "strict": True,
                    "schema": SCHEMA,
                },
            },
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Inspect this image as a candidate for training a LoRA on a specific action/pose. "
                                "Judge strictly: whether the key action is clearly visible, whether critical parts are "
                                "occluded/cropped off, whether there is motion blur or JPEG artifacts, and whether there "
                                "are watermarks/text. Keep 'note' under 15 words (or empty string if no issues). "
                                "In 'caption', concisely and objectively describe shot framing, camera angle, "
                                "subject appearance, clothing, lighting, and background in 1-2 short sentences (under 60 words)."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        if disable_reasoning:
            payload["reasoning_effort"] = "none"
            payload["reasoning_budget_tokens"] = 0

        resp = requests.post(endpoint_url, json=payload, headers=headers, timeout=timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        finish_reason = choice.get("finish_reason")

        if finish_reason == "length":
            last_err = RuntimeError(f"Truncated (finish_reason=length): {content[-120:]!r}")
            print(f"[WARN] {path.name} truncated on attempt {attempt + 1}, retrying...")
            continue

        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            last_err = exc
            print(
                f"[WARN] {path.name} bad JSON (finish_reason={finish_reason}) "
                f"on attempt {attempt + 1}: {content[-120:]!r}"
            )

    raise RuntimeError(f"Failed after {max_retries} attempts for {path.name}: {last_err}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute image sharpness metrics and run structured OpenAI-compatible VLM quality checks."
    )
    parser.add_argument("--images", default="./datasets/raw", help="Input image folder (default: ./datasets/raw)")
    parser.add_argument("--out", default="./datasets/reports/curation_report.csv", help="Output CSV path (default: ./datasets/reports/curation_report.csv)")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("VLM_API_URL", "http://127.0.0.1:11434/v1"),
        help="OpenAI-compatible API base URL or /chat/completions endpoint",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VLM_API_KEY", "EMPTY"),
        help="API key (default: env VLM_API_KEY or EMPTY)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("VLM_MODEL", ""),
        help="Vision model ID (or set VLM_MODEL env var)",
    )
    parser.add_argument("--min-side", type=int, default=512, help="Skip images whose shorter side is below this value")
    parser.add_argument("--max-side", type=int, default=1024, help="Max side length sent to VLM / sharpness normalization")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout in seconds")
    parser.add_argument("--retries", type=int, default=2, help="Max retries per image")
    parser.add_argument(
        "--disable-reasoning",
        action="store_true",
        help="Send reasoning_effort=none and reasoning_budget_tokens=0 (for thinking-capable local servers)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    image_dir = Path(args.images)
    out_csv = Path(args.out)
    endpoint_url = normalize_chat_url(args.api_url)

    if not image_dir.exists() or not image_dir.is_dir():
        print(f"[ERR] Image directory not found: {image_dir}", file=sys.stderr)
        return 1
    if not args.model.strip():
        print("[ERR] Missing --model (or set VLM_MODEL environment variable).", file=sys.stderr)
        return 1
    if not endpoint_url:
        print("[ERR] Invalid --api-url.", file=sys.stderr)
        return 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    fieldnames = [
        "file", "w", "h", "sharpness", "skip",
        "action_clear", "occluded_or_cropped", "blur_or_artifact",
        "has_watermark_or_text", "framing", "angle", "note", "caption",
    ]

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, p in enumerate(files, 1):
            metrics = compute_metrics(p, norm_max_side=args.max_side)
            if not metrics:
                continue
            w, h, sharp = metrics
            if min(w, h) < args.min_side:
                writer.writerow({"file": p.name, "w": w, "h": h, "sharpness": sharp, "skip": "low_res"})
                f.flush()
                continue
            try:
                vlm = inspect_with_vlm(
                    p,
                    endpoint_url=endpoint_url,
                    model=args.model.strip(),
                    api_key=args.api_key,
                    max_side=args.max_side,
                    timeout_sec=args.timeout,
                    max_retries=max(1, args.retries),
                    disable_reasoning=args.disable_reasoning,
                )
                writer.writerow({"file": p.name, "w": w, "h": h, "sharpness": sharp, "skip": "", **vlm})
            except Exception as exc:
                print(f"[ERR] {p.name}: {exc}")
                writer.writerow({"file": p.name, "w": w, "h": h, "sharpness": sharp, "skip": f"vlm_error: {exc}"})
            f.flush()
            print(f"[{i}/{len(files)}] {p.name} done")
    print(f"Done -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
