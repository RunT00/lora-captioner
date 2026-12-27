# Generic LoRA Dataset Curation & Preparation Guide

[English](./curation_guide.md) | [简体中文](./curation_guide_zh.md)

This guide outlines a **model- and trainer-agnostic** workflow for curating a high-quality, low-redundancy `train / val` dataset from raw images using **local scripts + manual review**. It exports standard image + sidecar `.txt` files compatible with **OneTrainer**, **kohya_ss / sd-scripts**, **ai-toolkit**, and modern base models such as **Flux**, **Krea 2**, **MOSS-Image**, and **SDXL**.

---

## 1. Core Principle: Diversity Over Quantity

* **Effective diversity > total image count**: A LoRA's generalization depends on coverage of angles, framing, lighting, and states—not burst shots. Flooding a dataset with near-duplicates slows training and accelerates overfitting.
* **Suggested starting sizes (adjust to concept complexity)**:
  * **Training set (`train`)**: **20–40 images** for most single-concept, pose, or character LoRAs; **50–80 images** for broad multi-angle / multi-scene sets; **30–100+ images** for complex art styles.
  * **Validation set (`val`)**: If your trainer supports validation, hold out **5–10 images** (~10%) from your cleanest candidates to watch the validation loss curve and catch overfitting early.
* **Avoid locking composition**: If nearly every image is a tight close-up or identical angle, the trigger word may absorb the framing itself. Mix in a few `medium` / `full_body` shots or varied angles, and explicitly state framing/angle in the `.txt` captions.

---

## 2. Captioning Strategy by LoRA Type

What you put in `.txt` determines what stays flexible at inference time versus what gets absorbed into the trigger word:

| LoRA Type | Describe in `.txt` (keep variable) | Leave to trigger word (avoid hard-coding) |
| :--- | :--- | :--- |
| **Action / Pose** | Subject appearance, clothing, framing, angle, background, lighting | The core target action/pose itself |
| **Character** | Clothing, pose, expression, setting, composition, lighting | Fixed facial/identity traits |
| **Style** | Subjects, actions, scene, layout, object colors, lighting | Overall art style, brushwork, medium, generic aesthetic buzzwords |
| **Object / Concept** | Camera angle, distance, placement, surroundings, lighting | Fixed intrinsic traits of the object |

---

## 3. General Training Starting Points

These are trainer-agnostic sanity checks for modern DiT / Flow-Matching and SDXL LoRAs—always cross-check with your base model's recommended settings:

* **Resolution bucket**: For bucketed modern base models, start around the **1024 class** (~1 MP pixel area budget).
* **Checkpoint sampling**: Save checkpoints regularly (e.g., every 5–10 epochs or every 200–500 steps) to compare generalization and validation loss across stages instead of only looking at the final epoch.
* **When structure feels soft**: First check for contradictory captions, blurry images, or watermarks. If the data is clean, try raising `rank / alpha` (e.g., `32` → `64`) rather than blindly duplicating images or increasing steps.

---

## 4. Three-Stage Local Curation Pipeline

1. **Objective resolution & sharpness screening**:
   * Skip low-resolution files whose shorter side is below `--min-side` (default `512 px`).
   * **Normalize by scaling to a common max side (default `1024 px`) first**, then compute Laplacian variance (`sharpness`) over the center 60% ROI so high-resolution originals aren't diluted and tiny images aren't inflated.
   * **Caveat**: Crisp watermarks or text artificially spike `sharpness`, while soft backgrounds or smooth close-ups score lower. Never sort top-N globally by sharpness before filtering out watermarks—compare only within clean, same-framing images.
2. **Duplicate & same-shoot clustering**:
   * During manual review, watch for sequential filenames, identical resolution clusters (`×N`), and transposed orientations from the same shoot. Keep only the sharpest 1–2 shots per burst.
3. **Local VLM structured QC + pre-captioning**:
   * Call any OpenAI-compatible local Vision API (Ollama, LM Studio, vLLM, llama.cpp, etc.) with a strict JSON Schema returning `action_clear`, `occluded_or_cropped`, `blur_or_artifact`, `has_watermark_or_text`, `framing`, `angle`, `note`, and `caption`.
   * For thinking-capable backends, pass `--disable-reasoning` (sends `"reasoning_effort": "none"` and `"reasoning_budget_tokens": 0`) and leave generous `max_tokens` to prevent JSON truncation.

> Tip: The default prompt in `quality_filter.py` emphasizes action/pose clarity. Adapt its inspection prompt and `SCHEMA` if you curate character, style, or object datasets.

---

## 5. `train` vs `val` Split Guidelines

| Bucket Folder | Rule (strict top-down priority) | Good for `train`? | Good for `val`? |
| :--- | :--- | :--- | :--- |
| `train_candidates` | No watermark, not cropped, not blurry, matches target, `sharpness >= threshold` | **Primary source** | **Only recommended source** |
| `watermark_review` | Watermarked, not cropped, not blurry, matches target (use angle filter e.g. `back` to narrow down) | Optional after cleanup/cropping | **No** |
| `needs_review` | Clean (no watermark), matches target, but `sharpness < threshold` or flagged cropped/blurry | Rescue sparingly after visual check | Not recommended |
| `target_mismatch` | Clean (no watermark/crop/blur), does not match current target | No (reuse for other LoRAs) | **No** |
| `rejected` | Everything else (watermarked + blurry/cropped, or mismatch + defect) | No | **No** |

### Three Rules for `val`
1. **Strictly clean**: No watermarks, overlays, or obvious blur, or validation loss becomes meaningless.
2. **No same-shoot leakage**: Avoid placing burst siblings from the same photo set in both `train` and `val`.
3. **Protect rare angles**: If a scarce angle only has a handful of images, keep them in `train` first; add one to `val` only when coverage permits.

---

## 6. CLI Quick Reference

All commands below assume the repository root directory, using the gitignored `datasets/` workspace (`datasets/raw`, `datasets/reports`, `datasets/review`, `datasets/final`).

### 1. Run Sharpness Screening & VLM QC (CSV)
Install optional dependencies first (`pip install -e ".[filter]"` — only needed for standalone `quality_filter.py`; the Web Gallery's Curation mode only uses `Pillow` + stdlib):

```bash
python scripts/quality_filter.py --images ./datasets/raw --out ./datasets/reports/curation_report.csv --api-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b
```

Append `--disable-reasoning` for thinking-capable servers. You can also pass `VLM_API_URL`, `VLM_API_KEY`, and `VLM_MODEL` via environment variables.

### 2. Bucket Candidates & Generate Offline Review Gallery
```bash
# Default paths (./datasets/reports/curation_report.csv, ./datasets/raw -> ./datasets/review)
python scripts/build_review_gallery.py

# Explicit paths
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --out ./datasets/review

# Save disk space (hardlinks + skip copying rejected images)
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --out ./datasets/review --copy-mode hardlink --skip-rejected

# Generate Chinese gallery (review_gallery_zh.html) or both
python scripts/build_review_gallery.py --lang zh
python scripts/build_review_gallery.py --lang both

# Adjust sharpness threshold
python scripts/build_review_gallery.py --sharp-threshold 30
```

Open `datasets/review/review_gallery.html` in a browser:
* **Lightbox shortcuts**: `← / →` navigate, `T` Train, `V` Val, `S` Skip, `Esc` close.
* **Persistence**: Selections auto-save to `localStorage`.
* **Export**: Click **Export selection.json** at the top when finished.

### 3. Export Final `train / val` Dataset
Creates `train/` and `val/` folders with sidecar `.txt` captions (ready for OneTrainer / ai-toolkit / kohya_ss, or further batch captioning with `lora-captioner`):

```bash
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --apply ./selection.json --dataset-out ./datasets/final
```

* Add `--no-captions` if you want to skip writing the preliminary `.txt` files and caption everything fresh with `lora-captioner`.
* Add `--copy-mode hardlink` to save disk space.

### 4. Parameter Reference

#### `quality_filter.py`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--images` | `./datasets/raw` | Input image folder |
| `--out` | `./datasets/reports/curation_report.csv` | Output CSV report path |
| `--api-url` | `VLM_API_URL` or `http://127.0.0.1:11434/v1` | OpenAI-compatible Vision API base URL or endpoint |
| `--api-key` | `VLM_API_KEY` or `EMPTY` | API key |
| `--model` | `VLM_MODEL` (required) | Vision model ID |
| `--min-side` | `512` | Skip images with shorter side below this value |
| `--max-side` | `1024` | Max side for sharpness normalization and VLM input |
| `--timeout` | `120` | Per-request timeout in seconds |
| `--retries` | `2` | Max retries per image |
| `--disable-reasoning` | off | Send `reasoning_effort=none` and `reasoning_budget_tokens=0` |

#### `build_review_gallery.py`

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--csv` | `./datasets/reports/curation_report.csv` | Input CSV report path |
| `--images` | `./datasets/raw` | Source image folder |
| `--out` | `./datasets/review` | Bucket folders and `review_gallery.html` output directory |
| `--sharp-threshold` | `25.0` | Minimum `sharpness` for clean images to enter `train_candidates` |
| `--copy-mode` | `copy` | `copy` (safest) or `hardlink` (space-saving, falls back to copy across drives) |
| `--skip-rejected` | off | Do not copy `rejected/` images; link directly to originals in HTML |
| `--lang` | `en` | HTML language: `en` → `review_gallery.html`, `zh` → `review_gallery_zh.html`, or `both` |
| `--apply` | none | Path to `selection.json` to switch into final `train/val` export mode |
| `--dataset-out` | `./datasets/final` | Output folder in `--apply` mode |
| `--no-captions` | off | Skip writing sidecar `.txt` files in `--apply` mode |
