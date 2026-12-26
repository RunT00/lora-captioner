# lora-captioner

[English](./README.md) | [简体中文](./README_zh.md)

A local, stateless VLM batch captioning tool for **Krea 2** and **MOSS-Image** (natural-language DiT / Flow-Matching base models), with both a **CLI** and a **minimal local Web Gallery**.

## Features

- **Pure local, no Docker volume mounts**: Reads local image folders directly, keeps source images strictly read-only, and writes sidecar `.txt` files atomically (`tmp` + `os.replace`).
- **One-image, one-request stateless calls**: Works with any OpenAI-compatible Vision API (Ollama, LM Studio, vLLM, llama.cpp, etc.) to avoid context drift and long-session timeouts.
- **Programmatic trigger word injection**: Validates, deduplicates, and enforces trigger words in Python (`prefix` / `placeholder` / `none` modes) instead of relying on the VLM's memory.
- **Natural-language presets tuned for Krea 2 & MOSS-Image**:
  - `krea2_action` / `krea2_character` / `krea2_style` / `krea2_object`
  - `moss_action` / `moss_character` / `moss_style` / `moss_detailed` (preserves visible text verbatim in quotes for Qwen text encoders)
  - `general_natural`
  - Extend or override presets via a gitignored `presets.local.json` file (see [presets.example.json](./presets.example.json)).
- **On-the-fly resize for inference**: Handles EXIF rotation and alpha compositing onto white, downscaling to `max_image_side` (default `1024`) in memory while leaving originals untouched.
- **Resume-safe batching**: Skips existing non-empty `.txt` files by default so interrupted runs resume seamlessly.
- **QC & bulk editing**: Detects missing `.txt`, empty files, stray CJK characters, missing trigger words, leftover markup, and abnormal lengths; supports bulk find/replace (plain or regex), banned-phrase removal, and trigger prepending with dry-run previews.
- **Optional `curation/` toolkit**: Standalone scripts to pre-screen candidates by resolution/sharpness + structured VLM JSON checks (`quality_filter.py`), review them in an offline HTML gallery (`build_review_gallery.py`), and export OneTrainer/ai-toolkit/kohya_ss-ready `train/` and `val/` splits into `datasets/`.

## Installation

```bash
pip install -r requirements.txt
```

Or install as an editable package with optional extras:

```bash
pip install -e ".[web]"      # CLI + local Web Gallery
pip install -e ".[filter]"   # Optional curation/ dependencies
```

> The CLI core only requires `Pillow` plus the Python standard library.

## Quick Start

### 1. Local Web Gallery (recommended)

On Windows, double-click `run_gallery.bat`, or run:

```bash
python -m lora_captioner serve --open
```

You can pass a dataset folder directly:

```bash
python -m lora_captioner serve "/path/to/my_lora_dataset" --open
```

The server listens only on `127.0.0.1:7868` by default:
1. Open **Settings** (top-right), set your OpenAI-compatible Vision API URL (e.g., `http://127.0.0.1:11434/v1`), click **Detect** to pick a vision model, and save.
2. Paste your dataset directory path (or click **Browse**) and click **Open**.
3. Open **Batch Caption**, pick a preset (e.g. `krea2_character` or `moss_character`), set your trigger word, and start.
4. Review and tweak captions in the 3-pane gallery (`Ctrl+S` save, `Ctrl+Enter` save & next, `Alt+←/→` navigate, click image to zoom).

> **API Key handling**: `config.local.json` is gitignored. The Web UI masks saved API keys (`****`) and keeps the existing key when the input field is left blank; enter `EMPTY` to clear it.

### 2. CLI Commands

```bash
# Initialize config.local.json
python -m lora_captioner init-config --api-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b

# List presets / query models from the API
python -m lora_captioner presets
python -m lora_captioner models

# Batch caption (resumes by skipping existing non-empty .txt files)
python -m lora_captioner caption "/path/to/dataset" --preset krea2_character --trigger ohwx_char

# Overwrite existing / dry-run preview
python -m lora_captioner caption "/path/to/dataset" --preset moss_character --trigger linchar --overwrite
python -m lora_captioner caption "/path/to/dataset" --dry-run

# Quality check
python -m lora_captioner qc "/path/to/dataset" --trigger ohwx_char

# Bulk edit (dry-run by default; pass --apply to write)
python -m lora_captioner replace "/path/to/dataset" --remove "masterpiece, best quality" --prepend-trigger ohwx_char
python -m lora_captioner replace "/path/to/dataset" --remove "masterpiece, best quality" --prepend-trigger ohwx_char --apply
```

### 3. Optional Dataset Pre-Screening (`curation/`)

> Note: The built-in **Curation** mode in the Web Gallery (`lora_captioner/curation.py`) and `curation/dedupe_images.py` only require `Pillow` + stdlib. Only the standalone `curation/quality_filter.py` script needs the optional `filter` extra below.

```bash
pip install -e ".[filter]"

# 1. Compute sharpness metrics + run VLM structured QC -> datasets/reports/curation_report.csv
python curation/quality_filter.py --images ./datasets/raw --out ./datasets/reports/curation_report.csv --api-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b

# 2. Generate offline HTML review gallery -> datasets/review/review_gallery.html
python curation/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --out ./datasets/review

# 3. Export train/val folders from selection.json -> datasets/final/
python curation/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --apply ./selection.json --dataset-out ./datasets/final
```

See [curation/curation_guide.md](./curation/curation_guide.md) ([中文](./curation/curation_guide_zh.md)) for the full curation workflow guide.

## Custom Presets

Copy `presets.example.json` to `presets.local.json` (gitignored) and add your own preset entries. Custom IDs are automatically loaded alongside built-in presets and can override built-ins with the same `id`.

## Project Structure

```text
lora_captioner/
├── config.py        # Config I/O, URL normalization, masked public view
├── presets.py       # Built-in Krea 2 / MOSS-Image presets + presets.local.json loader
├── image_utils.py   # Directory scanning, safe path checks, EXIF/RGB handling, VLM encoding, thumbnails
├── vlm_client.py    # Zero-dependency OpenAI-compatible VLM client (urllib.request)
├── text_utils.py    # Output cleanup, trigger enforcement, atomic writes, QC, bulk edits
├── engine.py        # Stateless batch captioning engine
├── cli.py           # CLI entry point
└── web/             # FastAPI backend + vanilla HTML/CSS/JS 3-pane gallery
curation/            # Optional sharpness + VLM JSON pre-screening and HTML review exporter
datasets/            # Gitignored local workspace (raw/, reports/, review/, final/)
tests/               # Unit and end-to-end API tests (no network/socket required)
```

## Testing

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](./LICENSE)
