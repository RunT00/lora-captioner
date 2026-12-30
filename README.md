# lora-captioner

[English](./README.md) | [简体中文](./README_zh.md)

A local, stateless VLM dataset curation and batch captioning tool for **Krea 2** and **MOSS-Image** (natural-language DiT / Flow-Matching base models), with both a **CLI** and a **bilingual (`zh-CN` / `en`) local Web Workbench**.

## Features

- **Pure local, no Docker volume mounts**: Reads local image folders directly, keeps source images strictly read-only during screening/captioning, and writes sidecar `.txt` files atomically (`tmp` + `os.replace`).
- **One-image, one-request stateless calls**: Works with any OpenAI-compatible Vision API (Ollama, LM Studio, vLLM, llama.cpp, etc.) to avoid context drift and long-session timeouts.
- **Built-in Web Prep, Curation & LoRA Metadata Workbench**: Zero-dependency preprocessing/deduplication (`SHA-256` + 64-bit `dHash` clustering, side-by-side primary switching, subfolder exclusion/quotas, FPS balanced sampling, read-only resized export + manifest CSV), browser-based dataset curation without OpenCV (EXIF-aware sharpness, resumable VLM QC, saved criteria templates, framing × angle matrix, bulk triage, stratified `Val`, Train/Val or bucket export, safe delete), plus a **LoRA Metadata** tab to scan `.safetensors` files/folders, inspect or edit `__metadata__`, run `auto_lora_metadata` + VLM preview before saving, and optionally strip embedded training configs (`ot_config`, `ss_datasets`, etc.) or local-path fields.
- **Bilingual Web UI (`zh-CN` / `en`)**: Toggle languages from the `EN / 中` chip next to the brand name; defaults to the browser language and persists in `localStorage`.
- **Programmatic trigger word injection**: Validates, deduplicates, and enforces trigger words in Python (`prefix` / `placeholder` / `none` modes) instead of relying on the VLM's memory.
- **Natural-language presets tuned for Krea 2 & MOSS-Image**:
  - `krea2_action` / `krea2_character` / `krea2_style` / `krea2_object`
  - `moss_action` / `moss_character` / `moss_style` / `moss_detailed` (preserves visible text verbatim in quotes for Qwen text encoders)
  - `general_natural`
  - Extend or override presets via a gitignored `presets.local.json` file (see [presets.example.json](./presets.example.json)).
- **On-the-fly resize for inference & fast lazy gallery loading**: Handles EXIF rotation and alpha compositing onto white, downscaling to `max_image_side` (default `1024`) in memory while leaving originals untouched. Opening folders skips eager image-header reads (dimensions populate lazily on thumbnail generation or preview), sidebar thumbnails use `loading="lazy"` + `decoding="async"`, JPEG thumbnails use draft-mode downsampling + `BILINEAR`, and generated thumbnails are cached in both memory and a bounded disk LRU under gitignored `.lora_captioner_cache/thumbs/`.
- **Resume-safe batching**: Skips existing non-empty `.txt` files (and already-checked/low-res CSV rows during curation) by default so interrupted runs resume seamlessly.
- **QC & bulk editing**: Detects missing `.txt`, empty files, stray CJK characters, missing trigger words, leftover markup, and abnormal lengths; supports bulk find/replace (plain or regex), banned-phrase removal, and trigger prepending with dry-run previews.
- **Standalone `scripts/` CLI helpers**: Includes an exact (SHA-256) and near-duplicate (64-bit dHash) image deduper (`dedupe_images.py`), a trainer-agnostic LoRA `.safetensors` metadata writer (`auto_lora_metadata.py`, with built-in atomic writer, optional OneTrainer workspace extraction, and optional local VLM sample inspection), plus legacy standalone scripts for sharpness/VLM screening (`quality_filter.py`) and offline HTML review galleries (`build_review_gallery.py`).

## Installation

```bash
pip install -r requirements.txt
```

Or install as an editable package with optional extras:

```bash
pip install -e ".[web]"      # CLI + local Web Gallery
pip install -e ".[face]"     # Optional InsightFace / ArcFace face screening plugin in Prep / Dedupe
pip install -e ".[filter]"   # Optional scripts/quality_filter.py dependencies
```

> The CLI core only requires `Pillow` plus the Python standard library.

## Quick Start

### 1. Local Web Workbench (recommended)

On Windows, double-click `run_gallery.bat`, or run:

```bash
python -m lora_captioner serve --open
```

You can pass a dataset folder directly:

```bash
python -m lora_captioner serve "/path/to/my_lora_dataset" --open
```

The server listens only on `127.0.0.1:7868` by default:
1. Open **Settings** (top-right) to configure the shared OpenAI-compatible Vision API URL (e.g., `http://127.0.0.1:11434/v1`), API Key, Model ID (**Detect**), and timeout. Use **EN / 中** next to the logo to switch the UI language.
2. Paste your dataset directory path (or click **Browse**) and click **Open**.
3. Switch between **Prep**, **Curation**, **Caption**, and **Metadata** modes from the top bar:
   - **Prep**: After opening a folder, loaded images appear immediately under **All** for browsing and previewing before scanning. Each section in the right panel can run independently without running dedupe first (face plugin status is checked lazily only when you click **Start Face Scan** or click the **Unchecked** badge; **Move Duplicates** still requires a dedupe scan to detect clusters). Scan exact (`SHA-256`) and near-duplicate (`64-bit dHash`) clusters (read-only during scan/export; header shows **Auto-save** and flashes **Saved** on keep/skip changes). Compare cluster members side-by-side (promote any copy or override Keep/Skip), click any cluster image to preview it while staying inside the cluster view with **← Prev / Next →** (or `←/→` keys) and **Back to Cluster**, optionally run the **InsightFace / ArcFace face screening plugin** (`pip install -e ".[face]"`, or click the one-click **Install Plugin** button directly in the card to install missing packages and reload in-place) to flag no-face, multi-face, low-similarity, tiny-face, or extreme yaw shots with manual reference faces or auto single-face centroid, exclude subfolders or set per-folder quotas, run balanced sampling (optional target total, landscape ratio %, blurriest drop %, dHash FPS max-diversity sampling), export resized lightweight JPEG copies (or copy/hardlink) with `prep_manifest.csv` (including optional face/pose/framing columns; choose **If non-empty → Keep & append (auto-rename)** to keep existing files, auto-avoid name/stem collisions, and merge `prep_manifest.csv`, or keep the default **Ask & overwrite**), or **move detected duplicate originals into a quarantine folder** (reusing `scripts/dedupe_images.py` helpers, with confirmation prompt, relative paths, optional sidecar `.txt`, and `dedupe_move_report.csv`). Default export and quarantine folders always follow the currently opened dataset, and all prep batch jobs (dedupe scan, face scan, plugin install, export, and move duplicates) share the top progress bar (with cancel support where safe). Then jump straight into **Curation** or **Caption**.
   - **Curation**: Click **QC / CSV** to run resumable sharpness + structured VLM checks (with save/overwrite/delete criteria templates, optional base CSV skipping, and **Non-candidates only** to re-run everything outside `train_candidates` while keeping existing candidate rows intact; header shows **Auto-save** and flashes **Saved** when marks or buckets are updated), triage images (`T` Train · `V` Val · `S` Skip · `←/→` navigate), click **Re-check** on individual images to enqueue them into a FIFO re-check queue (live corner badges, status bar, and cancel button—no 409 rejection when another re-check or batch QC job is already running), manually override an image's bucket via **Set Bucket** (persisted in the CSV `bucket_override` column; press `Enter` in the sharpness box to adjust the automatic threshold), filter via the framing × angle matrix, pick stratified `Val` samples, then click **Export** to export `train/` & `val/` or per-bucket review folders (defaults to **Ask & overwrite** for non-empty folders, or switch **If non-empty** to **Keep & append (auto-rename)** to preserve existing files and avoid name/sidecar `.txt` collisions; bucket overwrite also offers an optional full-directory clear) and jump straight into captioning `train/`.
   - **Caption**: Click **Batch Caption**, pick a preset (e.g. `krea2_character` or `moss_character`), set your trigger word, optionally configure `Think Budget` / **Disable thinking**, optionally enable **Generate Chinese ref** (stored separately in gitignored `caption_translations.local.json` and shown in a collapsible read-only zone below the English editor — never written to `.txt`, automatically flagged when the English text is edited, propagated into exported `train/` & `val/` splits, and matched across moved/copied folders by exact caption hash; explicit clears only hide it in the current folder), pick or save/overwrite/delete reusable extra instruction presets, and start. Review and tweak captions in the zone-based 3-pane editor (`Ctrl+S` save, `Ctrl+Enter` save & next, `Alt+←/→` navigate, click image to zoom and drag to pan across Prep/Curation/Caption previews), where the caption zone header shows live **Saved / Unsaved** status and disables **Save / Revert** when clean. Click **Params** next to **VLM Re-caption** to reuse the same shared parameter modal (with batch-only options hidden) for single-image re-captioning, or type optional revision notes (Chinese or English) directly in the **Revision Note** zone and press `Ctrl+Enter` (or click **Revise**) to have the VLM re-examine the image and revise the current caption. During a single-worker batch caption job, single-image VLM re-captions enter a **high-priority preemption queue** (running right after the current batch image finishes, showing live queue position, blocking image, elapsed/wait time, cancel button, and corner badges without locking other images; the batch job automatically skips images already updated manually). While a batch caption job is active or has just finished for the current folder, compact **Run Pending / Run Done / Run Failed** filters and corner badges (`✓ Run` / `FAIL`) let you distinguish this run from older `.txt` captions without resetting disk status. Quoted short text inside captions no longer triggers false `contains_cjk` warnings, and flagged captions offer a **Mark OK / Restore check** button (hash-scoped in gitignored `caption_overrides.local.json`, so editing or re-captioning automatically re-runs checks without modifying `.txt` files).
   - **Metadata**: Scan a `.safetensors` file or folder (picking a folder via **Browse** auto-scans and replaces the list by default; check **Append** to prepend and merge multiple folders, click **Clear** to reset the list without deleting files, click `×` on individual items, or click top-right **Refresh** to drop missing files and pick up newly added ones), filter by status or filename search, and inspect missing `trigger_word` / `description` or embedded training configs / local-path fields. Open **Model Settings** (top-right) to configure default root folders, default `trainer` / `author` / `license` / `recommended_weight`, auto-strip embedded configs, sampling caps, resize `max_side`, caption truncation, trigger threshold, validation captions/images inclusion, output language, length hints, `temperature` / `max_tokens`, reasoning toggle, and custom VLM base rules. The editor header shows live **Saved / Unsaved** status and keeps unsaved drafts in memory when switching between LoRAs (click **Reload** to discard), each LoRA remembers its own paths and optional extra VLM instructions, every folder input has **Browse** + history autocomplete + live directory validation, and **Auto-match** fills `workspace` / `train` / `val` / `samples` from your root folders. Across all workspaces and modals, text inputs fill their dedicated zones (no direct textarea drag handles); drag any pane or zone divider to resize (clamped to keep neighboring zones and action buttons visible; double-click to reset). Common actions (browse folder, refresh, settings, prev/next, undo, save, delete, clear, params, and collapse/expand chevrons) use compact icon buttons with hover tooltips, and secondary zones—Prep cards, Curation advanced filters / QC details / notes / draft caption, Caption Chinese ref / revision note, and Metadata linked folders—can be collapsed, with layout sizes and collapse states persisted in `localStorage`. Detailed technical notes appear on hover tooltips to keep visible copy concise. Preview facts or VLM summary before saving, and strip detected config fields if desired.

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

### 3. Standalone Utilities (`scripts/`)

> Note: The built-in **Curation** mode in the Web Workbench (`lora_captioner/curation.py`), `scripts/dedupe_images.py`, and `scripts/auto_lora_metadata.py` only require `Pillow` + stdlib. Only the legacy standalone `scripts/quality_filter.py` script needs the optional `filter` extra below.

```bash
# Exact (SHA-256) and near-duplicate (64-bit dHash) detection (dry-run by default)
python scripts/dedupe_images.py --images ./datasets/raw --report ./datasets/reports/dedupe_report.csv
python scripts/dedupe_images.py --images ./datasets/raw --move-to ./datasets/raw/_dupes

# Auto-write LoRA .safetensors __metadata__ (trainer-agnostic, dry-run by default)
python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --dataset ./datasets/final/my_run/train --val-dataset ./datasets/final/my_run/val
# Write metadata in place (add --use-vlm to inspect sample images + captions via config.local.json; --extra-instructions emphasizes specific aspects)
python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --dataset ./datasets/final/my_run/train --samples /path/to/samples --use-vlm --disable-reasoning --extra-instructions "Emphasize lighting mood and fabric textures." --apply
# Optional: OneTrainer workspace (+ local VLM summary; auto-reads config, step/epoch, concepts & samples/)
python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --workspace /path/to/trainer/workspace/my_run --dataset ./datasets/final/my_run/train --val-dataset ./datasets/final/my_run/val --use-vlm --disable-reasoning --apply

# Compare LoRA weight delta Frobenius norms (||B @ A||_F; requires torch + safetensors)
python scripts/check_lora_norm.py /path/to/lora_a.safetensors /path/to/lora_b.safetensors

# Legacy standalone CLI screening (optional dependency: opencv-python, numpy, requests)
pip install -e ".[filter]"

# 1. Compute sharpness metrics + run VLM structured QC -> datasets/reports/curation_report.csv
python scripts/quality_filter.py --images ./datasets/raw --out ./datasets/reports/curation_report.csv --api-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b

# 2. Generate offline HTML review gallery -> datasets/review/review_gallery.html (add --lang zh for review_gallery_zh.html, or --lang both)
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --out ./datasets/review

# 3. Export train/val folders from selection.json -> datasets/final/
python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --apply ./selection.json --dataset-out ./datasets/final
```

`auto_lora_metadata.py` works with any trainer (e.g., kohya_ss / sd-scripts, ai-toolkit, OneTrainer): it inspects the `.safetensors` header directly (`lora_rank`, text-encoder weights), counts `train`/`val` images, auto-detects the majority `trigger_word` (≥ 70% of `.txt` captions), and optionally reads OneTrainer `config/*.json` + `backup/*/meta.json` when `--workspace` is provided (or accepts `--trainer` / `--samples` directly). It uses a built-in atomic safetensors writer by default — or delegates to OneTrainer's `set_lora_metadata.py` if present/passed via `--set-meta-script` — without embedding local filesystem paths or changing tensor payload bytes (`--embed-config` is opt-in).

`check_lora_norm.py` computes the per-layer Frobenius norm `||B @ A||_F` across matched `lora_A`/`lora_B` (or `lora_down`/`lora_up`) pairs using the identity `sqrt(sum((B^T B) * (A A^T)))` so you can compare update magnitude across checkpoints of the same base model without forming the full dense matrix. Note: this measures change magnitude rather than visual quality, and if `alpha != rank` the effective applied scale is multiplied by `alpha / rank`.

See [scripts/curation_guide.md](./scripts/curation_guide.md) ([中文](./scripts/curation_guide_zh.md)) for the full curation workflow guide.

## Custom Presets

You can create, duplicate, edit, or delete custom presets directly from the Web Workbench — click **Save as Preset** or **Manage Presets** inside the **Batch Caption** modal. Changes are saved atomically to `presets.local.json` (gitignored) and shared with the CLI.

Alternatively, copy `presets.example.json` to `presets.local.json` and edit it manually. Custom IDs are loaded alongside built-in presets and can override built-ins with the same `id` (deleting an override restores the built-in default).

## Project Structure

```text
lora_captioner/
├── config.py        # Config I/O, URL normalization, masked public view, saved curation prefs
├── presets.py       # Built-in Krea 2 / MOSS-Image presets + presets.local.json loader
├── image_utils.py   # Directory scanning, safe path checks, EXIF/RGB handling, VLM encoding, thumbnails
├── vlm_client.py    # Zero-dependency OpenAI-compatible VLM client (urllib.request)
├── text_utils.py    # Output cleanup, trigger enforcement, atomic writes, QC, bulk edits
├── engine.py        # Stateless batch captioning engine
├── prep.py          # Zero-dependency dedupe clustering, balanced sampling, export & move helpers
├── face_filter.py   # Optional InsightFace / ArcFace face screening plugin
├── curation.py      # Built-in sharpness/VLM QC engine, bucketing, triage, CSV/meta I/O, export
├── lora_metadata.py # Trainer-agnostic safetensors metadata inspector, VLM summarizer & atomic writer
├── i18n.py          # Request-scoped bilingual backend message helper (en / zh-CN)
├── cli.py           # CLI entry point
└── web/             # FastAPI backend + vanilla HTML/CSS/JS workbench (i18n.js for zh-CN/en)
scripts/             # Standalone utilities (dedupe_images.py, auto_lora_metadata.py, check_lora_norm.py) and legacy screening/HTML review scripts
datasets/            # Gitignored local workspace (raw/, reports/, review/, final/)
tests/               # Unit and end-to-end API tests (no network/socket required)
```

## Testing

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](./LICENSE)
