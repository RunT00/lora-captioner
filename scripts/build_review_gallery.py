#!/usr/bin/env python3
"""
Bucket candidate images from curation_report.csv (or any compatible report) and
generate an offline HTML review gallery (Train / Val / Skip triage, same-resolution
cluster warnings, keyboard lightbox, selection.json export).
Use --apply to export a standard train/val dataset with optional sidecar .txt captions.

Common commands:
  1) Bucket and generate offline HTML gallery (default: English review_gallery.html):
     python scripts/build_review_gallery.py
     python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --out ./datasets/review
     # Chinese gallery (review_gallery_zh.html) or both:
     python scripts/build_review_gallery.py --lang zh
     python scripts/build_review_gallery.py --lang both

  2) Export final train/val folders with .txt captions from selection.json:
     python scripts/build_review_gallery.py --csv ./datasets/reports/curation_report.csv --images ./datasets/raw --apply ./selection.json --dataset-out ./datasets/final
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote

# -------- Defaults (overridable via CLI flags) --------
DEFAULT_CSV = "./datasets/reports/curation_report.csv"
DEFAULT_IMAGES_DIR = "./datasets/raw"
DEFAULT_OUT_DIR = "./datasets/review"
DEFAULT_SHARP_THRESHOLD = 25.0
DEFAULT_DATASET_OUT = "./datasets/final"

# Reuse unified bucketing rules from lora_captioner/curation.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from lora_captioner.curation import (  # noqa: E402
    BUCKETS,
    classify_row,
    parse_bool,
    parse_float,
    parse_int,
)

_ZH_BUCKET_LABELS = {
    "train_candidates": "候选训练图（无水印、无裁切、清晰且匹配主题）",
    "watermark_review": "水印待审（其余均合格，可评估去水印/裁边）",
    "needs_review": "待复核（无水印且匹配主题，低锐度/疑似裁切或模糊）",
    "target_mismatch": "主题不符（画质干净，可供其他主题复用）",
    "rejected": "淘汰图（硬伤或主题不符且有缺陷）",
}

_HTML_I18N = {
    "en": {
        "html_lang": "en",
        "title": "LoRA Dataset Review Gallery",
        "unset": "Unset",
        "export_json": "Export selection.json",
        "export_train_txt": "Export Train list",
        "import_json": "Import JSON",
        "reset_defaults": "Reset defaults",
        "angle_all": "Angle: All",
        "angle_prefix": "Angle: ",
        "framing_all": "Framing: All",
        "framing_prefix": "Framing: ",
        "status_all": "Status: All",
        "sort_sharp_desc": "Sort: sharpness desc",
        "sort_sharp_asc": "Sort: sharpness asc",
        "sort_res_group": "Sort: same-res clusters first",
        "sort_file_asc": "Sort: filename A->Z",
        "sort_area_desc": "Sort: pixel area desc",
        "search_placeholder": "Search filename / note / caption...",
        "only_clusters": "Only same-res clusters (>=2)",
        "prev": "<- Prev",
        "next": "Next ->",
        "lb_hint": "Shortcuts: <- / -> navigate · T Train · V Val · S Skip · Esc close",
        "none": "None",
        "train_angles": "Train angles: ",
        "train_framings": "Train framing: ",
        "meta_fmt": "{n} images · sharp >= {thr} · {csv}",
        "all": "All",
        "showing_fmt": "Showing {n}",
        "empty": "No images match the current filters.",
        "tag_clean": "clean",
        "tag_wm": "watermark/text",
        "tag_occ": "cropped?",
        "tag_lowres": "short<700",
        "cluster_fmt": "same-res x{n}",
        "missing_img": "Source image missing",
        "imported_fmt": "Imported: Train {t}, Val {v}, Skip {s}",
        "import_failed": "Import failed: ",
        "reset_confirm": "Reset to defaults (only train_candidates pre-selected as Train)?",
    },
    "zh": {
        "html_lang": "zh-CN",
        "title": "LoRA 数据集人工点选台",
        "unset": "未标记",
        "export_json": "导出 selection.json",
        "export_train_txt": "导出 Train 列表",
        "import_json": "导入 JSON",
        "reset_defaults": "重置默认",
        "angle_all": "视角: 全部",
        "angle_prefix": "视角: ",
        "framing_all": "景别: 全部",
        "framing_prefix": "景别: ",
        "status_all": "状态: 全部",
        "sort_sharp_desc": "排序: sharpness 降序",
        "sort_sharp_asc": "排序: sharpness 升序",
        "sort_res_group": "排序: 同分辨率扎堆优先",
        "sort_file_asc": "排序: 文件名 A→Z",
        "sort_area_desc": "排序: 分辨率像素降序",
        "search_placeholder": "搜索文件名 / note / caption...",
        "only_clusters": "仅看同分辨率组 (≥2张)",
        "prev": "← 上一张",
        "next": "下一张 →",
        "lb_hint": "快捷键：← / → 切换 · T 设为 Train · V 设为 Val · S 设为 Skip · Esc 关闭",
        "none": "无",
        "train_angles": "Train 视角：",
        "train_framings": "Train 景别：",
        "meta_fmt": "共 {n} 张 · 锐度阈值 {thr} · 来源 {csv}",
        "all": "全部",
        "showing_fmt": "当前显示 {n} 张",
        "empty": "当前筛选条件下没有图片。",
        "tag_clean": "干净",
        "tag_wm": "水印/字",
        "tag_occ": "疑似裁切",
        "tag_lowres": "短边<700",
        "cluster_fmt": "同分辨率 ×{n}",
        "missing_img": "未找到原图",
        "imported_fmt": "已导入：Train {t}，Val {v}，Skip {s}",
        "import_failed": "导入失败：",
        "reset_confirm": "确定重置为默认标记（仅 train_candidates 预选为 Train）吗？",
    },
}


def load_csv_rows(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            fname = str(r.get("file") or "").strip()
            if not fname:
                continue
            if str(r.get("skip") or "").strip():
                continue
            rows.append(r)
    return rows


def place_file(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def resolve_rel_path(from_dir: Path, target: Path) -> str:
    try:
        rel = os.path.relpath(target, start=from_dir)
    except ValueError:
        return target.resolve().as_uri()
    return "/".join(quote(part) for part in Path(rel).parts)


def buckets_for_lang(lang: str) -> list[list[str]]:
    if lang == "zh":
        return [[k, _ZH_BUCKET_LABELS.get(k, label)] for k, label in BUCKETS]
    return [[k, label] for k, label in BUCKETS]


def build_html(items: list[dict], meta: dict, lang: str = "en") -> str:
    ui = _HTML_I18N["zh" if lang == "zh" else "en"]
    meta_out = {**meta, "buckets": buckets_for_lang(lang), "lang": lang}
    payload = {"meta": meta_out, "items": items, "ui": ui}
    json_str = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="{ui['html_lang']}">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{ui['title']}</title>
<style>
  :root {{
    --bg: #0f1115;
    --panel: #171a21;
    --card: #1d212b;
    --border: #2c3240;
    --text: #e6eaf2;
    --muted: #98a2b3;
    --train: #16a34a;
    --train-bg: rgba(22, 163, 74, 0.22);
    --val: #2563eb;
    --val-bg: rgba(37, 99, 235, 0.22);
    --skip: #dc2626;
    --skip-bg: rgba(220, 38, 38, 0.2);
    --warn: #d97706;
    --warn-bg: rgba(217, 119, 6, 0.16);
    --accent: #60a5fa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.4;
  }}
  .sticky-top {{
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(15, 17, 21, 0.96);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 12px 16px 10px;
  }}
  .header-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }}
  h1 {{
    margin: 0;
    font-size: 17px;
    font-weight: 650;
    letter-spacing: 0.2px;
  }}
  .subtitle {{
    color: var(--muted);
    font-size: 12px;
    margin-left: 8px;
    font-weight: 400;
  }}
  .stats-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    font-size: 12px;
  }}
  .stat-pill {{
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel);
  }}
  .stat-pill.train {{ border-color: var(--train); background: var(--train-bg); color: #86efac; }}
  .stat-pill.val {{ border-color: var(--val); background: var(--val-bg); color: #93c5fd; }}
  .stat-pill.skip {{ border-color: var(--skip); background: var(--skip-bg); color: #fca5a5; }}
  .dist-bar {{
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 6px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 10px 0 8px;
  }}
  .tab {{
    cursor: pointer;
    padding: 5px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--muted);
    font-size: 12px;
    transition: all 0.12s;
  }}
  .tab:hover {{ color: var(--text); border-color: #4b5563; }}
  .tab.active {{
    background: #2563eb;
    border-color: #3b82f6;
    color: #fff;
    font-weight: 600;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }}
  select, input[type="text"], button {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 9px;
    font-size: 12px;
  }}
  input[type="text"] {{ width: 190px; }}
  button {{ cursor: pointer; }}
  button:hover {{ border-color: #6b7280; background: #222733; }}
  button.primary {{
    background: #16a34a;
    border-color: #16a34a;
    color: #fff;
    font-weight: 600;
  }}
  button.primary:hover {{ background: #15803d; }}
  .chk-label {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }}
  .grid {{
    padding: 16px;
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(270px, 1fr));
    gap: 14px;
  }}
  .card {{
    background: var(--card);
    border: 2px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: border-color 0.12s, opacity 0.12s;
  }}
  .card.status-train {{ border-color: var(--train); }}
  .card.status-val {{ border-color: var(--val); }}
  .card.status-skip {{ border-color: var(--skip); opacity: 0.62; }}
  .thumb-wrap {{
    position: relative;
    background: #0b0d11;
    aspect-ratio: 4 / 3;
    overflow: hidden;
    cursor: zoom-in;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .thumb-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
  }}
  .missing-tip {{
    color: #fca5a5;
    font-size: 12px;
    padding: 10px;
    text-align: center;
  }}
  .badge-top-left {{
    position: absolute;
    top: 6px;
    left: 6px;
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 6px;
    border-radius: 5px;
    background: rgba(0, 0, 0, 0.72);
    color: #fff;
  }}
  .badge-top-right {{
    position: absolute;
    top: 6px;
    right: 6px;
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 6px;
    border-radius: 5px;
    background: rgba(217, 119, 6, 0.92);
    color: #fff;
  }}
  .card-body {{
    padding: 9px 10px 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    flex: 1;
  }}
  .fname {{
    font-size: 13px;
    font-weight: 650;
    word-break: break-all;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 6px;
  }}
  .sharp-num {{
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    color: #fde68a;
    white-space: nowrap;
  }}
  .tags {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    font-size: 11px;
  }}
  .tag {{
    padding: 1px 6px;
    border-radius: 4px;
    background: #252b38;
    color: #cbd5e1;
  }}
  .tag.wm {{ background: rgba(239, 68, 68, 0.22); color: #fca5a5; }}
  .tag.occ {{ background: rgba(245, 158, 11, 0.22); color: #fcd34d; }}
  .tag.clean {{ background: rgba(34, 197, 94, 0.18); color: #86efac; }}
  .tag.lowres {{ background: rgba(168, 85, 247, 0.22); color: #d8b4fe; }}
  .note {{
    font-size: 11px;
    color: #fcd34d;
    background: var(--warn-bg);
    border-left: 2px solid var(--warn);
    padding: 3px 6px;
    border-radius: 3px;
  }}
  .caption {{
    font-size: 11px;
    color: var(--muted);
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
    flex: 1;
  }}
  .btn-group {{
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 5px;
    margin-top: 2px;
  }}
  .btn-group button {{
    padding: 5px 0;
    font-weight: 600;
    font-size: 11.5px;
  }}
  .btn-group button.active-train {{ background: var(--train); border-color: var(--train); color: #fff; }}
  .btn-group button.active-val {{ background: var(--val); border-color: var(--val); color: #fff; }}
  .btn-group button.active-skip {{ background: var(--skip); border-color: var(--skip); color: #fff; }}
  .empty {{
    grid-column: 1 / -1;
    text-align: center;
    padding: 50px 20px;
    color: var(--muted);
  }}
  .lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(6, 7, 10, 0.94);
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 16px;
  }}
  .lightbox.open {{ display: flex; }}
  .lb-img-wrap {{
    max-width: 94vw;
    max-height: 76vh;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .lb-img-wrap img {{
    max-width: 94vw;
    max-height: 76vh;
    object-fit: contain;
    border-radius: 6px;
  }}
  .lb-meta {{
    margin-top: 10px;
    max-width: 900px;
    width: 100%;
    text-align: center;
    font-size: 12.5px;
  }}
  .lb-caption {{
    color: var(--muted);
    margin-top: 4px;
    font-size: 12px;
  }}
  .lb-actions {{
    margin-top: 10px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    align-items: center;
  }}
  .lb-hint {{
    color: #6b7280;
    font-size: 11px;
    margin-top: 6px;
  }}
  .lb-close {{
    position: fixed;
    top: 14px;
    right: 18px;
    font-size: 20px;
    padding: 4px 11px;
  }}
</style>
</head>
<body>

<div class="sticky-top">
  <div class="header-row">
    <div>
      <h1>{ui['title']}<span class="subtitle" id="meta-info"></span></h1>
    </div>
    <div class="stats-row">
      <span class="stat-pill train" id="count-train">Train: 0</span>
      <span class="stat-pill val" id="count-val">Val: 0</span>
      <span class="stat-pill skip" id="count-skip">Skip: 0</span>
      <span class="stat-pill" id="count-unset">{ui['unset']}: 0</span>
      <button class="primary" onclick="exportSelectionJson()">{ui['export_json']}</button>
      <button onclick="exportTrainTxt()">{ui['export_train_txt']}</button>
      <button onclick="document.getElementById('import-file').click()">{ui['import_json']}</button>
      <input type="file" id="import-file" accept=".json" style="display:none" onchange="importSelectionJson(event)">
      <button onclick="resetSelections()">{ui['reset_defaults']}</button>
    </div>
  </div>
  <div class="dist-bar" id="dist-bar"></div>
  <div class="tabs" id="bucket-tabs"></div>
  <div class="controls">
    <select id="filter-angle" onchange="render()">
      <option value="">{ui['angle_all']}</option>
    </select>
    <select id="filter-framing" onchange="render()">
      <option value="">{ui['framing_all']}</option>
    </select>
    <select id="filter-status" onchange="render()">
      <option value="">{ui['status_all']}</option>
      <option value="train">Train</option>
      <option value="val">Val</option>
      <option value="skip">Skip</option>
      <option value="unset">{ui['unset']}</option>
    </select>
    <select id="sort-by" onchange="render()">
      <option value="sharp_desc">{ui['sort_sharp_desc']}</option>
      <option value="sharp_asc">{ui['sort_sharp_asc']}</option>
      <option value="res_group">{ui['sort_res_group']}</option>
      <option value="file_asc">{ui['sort_file_asc']}</option>
      <option value="area_desc">{ui['sort_area_desc']}</option>
    </select>
    <input type="text" id="search-box" placeholder="{ui['search_placeholder']}" oninput="render()">
    <label class="chk-label">
      <input type="checkbox" id="only-clusters" onchange="render()">{ui['only_clusters']}
    </label>
    <span style="margin-left:auto;font-size:12px;color:var(--muted)" id="showing-count"></span>
  </div>
</div>

<div class="grid" id="grid"></div>

<div class="lightbox" id="lightbox" onclick="if(event.target===this) closeLightbox()">
  <button class="lb-close" onclick="closeLightbox()">×</button>
  <div class="lb-img-wrap"><img id="lb-img" src="" alt=""></div>
  <div class="lb-meta">
    <div id="lb-title" style="font-weight:650"></div>
    <div id="lb-note" class="note" style="display:none;margin-top:6px;text-align:left"></div>
    <div id="lb-caption" class="lb-caption"></div>
    <div class="lb-actions">
      <button onclick="stepLightbox(-1)">{ui['prev']}</button>
      <button id="lb-btn-train" onclick="setLightboxStatus('train')">Train (T)</button>
      <button id="lb-btn-val" onclick="setLightboxStatus('val')">Val (V)</button>
      <button id="lb-btn-skip" onclick="setLightboxStatus('skip')">Skip (S)</button>
      <button onclick="stepLightbox(1)">{ui['next']}</button>
    </div>
    <div class="lb-hint">{ui['lb_hint']}</div>
  </div>
</div>

<script id="gallery-data" type="application/json">{json_str}</script>
<script>
const DATA = JSON.parse(document.getElementById("gallery-data").textContent);
const ITEMS = DATA.items;
const META = DATA.meta;
const UI = DATA.ui;
const STORAGE_KEY = "lora_curation_v1_" + META.csv_name + "_" + ITEMS.length;

let activeBucket = "train_candidates";
let visibleItems = [];
let lbIndex = -1;

function defaultSelections() {{
  const map = {{}};
  for (const it of ITEMS) {{
    if (it.bucket === "train_candidates") map[it.file] = "train";
  }}
  return map;
}}

let selections = (() => {{
  try {{
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw);
  }} catch (_) {{}}
  return defaultSelections();
}})();

function saveSelections() {{
  try {{
    localStorage.setItem(STORAGE_KEY, JSON.stringify(selections));
  }} catch (_) {{}}
}}

function esc(str) {{
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}}

function getStatus(file) {{
  return selections[file] || "unset";
}}

function setStatus(file, status) {{
  if (selections[file] === status || status === "unset") {{
    delete selections[file];
  }} else {{
    selections[file] = status;
  }}
  saveSelections();
  updateStats();
  const card = document.querySelector(`[data-file="${{CSS.escape(file)}}"]`);
  if (card) {{
    const st = getStatus(file);
    card.className = "card status-" + st;
    card.querySelectorAll(".btn-group button").forEach((b) => {{
      const target = b.dataset.st;
      b.className = st === target ? "active-" + target : "";
    }});
  }}
  if (lbIndex >= 0 && visibleItems[lbIndex] && visibleItems[lbIndex].file === file) {{
    updateLightboxButtons(file);
  }}
}}

function updateStats() {{
  let train = 0, val = 0, skip = 0;
  const angleCounts = {{}};
  const framingCounts = {{}};
  for (const it of ITEMS) {{
    const st = getStatus(it.file);
    if (st === "train") {{
      train++;
      angleCounts[it.angle] = (angleCounts[it.angle] || 0) + 1;
      framingCounts[it.framing] = (framingCounts[it.framing] || 0) + 1;
    }} else if (st === "val") {{
      val++;
    }} else if (st === "skip") {{
      skip++;
    }}
  }}
  const unset = ITEMS.length - train - val - skip;
  document.getElementById("count-train").textContent = `Train: ${{train}}`;
  document.getElementById("count-val").textContent = `Val: ${{val}}`;
  document.getElementById("count-skip").textContent = `Skip: ${{skip}}`;
  document.getElementById("count-unset").textContent = `${{UI.unset}}: ${{unset}}`;

  const fmtMap = (obj) => Object.entries(obj).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${{k}}:${{v}}`).join(" · ") || UI.none;
  document.getElementById("dist-bar").innerHTML =
    `<span><strong>${{esc(UI.train_angles)}}</strong>${{esc(fmtMap(angleCounts))}}</span>` +
    `<span><strong>${{esc(UI.train_framings)}}</strong>${{esc(fmtMap(framingCounts))}}</span>`;
}}

function buildControls() {{
  document.getElementById("meta-info").textContent = UI.meta_fmt
    .replace("{{n}}", ITEMS.length)
    .replace("{{thr}}", META.sharp_threshold)
    .replace("{{csv}}", META.csv_name);

  const counts = {{ all: ITEMS.length }};
  for (const it of ITEMS) counts[it.bucket] = (counts[it.bucket] || 0) + 1;

  const tabsEl = document.getElementById("bucket-tabs");
  const tabDefs = [["all", UI.all, counts.all]];
  for (const [key, label] of META.buckets) {{
    tabDefs.push([key, label, counts[key] || 0]);
  }}
  tabsEl.innerHTML = tabDefs.map(([k, label, cnt]) =>
    `<button class="tab ${{activeBucket === k ? "active" : ""}}" onclick="selectBucket('${{k}}')">${{esc(label)}} (${{cnt}})</button>`
  ).join("");

  const angles = [...new Set(ITEMS.map((i) => i.angle))].sort();
  const angleSel = document.getElementById("filter-angle");
  for (const a of angles) {{
    const opt = document.createElement("option");
    opt.value = a;
    opt.textContent = UI.angle_prefix + a;
    angleSel.appendChild(opt);
  }}

  const framings = [...new Set(ITEMS.map((i) => i.framing))].sort();
  const frSel = document.getElementById("filter-framing");
  for (const f of framings) {{
    const opt = document.createElement("option");
    opt.value = f;
    opt.textContent = UI.framing_prefix + f;
    frSel.appendChild(opt);
  }}
}}

function selectBucket(bucket) {{
  activeBucket = bucket;
  document.querySelectorAll(".tab").forEach((el) => el.classList.remove("active"));
  renderTabsActive();
  render();
}}

function renderTabsActive() {{
  const keys = ["all", ...META.buckets.map((b) => b[0])];
  document.querySelectorAll("#bucket-tabs .tab").forEach((el, idx) => {{
    el.classList.toggle("active", keys[idx] === activeBucket);
  }});
}}

function render() {{
  const fAngle = document.getElementById("filter-angle").value;
  const fFraming = document.getElementById("filter-framing").value;
  const fStatus = document.getElementById("filter-status").value;
  const sortBy = document.getElementById("sort-by").value;
  const q = document.getElementById("search-box").value.trim().toLowerCase();
  const onlyClusters = document.getElementById("only-clusters").checked;

  let list = ITEMS.filter((it) => {{
    if (activeBucket !== "all" && it.bucket !== activeBucket) return false;
    if (fAngle && it.angle !== fAngle) return false;
    if (fFraming && it.framing !== fFraming) return false;
    if (fStatus && getStatus(it.file) !== fStatus) return false;
    if (onlyClusters && it.res_group_count < 2) return false;
    if (q) {{
      const hay = `${{it.file}} ${{it.note}} ${{it.caption}} ${{it.w}}x${{it.h}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  if (sortBy === "sharp_desc") {{
    list.sort((a, b) => b.sharpness - a.sharpness);
  }} else if (sortBy === "sharp_asc") {{
    list.sort((a, b) => a.sharpness - b.sharpness);
  }} else if (sortBy === "res_group") {{
    list.sort((a, b) =>
      b.res_group_count - a.res_group_count ||
      a.res_key.localeCompare(b.res_key) ||
      b.sharpness - a.sharpness
    );
  }} else if (sortBy === "file_asc") {{
    list.sort((a, b) => a.file.localeCompare(b.file, undefined, {{ numeric: true }}));
  }} else if (sortBy === "area_desc") {{
    list.sort((a, b) => (b.w * b.h) - (a.w * a.h) || b.sharpness - a.sharpness);
  }}

  visibleItems = list;
  document.getElementById("showing-count").textContent = UI.showing_fmt.replace("{{n}}", list.length);

  const grid = document.getElementById("grid");
  if (!list.length) {{
    grid.innerHTML = `<div class="empty">${{esc(UI.empty)}}</div>`;
    return;
  }}

  grid.innerHTML = list.map((it, idx) => {{
    const st = getStatus(it.file);
    const shortSide = Math.min(it.w, it.h);
    const flags = [];
    if (!it.has_wm && !it.occluded) flags.push(`<span class="tag clean">${{esc(UI.tag_clean)}}</span>`);
    if (it.has_wm) flags.push(`<span class="tag wm">${{esc(UI.tag_wm)}}</span>`);
    if (it.occluded) flags.push(`<span class="tag occ">${{esc(UI.tag_occ)}}</span>`);
    if (shortSide < 700) flags.push(`<span class="tag lowres">${{esc(UI.tag_lowres)}}</span>`);
    const clusterBadge = it.res_group_count >= 2
      ? `<span class="badge-top-right">${{esc(UI.cluster_fmt.replace("{{n}}", it.res_group_count))}}</span>`
      : "";
    const thumbHtml = it.src
      ? `<img src="${{esc(it.src)}}" loading="lazy" alt="${{esc(it.file)}}">`
      : `<div class="missing-tip">${{esc(UI.missing_img)}}<br>${{esc(it.file)}}</div>`;
    const noteHtml = it.note ? `<div class="note">${{esc(it.note)}}</div>` : "";
    return `
      <div class="card status-${{st}}" data-file="${{esc(it.file)}}">
        <div class="thumb-wrap" onclick="openLightbox(${{idx}})">
          ${{thumbHtml}}
          <span class="badge-top-left">${{esc(it.angle)}} · ${{esc(it.framing)}}</span>
          ${{clusterBadge}}
        </div>
        <div class="card-body">
          <div class="fname">
            <span>${{esc(it.file)}}</span>
            <span class="sharp-num">S=${{it.sharpness.toFixed(1)}}</span>
          </div>
          <div class="tags">
            <span class="tag">${{it.w}}×${{it.h}}</span>
            ${{flags.join("")}}
          </div>
          ${{noteHtml}}
          <div class="caption" title="${{esc(it.caption)}}">${{esc(it.caption)}}</div>
          <div class="btn-group">
            <button data-st="train" class="${{st === "train" ? "active-train" : ""}}" onclick="setStatusByIdx(${{idx}}, 'train')">Train</button>
            <button data-st="val" class="${{st === "val" ? "active-val" : ""}}" onclick="setStatusByIdx(${{idx}}, 'val')">Val</button>
            <button data-st="skip" class="${{st === "skip" ? "active-skip" : ""}}" onclick="setStatusByIdx(${{idx}}, 'skip')">Skip</button>
          </div>
        </div>
      </div>`;
  }}).join("");
}}

function setStatusByIdx(idx, status) {{
  const it = visibleItems[idx];
  if (it) setStatus(it.file, status);
}}

function openLightbox(idx) {{
  if (idx < 0 || idx >= visibleItems.length) return;
  lbIndex = idx;
  const it = visibleItems[idx];
  document.getElementById("lb-img").src = it.src || "";
  document.getElementById("lb-title").textContent =
    `[${{idx + 1}}/${{visibleItems.length}}] ${{it.file}} · ${{it.w}}×${{it.h}} · sharpness=${{it.sharpness.toFixed(2)}} · ${{it.angle}} · ${{it.framing}} (${{it.bucket}})`;
  const noteEl = document.getElementById("lb-note");
  if (it.note) {{
    noteEl.style.display = "block";
    noteEl.textContent = "Note: " + it.note;
  }} else {{
    noteEl.style.display = "none";
  }}
  document.getElementById("lb-caption").textContent = it.caption;
  updateLightboxButtons(it.file);
  document.getElementById("lightbox").classList.add("open");
}}

function updateLightboxButtons(file) {{
  const st = getStatus(file);
  document.getElementById("lb-btn-train").className = st === "train" ? "active-train" : "";
  document.getElementById("lb-btn-val").className = st === "val" ? "active-val" : "";
  document.getElementById("lb-btn-skip").className = st === "skip" ? "active-skip" : "";
}}

function setLightboxStatus(st) {{
  if (lbIndex < 0 || !visibleItems[lbIndex]) return;
  setStatus(visibleItems[lbIndex].file, st);
}}

function stepLightbox(delta) {{
  if (!visibleItems.length) return;
  const next = (lbIndex + delta + visibleItems.length) % visibleItems.length;
  openLightbox(next);
}}

function closeLightbox() {{
  document.getElementById("lightbox").classList.remove("open");
  lbIndex = -1;
}}

document.addEventListener("keydown", (e) => {{
  if (lbIndex < 0) return;
  if (e.key === "Escape") closeLightbox();
  else if (e.key === "ArrowLeft") stepLightbox(-1);
  else if (e.key === "ArrowRight") stepLightbox(1);
  else if (e.key.toLowerCase() === "t") setLightboxStatus("train");
  else if (e.key.toLowerCase() === "v") setLightboxStatus("val");
  else if (e.key.toLowerCase() === "s") setLightboxStatus("skip");
}});

function downloadText(filename, content, mime) {{
  const blob = new Blob([content], {{ type: mime }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}}

function exportSelectionJson() {{
  const train = [], val = [], skip = [];
  for (const it of ITEMS) {{
    const st = getStatus(it.file);
    if (st === "train") train.push(it.file);
    else if (st === "val") val.push(it.file);
    else if (st === "skip") skip.push(it.file);
  }}
  const out = {{
    csv_name: META.csv_name,
    counts: {{ train: train.length, val: val.length, skip: skip.length }},
    train,
    val,
    skip,
  }};
  downloadText("selection.json", JSON.stringify(out, null, 2), "application/json;charset=utf-8");
}}

function exportTrainTxt() {{
  const train = ITEMS.filter((it) => getStatus(it.file) === "train").map((it) => it.file);
  downloadText("train_files.txt", train.join("\\n") + "\\n", "text/plain;charset=utf-8");
}}

function importSelectionJson(event) {{
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const obj = JSON.parse(String(reader.result));
      const next = {{}};
      for (const f of obj.train || []) next[f] = "train";
      for (const f of obj.val || []) next[f] = "val";
      for (const f of obj.skip || []) next[f] = "skip";
      selections = next;
      saveSelections();
      updateStats();
      render();
      alert(UI.imported_fmt
        .replace("{{t}}", (obj.train || []).length)
        .replace("{{v}}", (obj.val || []).length)
        .replace("{{s}}", (obj.skip || []).length));
    }} catch (err) {{
      alert(UI.import_failed + err);
    }}
  }};
  reader.readAsText(file, "utf-8");
  event.target.value = "";
}}

function resetSelections() {{
  if (!confirm(UI.reset_confirm)) return;
  selections = defaultSelections();
  saveSelections();
  updateStats();
  render();
}}

buildControls();
updateStats();
render();
</script>
</body>
</html>
"""


def run_apply(csv_path: Path, images_dir: Path, selection_path: Path, dataset_out: Path, copy_mode: str, write_captions: bool) -> None:
    if not selection_path.exists():
        raise FileNotFoundError(f"selection.json not found: {selection_path}")
    sel = json.loads(selection_path.read_text(encoding="utf-8"))
    rows = load_csv_rows(csv_path)
    caption_map = {r["file"].strip(): str(r.get("caption") or "").strip() for r in rows}

    for split in ("train", "val"):
        files = sel.get(split, [])
        split_dir = dataset_out / split
        split_dir.mkdir(parents=True, exist_ok=True)
        copied, missing = 0, []
        for fname in files:
            src = images_dir / fname
            if not src.exists():
                missing.append(fname)
                continue
            dst = split_dir / fname
            place_file(src, dst, copy_mode)
            if write_captions:
                cap = caption_map.get(fname, "")
                (split_dir / f"{Path(fname).stem}.txt").write_text(cap, encoding="utf-8")
            copied += 1
        suffix = " (with sidecar .txt captions)" if write_captions else ""
        print(f"[{split}] Exported {copied}/{len(files)} -> {split_dir}{suffix}")
        if missing:
            print(f"  [WARN] Missing {len(missing)} source image(s): {missing[:10]}")


def output_html_filename(lang: str) -> str:
    return "review_gallery_zh.html" if lang == "zh" else "review_gallery.html"


def run_build(args: argparse.Namespace) -> None:
    csv_path = Path(args.csv)
    images_dir = Path(args.images)
    out_dir = Path(args.out)

    rows = load_csv_rows(csv_path)
    if not rows:
        print(f"[ERR] No valid rows found in {csv_path}.", file=sys.stderr)
        sys.exit(1)

    if not images_dir.exists():
        print(
            f"[WARN] Images directory not found: {images_dir.resolve()} "
            "(HTML will still be generated; pass --images to point to source images)"
        )

    res_counter = Counter(f"{parse_int(r.get('w'))}x{parse_int(r.get('h'))}" for r in rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    bucket_counts: Counter[str] = Counter()
    missing_files: list[str] = []
    items: list[dict] = []

    for r in rows:
        fname = str(r["file"]).strip()
        w = parse_int(r.get("w"))
        h = parse_int(r.get("h"))
        sharp = parse_float(r.get("sharpness"))
        wm = parse_bool(r.get("has_watermark_or_text"))
        occ = parse_bool(r.get("occluded_or_cropped"))
        framing = str(r.get("framing") or "").strip()
        angle = str(r.get("angle") or "").strip()
        note = str(r.get("note") or "").strip()
        caption = str(r.get("caption") or "").strip()
        bucket = classify_row(r, args.sharp_threshold)
        bucket_counts[bucket] += 1

        src = images_dir / fname
        img_href = ""
        if src.exists():
            if bucket == "rejected" and args.skip_rejected:
                img_href = resolve_rel_path(out_dir, src)
            else:
                dst = out_dir / bucket / fname
                place_file(src, dst, args.copy_mode)
                img_href = f"{quote(bucket)}/{quote(fname)}"
        else:
            missing_files.append(fname)

        res_key = f"{w}x{h}"
        items.append(
            {
                "file": fname,
                "w": w,
                "h": h,
                "res_key": res_key,
                "res_group_count": res_counter[res_key],
                "sharpness": round(sharp, 2),
                "has_wm": wm,
                "occluded": occ,
                "framing": framing,
                "angle": angle,
                "note": note,
                "caption": caption,
                "bucket": bucket,
                "src": img_href,
            }
        )

    meta = {
        "csv_name": csv_path.name,
        "sharp_threshold": args.sharp_threshold,
    }
    langs = ["en", "zh"] if args.lang == "both" else [args.lang]
    generated: list[Path] = []
    for lang in langs:
        html_path = out_dir / output_html_filename(lang)
        html_path.write_text(build_html(items, meta, lang=lang), encoding="utf-8")
        generated.append(html_path)

    print("=== Bucketing complete ===")
    for key, label in BUCKETS:
        print(f"  {key:26s}: {bucket_counts[key]:3d}  ({label})")
    print(f"  {'total':26s}: {len(items):3d}")
    if missing_files:
        print(f"[WARN] Missing {len(missing_files)} source image(s) in {images_dir} (sample: {missing_files[:5]})")
        print("       Check --images and re-run.")
    for hp in generated:
        print(f"HTML gallery generated: {hp.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bucket candidate images from curation_report.csv and generate offline HTML review galleries."
    )
    parser.add_argument("--csv", default=DEFAULT_CSV, help=f"CSV report path (default: {DEFAULT_CSV})")
    parser.add_argument("--images", default=DEFAULT_IMAGES_DIR, help=f"Source images folder (default: {DEFAULT_IMAGES_DIR})")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help=f"Bucket output & HTML folder (default: {DEFAULT_OUT_DIR})")
    parser.add_argument("--sharp-threshold", type=float, default=DEFAULT_SHARP_THRESHOLD, help=f"Minimum sharpness for train_candidates (default: {DEFAULT_SHARP_THRESHOLD})")
    parser.add_argument("--copy-mode", choices=["copy", "hardlink"], default="copy", help="copy (default, safest) or hardlink (space-saving)")
    parser.add_argument("--skip-rejected", action="store_true", help="Do not copy rejected images; link to originals directly in HTML")
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="en", help="Gallery HTML language: en -> review_gallery.html (default), zh -> review_gallery_zh.html, or both")
    parser.add_argument("--apply", metavar="SELECTION_JSON", help="Export final train/val dataset from selection.json")
    parser.add_argument("--dataset-out", default=DEFAULT_DATASET_OUT, help=f"Output directory for --apply mode (default: {DEFAULT_DATASET_OUT})")
    parser.add_argument("--no-captions", action="store_true", help="Skip writing sidecar .txt captions in --apply mode")
    args = parser.parse_args()

    if args.apply:
        run_apply(
            csv_path=Path(args.csv),
            images_dir=Path(args.images),
            selection_path=Path(args.apply),
            dataset_out=Path(args.dataset_out),
            copy_mode=args.copy_mode,
            write_captions=not args.no_captions,
        )
    else:
        run_build(args)


if __name__ == "__main__":
    main()
