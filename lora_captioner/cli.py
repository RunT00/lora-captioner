"""CLI entry point for lora-captioner."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from pathlib import Path
from typing import List, Optional

from . import __version__
from .config import (
    DEFAULT_CONFIG_PATH,
    load_config,
    save_config,
)
from .engine import CaptionOptions, ItemResult, run_batch
from .image_utils import scan_images
from .presets import list_presets
from .text_utils import bulk_edit_captions, run_qc
from .vlm_client import list_models

_CLI_ISSUE_LABELS = {
    "missing_txt": "missing .txt",
    "empty": "empty",
    "contains_cjk": "contains CJK",
    "missing_trigger": "missing trigger",
    "raw_markup": "raw markup",
    "too_short": "too short",
    "too_long": "too long",
}


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _cmd_init_config(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.api_url:
        cfg.api_url = args.api_url
    if args.model:
        cfg.model = args.model
    if args.api_key:
        cfg.api_key = args.api_key
    out_path = save_config(cfg, Path(args.config) if args.config else DEFAULT_CONFIG_PATH)
    print(f"Saved config to: {out_path}")
    return 0


def _cmd_presets(_args: argparse.Namespace) -> int:
    for p in list_presets():
        print(f"- {p.id:<18} | {p.name}")
        print(f"  {p.description}")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config) if args.config else None)
    api_url = args.api_url or cfg.api_url
    api_key = args.api_key or cfg.api_key
    models = list_models(api_url=api_url, api_key=api_key, timeout_sec=min(30, cfg.timeout_sec))
    if not models:
        print("No models returned by the API.")
        return 0
    print(f"Available models ({len(models)}):")
    for m in models:
        print(f"  - {m}")
    return 0


def _cmd_caption(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config) if args.config else None)
    if args.api_url:
        cfg.api_url = args.api_url
    if args.api_key:
        cfg.api_key = args.api_key
    if args.model:
        cfg.model = args.model
    if args.max_side is not None:
        cfg.max_image_side = args.max_side
    if args.temperature is not None:
        cfg.temperature = args.temperature
    if args.max_tokens is not None:
        cfg.max_tokens = args.max_tokens
    if args.concurrency is not None:
        cfg.concurrency = args.concurrency

    folder = Path(args.folder).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        print(f"Error: directory does not exist -> {folder}", file=sys.stderr)
        return 1

    options = CaptionOptions(
        folder=str(folder),
        preset_id=args.preset or cfg.default_preset,
        trigger_word=args.trigger or "",
        trigger_mode=args.trigger_mode or cfg.trigger_mode,
        trigger_separator=args.trigger_separator if args.trigger_separator is not None else cfg.trigger_separator,
        extra_instructions=args.extra or "",
        recursive=args.recursive,
        skip_existing=not args.overwrite,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        concurrency=args.concurrency or cfg.concurrency,
        model_override=args.model,
    )

    cancel_event = threading.Event()
    mode_tag = " [DRY RUN]" if args.dry_run else ""
    print(
        f"Starting captioning{mode_tag}: {folder}\n"
        f"Preset: {options.preset_id} | Model: {cfg.model or '(unset)'} | "
        f"Trigger: {options.trigger_word or '(none)'} | Concurrency: {options.concurrency}"
    )

    def _on_progress(res: ItemResult, done_n: int, total_n: int) -> None:
        prefix = f"[{done_n}/{total_n}]"
        if res.status == "done":
            preview = res.caption[:90] + ("..." if len(res.caption) > 90 else "")
            print(f"{prefix} OK   {res.rel_path} ({res.elapsed_sec:.1f}s) -> {preview}")
        elif res.status == "skipped":
            print(f"{prefix} SKIP {res.rel_path}")
        elif res.status == "cancelled":
            print(f"{prefix} STOP {res.rel_path}")
        else:
            print(f"{prefix} ERR  {res.rel_path}: {res.error}", file=sys.stderr)

    try:
        summary = run_batch(cfg, options, progress_cb=_on_progress, cancel_event=cancel_event)
    except KeyboardInterrupt:
        cancel_event.set()
        print("\nInterrupted.", file=sys.stderr)
        return 130

    print(
        f"\nDone ({summary.elapsed_sec:.1f}s): "
        f"ok {summary.done} | skipped {summary.skipped} | failed {summary.failed} | total {summary.total}"
    )
    if args.json_out:
        out = Path(args.json_out).expanduser().resolve()
        out.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Exported run report: {out}")
    return 0 if summary.failed == 0 else 2


def _cmd_qc(args: argparse.Namespace) -> int:
    root = Path(args.folder).expanduser().resolve()
    images = scan_images(root, recursive=args.recursive)
    report = run_qc(
        root=root,
        images=images,
        trigger_word=args.trigger or "",
        min_chars=args.min_chars,
        max_chars=args.max_chars,
    )
    print(
        f"QC complete: {report.total_images} images | captioned {report.captioned} | "
        f"issues {report.issue_count}"
    )
    if report.summary:
        parts = [f"{_CLI_ISSUE_LABELS.get(k, k)}={v}" for k, v in sorted(report.summary.items())]
        print("Issues: " + " | ".join(parts))
    for item in report.items:
        labels = ", ".join(_CLI_ISSUE_LABELS.get(c, c) for c in item["issues"])
        print(f"  - {item['rel_path']} [{labels}] ({item['char_count']} chars)")
    return 0 if report.issue_count == 0 else 1


def _cmd_replace(args: argparse.Namespace) -> int:
    root = Path(args.folder).expanduser().resolve()
    images = scan_images(root, recursive=args.recursive)
    remove_list = [x.strip() for x in (args.remove or "").split(",") if x.strip()]
    dry_run = not args.apply
    result = bulk_edit_captions(
        root=root,
        images=images,
        find=args.find or "",
        replace=args.replace or "",
        use_regex=args.regex,
        prepend_trigger=args.prepend_trigger or "",
        separator=args.separator,
        remove_phrases=remove_list,
        dry_run=dry_run,
    )
    tag = "DRY RUN" if dry_run else "APPLIED"
    print(
        f"Bulk edit [{tag}]: scanned {result['scanned']} | skipped uncaptioned {result['skipped']} | "
        f"changed {result['changed_count']}"
    )
    for ch in result["changes"][:20]:
        print(f"\n[{ch['rel_path']}]\n  - {ch['before']}\n  + {ch['after']}")
    if result["changed_count"] > 20:
        print(f"\n... {result['changed_count'] - 20} more omitted")
    if dry_run and result["changed_count"] > 0:
        print("\nTip: pass --apply to write these changes to disk.")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "Error: missing Web Gallery dependencies (fastapi / uvicorn). "
            "Run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    from .web.app import create_app

    app = create_app(config_path=Path(args.config) if args.config else None, initial_folder=args.folder)
    url = f"http://{args.host}:{args.port}"
    print(f"LoRA Captioner Web Workbench running at: {url}")
    print("Press Ctrl+C to stop.")
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lora-captioner",
        description="Local VLM batch LoRA captioning CLI and lightweight Web Workbench for Krea 2 and MOSS-Image.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", help="Custom path to config.local.json")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-config", help="Create or update config.local.json")
    p_init.add_argument("--api-url")
    p_init.add_argument("--api-key")
    p_init.add_argument("--model")
    p_init.set_defaults(func=_cmd_init_config)

    p_presets = sub.add_parser("presets", help="List available captioning presets")
    p_presets.set_defaults(func=_cmd_presets)

    p_models = sub.add_parser("models", help="List models from an OpenAI-compatible VLM endpoint")
    p_models.add_argument("--api-url")
    p_models.add_argument("--api-key")
    p_models.set_defaults(func=_cmd_models)

    p_cap = sub.add_parser("caption", help="Batch-generate sidecar .txt captions with a VLM")
    p_cap.add_argument("folder", help="Image dataset folder")
    p_cap.add_argument("--preset", help="Preset ID (e.g. krea2_character / moss_character)")
    p_cap.add_argument("--trigger", default="", help="Trigger word enforced programmatically in Python")
    p_cap.add_argument("--trigger-mode", choices=("prefix", "placeholder", "none"))
    p_cap.add_argument("--trigger-separator", default=None)
    p_cap.add_argument("--extra", default="", help="Additional dataset instructions")
    p_cap.add_argument("--recursive", action="store_true", help="Scan subdirectories recursively")
    p_cap.add_argument("--overwrite", action="store_true", help="Overwrite existing non-empty .txt files")
    p_cap.add_argument("--dry-run", action="store_true", help="Preview output without writing files")
    p_cap.add_argument("--concurrency", type=int, default=None, help="Worker count (1 recommended for local GPU)")
    p_cap.add_argument("--api-url")
    p_cap.add_argument("--api-key")
    p_cap.add_argument("--model")
    p_cap.add_argument("--max-side", type=int, default=None, help="Max image side in px for VLM (0 = original)")
    p_cap.add_argument("--temperature", type=float, default=None)
    p_cap.add_argument("--max-tokens", type=int, default=None)
    p_cap.add_argument("--json-out", help="Export run summary as JSON")
    p_cap.set_defaults(func=_cmd_caption)

    p_qc = sub.add_parser("qc", help="Check missing captions, CJK text, trigger words, and lengths")
    p_qc.add_argument("folder", help="Image dataset folder")
    p_qc.add_argument("--trigger", default="")
    p_qc.add_argument("--min-chars", type=int, default=20)
    p_qc.add_argument("--max-chars", type=int, default=1200)
    p_qc.add_argument("--recursive", action="store_true")
    p_qc.set_defaults(func=_cmd_qc)

    p_rep = sub.add_parser("replace", help="Bulk find/replace, remove phrases, or prepend trigger word")
    p_rep.add_argument("folder", help="Image dataset folder")
    p_rep.add_argument("--find", default="")
    p_rep.add_argument("--replace", default="")
    p_rep.add_argument("--regex", action="store_true")
    p_rep.add_argument("--prepend-trigger", default="")
    p_rep.add_argument("--separator", default=", ")
    p_rep.add_argument("--remove", default="", help="Comma-separated phrases to remove")
    p_rep.add_argument("--recursive", action="store_true")
    p_rep.add_argument("--apply", action="store_true", help="Write changes to disk (dry-run by default)")
    p_rep.set_defaults(func=_cmd_replace)

    p_srv = sub.add_parser("serve", help="Start the local Web Workbench")
    p_srv.add_argument("folder", nargs="?", default="", help="Dataset folder to open on startup")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=7868)
    p_srv.add_argument("--open", action="store_true", help="Open the default browser automatically")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdio_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
