#!/usr/bin/env python3
"""Thin CLI wrapper around lora_captioner.lora_metadata (trainer-agnostic).

Dry-run by default: pass --apply to actually modify the .safetensors metadata.

Examples:
    python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --dataset ./datasets/final/my_run/train --val-dataset ./datasets/final/my_run/val
    python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --dataset ./datasets/final/my_run/train --samples /path/to/samples --use-vlm --disable-reasoning --apply
    python scripts/auto_lora_metadata.py /path/to/my_lora.safetensors --workspace /path/to/trainer/workspace/my_run --dataset ./datasets/final/my_run/train --val-dataset ./datasets/final/my_run/val --apply
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from lora_captioner.lora_metadata import *  # noqa: E402,F401,F403
from lora_captioner.lora_metadata import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
