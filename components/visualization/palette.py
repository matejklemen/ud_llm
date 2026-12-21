"""Colours: one category keeps one colour in every figure of a run.

The plotting code colours categories with ``color_for(label)`` (provided by the
sandbox). Assignments are stored in ``<experiment_dir>/<figures_subdir>/palette.json``
and shared by all visualization steps of a run. Change the colours here.
"""
from __future__ import annotations

import json
import os
from typing import Dict

PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#CCB974", "#64B5CD", "#8C8C8C",
]
# Used for "other" / "others" / "rest".
OTHER_COLOR = "#B8B8B8"

PALETTE_FILE = "palette.json"


def read_palette(path: str) -> Dict[str, str]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_palette(path: str, palette: Dict[str, str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(palette, fh, indent=2, ensure_ascii=False)
