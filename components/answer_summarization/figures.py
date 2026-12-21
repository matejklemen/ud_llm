"""Figures in the final answer.

Visualization steps hand over figure sets (see components/visualization/schemas.py).
Before the call, the model is shown only what it needs to embed them (paths,
titles, captions, takeaways; no plotting code). After the call, every Markdown
image whose path is not a produced figure is removed, so the answer cannot link
to images that do not exist.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

from ..common import is_figure_set


MD_IMAGE_RE = re.compile(r'!\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)')


def collect_figures(inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """All figures of every figure set among the inputs (in input order)."""
    out: List[Dict[str, Any]] = []
    for value in inputs.values():
        if is_figure_set(value):
            out += [f for f in value["figures"] if isinstance(f, dict) and f.get("path")]
    return out


def compact_figure_sets(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Figure sets as the answer writer needs them: figures only, no plotting code."""
    compact: Dict[str, Any] = {}
    for name, value in inputs.items():
        if is_figure_set(value):
            value = {
                "figures": [
                    {k: f.get(k) for k in ("path", "title", "caption", "takeaway")} for f in value["figures"]
                ],
                **({"excluded": value["excluded"]} if value.get("excluded") else {}),
                **({"note": f"No figures: {value.get('skip_reason')}"} if value.get("skipped") else {}),
            }
        compact[name] = value
    return compact


def ground_figure_links(text: str, allowed: Set[str]) -> Tuple[str, List[str], Set[str]]:
    """Drop Markdown images whose path is not a produced figure.
    Returns (text, removed paths, paths that were used)."""
    removed: List[str] = []
    used: Set[str] = set()

    def keep_or_drop(m: "re.Match[str]") -> str:
        path = m.group(2).replace("\\", "/")
        if path.startswith("./"):
            path = path[2:]
        if path in allowed:
            used.add(path)
            return f"![{m.group(1)}]({path})"
        removed.append(m.group(2))
        return ""

    return MD_IMAGE_RE.sub(keep_or_drop, text), removed, used


def clean_answer(text: str, allowed: Set[str]) -> Tuple[str, List[str], Set[str]]:
    """``text`` with ungrounded image links removed and runs of blank lines
    collapsed. Returns (text, removed paths, paths that were used)."""
    text, removed, used = ground_figure_links(text, allowed)
    return re.sub(r"\n{3,}", "\n\n", text), removed, used
