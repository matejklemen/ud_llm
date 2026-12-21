"""Checks on what the plotting code produced (fed back to the model as problems).

Hard problems: nothing usable (no list returned, files missing or not images).
Soft problems: usable but worth a repair attempt (missing title/caption, files
saved but not returned, too many figures, and drawn categories that the design
excluded or that look like bookkeeping rather than an answer to the question).
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

FIGURE_EXTS = (".png", ".svg", ".jpg", ".jpeg")

# Labels that usually denote bookkeeping, not an answer to a grammatical question.
BOOKKEEPING_RE = re.compile(
    r"\b(invalid|skipped|unparsed|unparsable|unclassified|unresolved|errors?|failed|"
    r"missing|n/?a|null|none|total|discarded|excluded)\b",
    re.IGNORECASE,
)


def norm_label(label: Any) -> str:
    return " ".join(str(label).strip().lower().split())


def check_figures(
    returned: Any,
    output_dir: str,
    max_figures: int,
    design: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """(figures, hard problems, soft problems) for what make_figures() returned.

    Besides file checks, compares the drawn categories (`shown`) with the design:
    a category the design excluded, or a bookkeeping-looking label (invalid,
    skipped, total, ...) the design did not explicitly ask for, is a soft problem.
    """
    if returned is None:
        return [], ["make_figures() returned None; it must return a list of figure dicts."], []
    if not isinstance(returned, list):
        return [], [f"make_figures() returned {type(returned).__name__}, expected a list."], []
    design_figs = (design or {}).get("figures") or []
    excluded = {norm_label(e["what"]) for f in design_figs for e in f["excluded"]}
    wanted = {norm_label(c) for f in design_figs for c in f["categories"]}

    figures: List[Dict[str, Any]] = []
    hard: List[str] = []
    soft: List[str] = []
    for i, item in enumerate(returned):
        if isinstance(item, str):
            item = {"file": item}
        if not isinstance(item, dict) or not item.get("file"):
            hard.append(f"Item {i} of the returned list is not a dict with a 'file' key.")
            continue
        name = os.path.basename(str(item["file"]))
        path = os.path.join(output_dir, name)
        if not name.lower().endswith(FIGURE_EXTS):
            hard.append(f"'{name}' is not an image file ({', '.join(FIGURE_EXTS)}).")
            continue
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            hard.append(f"'{name}' was returned but not saved (or is empty) in output_dir.")
            continue
        if not item.get("title") or not item.get("caption"):
            soft.append(f"'{name}' needs both a 'title' and a 'caption'.")
        shown = item.get("shown")
        if not isinstance(shown, list):
            soft.append(f"'{name}': return the drawn category labels under 'shown'.")
            shown = []
        leaked = sorted({str(s) for s in shown if norm_label(s) in excluded})
        if leaked:
            soft.append(f"'{name}' draws categories the design excludes: {leaked}. Leave them out.")
        bookkeeping = sorted({
            str(s) for s in shown
            if BOOKKEEPING_RE.search(str(s)) and norm_label(s) not in wanted and norm_label(s) not in excluded
        })
        if bookkeeping:
            soft.append(
                f"'{name}' draws {bookkeeping}, which look like bookkeeping rather than answers to the "
                "question. Leave them out (they are reported separately), unless the question is about them."
            )
        takeaway = item.get("takeaway") or (design_figs[i]["takeaway"] if i < len(design_figs) else "")
        figures.append({
            "file": name,
            "title": str(item.get("title") or ""),
            "caption": str(item.get("caption") or ""),
            "takeaway": str(takeaway or ""),
            "kind": str(item.get("kind") or ""),
        })
    returned_names = {f["file"] for f in figures}
    orphans = sorted(
        n for n in os.listdir(output_dir)
        if n.lower().endswith(FIGURE_EXTS) and n not in returned_names
    )
    if orphans:
        soft.append(f"Saved but not returned (add them to the list or do not save them): {orphans}.")
    if len(figures) > max_figures:
        soft.append(f"{len(figures)} figures; keep at most {max_figures}, the most informative ones.")
    return figures, hard, soft
