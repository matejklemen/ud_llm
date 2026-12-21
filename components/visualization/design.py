"""Stage 1 of visualization: decide WHAT to show, from the user's point of view.

One LLM call, no code: per figure the takeaway, the chart type, the data, the
categories to show (bookkeeping such as invalid/skipped counts is excluded, with
a reason) and the base of any shares -- or that no figure would help
(``no_visualization``). The instructions are the ``design`` prompt.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from llm_backends import LLMClient

from ..common import RunnerError
from ..llm_step import extract_json_object


def normalise_design(obj: Dict[str, Any], max_figures: int) -> Dict[str, Any]:
    """Coerce a design reply into {"no_visualization": str|None, "figures": [...]}."""
    figures = obj.get("figures") if isinstance(obj.get("figures"), list) else []
    clean: List[Dict[str, Any]] = []
    for f in figures:
        if not isinstance(f, dict) or not f.get("takeaway"):
            continue
        excluded = [
            {"what": str(e.get("what", "")), "reason": str(e.get("reason", ""))}
            if isinstance(e, dict) else {"what": str(e), "reason": ""}
            for e in (f.get("excluded") or [])
        ]
        clean.append({
            "takeaway": str(f["takeaway"]),
            "chart": str(f.get("chart") or ""),
            "data": str(f.get("data") or ""),
            "categories": [str(c) for c in (f.get("categories") or [])],
            "base": str(f.get("base") or ""),
            "excluded": [e for e in excluded if e["what"]],
        })
    no_viz = obj.get("no_visualization")
    no_viz = str(no_viz).strip() if no_viz else None
    return {"no_visualization": no_viz if not clean else None, "figures": clean[:max_figures]}


def design_request(max_figures: int) -> str:
    """Appended to the shared context: what to reply."""
    return f"Design at most {max_figures} figure(s). Reply with ONLY the JSON object."


def run_design(
    llm: LLMClient, system: str, context: str, *, max_figures: int, max_attempts: int = 2
) -> Optional[Dict[str, Any]]:
    """The normalised design, or None if no attempt gave a usable one."""
    feedback = ""
    for n in range(1, max_attempts + 1):
        print(f"\tDesign attempt {n}...")
        reply = llm.complete(system, context + design_request(max_figures) + feedback)
        try:
            design = normalise_design(extract_json_object(reply), max_figures)
        except (RunnerError, ValueError) as e:
            feedback = f"\n\nYour previous reply was invalid ({e}). Reply with ONLY the JSON object."
            continue
        if design["figures"] or design["no_visualization"]:
            return design
        feedback = "\n\nYour previous design had no usable figures and no no_visualization reason."
    return None


def design_text(design: Optional[Dict[str, Any]], max_figures: int) -> str:
    """How the design is shown to the code stage."""
    if design:
        return json.dumps(design["figures"], indent=2, ensure_ascii=False)
    return (
        f"(no design available: design at most {max_figures} figure(s) yourself, following the same "
        "principles: show what answers the USER QUESTION, leave out bookkeeping)"
    )
