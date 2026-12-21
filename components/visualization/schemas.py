"""Data models of the visualization component (API request/response shapes).

A "figure set" is the interchange format between visualization and
answer_summarization (``FigureSet.model_dump()`` is exactly the dict stored in
plan memory)::

    {"figures": [{"id", "path", "title", "caption", "takeaway", "kind"}, ...],
     "excluded": [{"what", "reason"}, ...],   # left out of the plots on purpose
     "figure_dir": <dir relative to the experiment dir>,
     "skipped": bool, "skip_reason": str | None,
     "design": {...} | None, "code": <plotting source> | None, "validation": {...}}

Every "path" is relative to the experiment directory, which is also where the
final answer is written as Markdown, so ``![title](path)`` renders as-is.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ..schemas import PromptUsage


class VisualizationRequest(BaseModel):
    """Input of one visualization (for an API; runners build it from the step)."""

    data: Dict[str, Any] = Field(..., description="Name -> results to plot.")
    query: Optional[str] = Field(None, description="The user's question: figures should answer it.")
    max_figures: int = Field(3, ge=1)


class Figure(BaseModel):
    id: str
    path: str = Field(..., description="Relative to the experiment directory (or the output dir's parent).")
    title: str = ""
    caption: str = ""
    takeaway: str = ""
    kind: str = ""


class Exclusion(BaseModel):
    what: str
    reason: str = ""


class FigureSetValidation(BaseModel):
    attempts: int = 0
    warnings: List[str] = Field(default_factory=list)


class FigureSet(BaseModel):
    figures: List[Figure] = Field(default_factory=list)
    excluded: List[Exclusion] = Field(default_factory=list)
    figure_dir: str
    skipped: bool = False
    skip_reason: Optional[str] = None
    design: Optional[Dict[str, Any]] = None
    code: Optional[str] = None
    validation: FigureSetValidation = Field(default_factory=FigureSetValidation)


class VisualizationResult(BaseModel):
    """Everything one visualization produced."""

    figure_set: FigureSet
    attempts: List[Dict[str, Any]] = Field(
        default_factory=list, description="The design, then every code attempt (logged to viz_attempts_<step>.json)."
    )
    prompts: List[PromptUsage] = Field(default_factory=list, description="Where each prompt was read from.")
