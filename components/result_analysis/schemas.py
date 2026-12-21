"""Data models of the result_analysis component (API request/response shapes)."""
from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field

from ..schemas import LLMAttempt, PromptUsage


class ResultAnalysisRequest(BaseModel):
    """Input of one analysis (for an API; runners build it from the step)."""

    results: Dict[str, Any] = Field(..., description="Name -> raw results of a computation step.")
    context: Dict[str, Any] = Field(default_factory=dict, description="Further inputs, e.g. the query or the spec.")
    output_name: str = Field("findings", description="Key of the findings in the result.")


class ResultAnalysisResult(BaseModel):
    """Everything one analysis produced."""

    outputs: Dict[str, Any] = Field(..., description="Output name -> value (usually the findings).")
    prompts: List[PromptUsage] = Field(default_factory=list, description="Where each prompt was read from.")
    attempts: List[LLMAttempt] = Field(default_factory=list)
    max_examples: int = Field(3, description="Example sentences kept per answer option in the inputs.")
