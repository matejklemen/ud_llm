"""Data models of the answer_summarization component (API request/response shapes)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ..schemas import LLMAttempt, PromptUsage


class AnswerRequest(BaseModel):
    """Input of one answer (for an API; runners build it from the step)."""

    query: str = Field(..., description="The user's question.")
    evidence: Dict[str, Any] = Field(
        default_factory=dict, description="Name -> findings, spec, results, figure sets, references, ..."
    )


class AnswerResult(BaseModel):
    """Everything one answer produced."""

    outputs: Dict[str, Any] = Field(..., description="Output name -> value; image links already grounded.")
    answer_output: Optional[str] = Field(None, description="Which output holds the Markdown answer (the first text one).")
    figures_available: List[str] = Field(default_factory=list, description="Paths of the figures the model could embed.")
    figures_embedded: List[str] = Field(default_factory=list)
    removed_image_links: List[str] = Field(default_factory=list, description="Links to figures that do not exist.")
    user_profile: Optional[str] = Field(None, description="The user profile the answer was written for (None: default).")
    prompts: List[PromptUsage] = Field(default_factory=list, description="Where each prompt was read from.")
    attempts: List[LLMAttempt] = Field(default_factory=list)

    @property
    def answer(self) -> Optional[str]:
        """The Markdown answer."""
        return self.outputs.get(self.answer_output) if self.answer_output else None
