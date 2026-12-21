"""Data models of the operationalize component (API request/response shapes)."""
from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field

from ..schemas import ExampleUsage, LLMAttempt, PromptUsage


class OperationalizeRequest(BaseModel):
    """Input of one operationalization (for an API; runners build it from the step)."""

    query: str = Field(..., description="The user's question.")
    context: Dict[str, Any] = Field(default_factory=dict, description="Further inputs, e.g. a clarified intent.")
    output_name: str = Field("spec", description="Key of the spec in the result.")


class OperationalizationResult(BaseModel):
    """Everything one operationalization produced."""

    outputs: Dict[str, Any] = Field(..., description="Output name -> value (usually one spec string).")
    prompts: List[PromptUsage] = Field(default_factory=list, description="Where each prompt was read from.")
    examples: List[ExampleUsage] = Field(default_factory=list, description="In-context examples shown to the model.")
    attempts: List[LLMAttempt] = Field(default_factory=list)
