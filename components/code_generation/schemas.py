"""Data models of the code_generation component (API request/response shapes).

``CodeArtifact.model_dump()`` is exactly the dict stored in plan memory and read
by code_execution (see components/code_artifact.py).
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

from pydantic import BaseModel, Field

from ..schemas import ExampleUsage, PromptUsage


class CodeGenerationRequest(BaseModel):
    """Input of one generation (for an API; runners build it from the step)."""

    spec: str = Field(..., description="The operationalized spec to implement.")
    treebanks: List[Tuple[str, str]] = Field(
        default_factory=list, description="(language, treebank id) pairs to test the code on."
    )
    max_test_sentences: Optional[int] = Field(None, description="Test on only the first N sentences per treebank.")


class CodeAttempt(BaseModel):
    """One generate -> run -> check round (logged to codegen_attempts_<step>.json)."""

    attempt: int
    source: str
    hard_problems: List[str] = Field(default_factory=list)
    soft_problems: List[str] = Field(default_factory=list)
    test_result: Optional[str] = Field(None, description="What solve() returned on the data (truncated JSON).")


class CodeValidation(BaseModel):
    test_treebanks: List[str] = Field(default_factory=list)
    test_sentences: int = 0
    treebanks_found_in: Optional[str] = Field(None, description="'inputs', 'memory' or None.")
    attempts: int = 0
    warnings: List[str] = Field(default_factory=list)


class CodeArtifact(BaseModel):
    language: str = "python"
    source: str
    entrypoint: str = "solve"
    output_schema: Any = Field(None, description="Type sketch of the test run's result.")
    validation: CodeValidation


class CodeGenerationResult(BaseModel):
    """Everything one generation produced."""

    artifact: CodeArtifact
    attempts: List[CodeAttempt] = Field(default_factory=list)
    prompts: List[PromptUsage] = Field(default_factory=list, description="Where each prompt was read from.")
    examples: List[ExampleUsage] = Field(default_factory=list, description="In-context examples shown to the model.")

    @property
    def warnings(self) -> List[str]:
        return self.artifact.validation.warnings
