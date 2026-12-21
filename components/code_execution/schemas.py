"""Data models of the code_execution component (API request/response shapes)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class ExecutionRequest(BaseModel):
    """Input of one execution (for an API; runners build it from the step)."""

    code: Dict[str, Any] = Field(..., description="A code artifact from code_generation (or {'source': ...}).")
    treebanks: List[Tuple[str, str]] = Field(..., description="(language, treebank id) pairs to run on.")


class ExecutionReport(BaseModel):
    """What happened (stored in report-typed outputs and code_execution_<step>.json)."""

    treebanks: List[str] = Field(default_factory=list, description="Treebank ids the code ran on.")
    sentences: int = 0
    treebanks_found_in: Optional[str] = Field(None, description="'inputs', 'memory' or None (direct call).")
    reused_test_run: bool = Field(False, description="True if code_generation's test run already computed this.")
    seconds: float = Field(0.0, description="Run time (0 when the result was reused).")
    hard_problems: List[str] = Field(default_factory=list)
    soft_problems: List[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    """The value solve(treebanks) returned, plus the report."""

    output: Any = Field(None, description="What solve(treebanks) returned.")
    report: ExecutionReport
