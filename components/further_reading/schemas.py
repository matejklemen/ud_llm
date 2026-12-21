"""Data models of the further_reading component (API request/response shapes)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ReadingRequest(BaseModel):
    """Input of one search (for an API; runners build the text from the step's inputs)."""

    text: str = Field(..., description="What to find references for, e.g. the query and the spec.")
    top_k: int = Field(5, ge=1)
    min_score: Optional[float] = Field(None, description="Drop references below this cosine similarity.")


class ReadingReport(BaseModel):
    references_in_db: int = 0
    returned: int = 0
    query_chars: int = 0


class ReadingResult(BaseModel):
    references: List[Dict[str, Any]] = Field(
        default_factory=list, description="Database entries, best first, each with its similarity 'score'."
    )
    report: ReadingReport = Field(default_factory=ReadingReport)
