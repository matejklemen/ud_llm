"""Result models shared by several components (what an API would return).

Component-specific models live in ``components/<name>/schemas.py`` and reuse these.
"""
from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, Field


class PromptUsage(BaseModel):
    """Where one prompt template was read from."""

    prompt: str = Field(..., description="'<component>/<name>', e.g. 'dataset_selection/main'.")
    origin: str = Field(..., description="'explicit', 'settings', 'legacy_settings' or 'default'.")
    origin_label: str = ""
    files: List[str] = Field(default_factory=list, description="The .txt file(s) the text was read from, in order.")
    warnings: List[str] = Field(default_factory=list)


class ExampleUsage(BaseModel):
    """One in-context example that was shown to the model."""

    source: Optional[str] = Field(None, description="Provenance, e.g. '<run_dir>#<step_id>'; None for hand-written ones.")
    task: str = ""
    score: Optional[float] = Field(None, description="Retrieval similarity (None if not retrieved).")


class LLMAttempt(BaseModel):
    """One call to the model and what was wrong with its reply (if anything)."""

    attempt: int
    reply: str = ""
    problems: List[str] = Field(default_factory=list)
    output: Any = None
