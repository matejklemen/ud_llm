"""Results of profile detection (JSON-serialisable, API-ready)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ProfileDetection(BaseModel):
    """Which user profile an experiment uses, and how it was decided.
    Saved as <experiment_dir>/user_profile.json."""

    profile: str = Field(description="The profile used.")
    label: str = ""
    method: str = Field(description="'decisions_api' | 'llm' | 'given' (set by the user) | 'default' (nothing decided).")
    model: Optional[str] = None
    chosen: Optional[str] = Field(default=None, description="The detector's choice, before the confidence threshold.")
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list, description="Fallbacks and failed attempts, in order.")
    prompt: Optional[Dict[str, Any]] = Field(default=None, description="Where the detection instructions were read from.")

    def summary(self) -> str:
        how = {"given": "given", "default": "default"}.get(self.method, f"detected by {self.method}")
        conf = f", confidence {self.confidence:.2f}" if self.confidence is not None else ""
        return f"user profile '{self.profile}' ({how}{conf})"
