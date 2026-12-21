"""Data models of the dataset_selection component.

These are what an API endpoint would accept and return (FastAPI can use them
directly as request/response models), and what the visual interface renders.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ..schemas import PromptUsage


class DatasetSelectionRequest(BaseModel):
    """Input of one selection (for an API; the executor passes these as arguments)."""

    query: str = Field(..., description="The user's question.")
    hints: Dict[str, Any] = Field(default_factory=dict, description="Optional plan context, e.g. languages.")
    max_per_language: int = Field(1, ge=1, description="Treebanks kept per language.")


class TreebankChoice(BaseModel):
    """One selected treebank."""

    language: str = Field(..., description="UD language name, as in the metadata (e.g. 'Slovenian').")
    treebank: str = Field(..., description="Treebank id (name_long), e.g. 'UD_Slovenian-SSJ'.")
    code: Optional[str] = Field(None, description="UD language code (e.g. 'sl'); known only for local data.")
    num_sentences: int = 0
    genres: List[str] = Field(default_factory=list)
    local_path: Optional[str] = Field(None, description="CoNLL-U file that will be read, if available locally.")


class SelectionAttempt(BaseModel):
    """One generate -> run -> validate round (shown in logs / the UI)."""

    attempt: int
    code: str
    output: Any = None
    error: Optional[str] = None
    hard_problems: List[str] = Field(default_factory=list)
    soft_problems: List[str] = Field(default_factory=list)


class DatasetSelectionResult(BaseModel):
    """Everything one selection produced."""

    query: str
    selections: List[TreebankChoice] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list, description="Warnings and remarks for downstream steps/users.")
    code: str = Field("", description="The accepted select_treebank source.")
    attempts: List[SelectionAttempt] = Field(default_factory=list)
    prompts: List[PromptUsage] = Field(default_factory=list, description="Where each prompt was read from.")

    @property
    def treebank_ids(self) -> List[str]:
        return [s.treebank for s in self.selections]

    def to_step_output(self) -> Dict[str, Any]:
        """The value stored in plan memory (the 'treebank set').

        'treebanks' and 'requested_languages' are parallel lists; downstream code
        (component_runners.load_treebanks, the code_generation examples, ...)
        relies on exactly these two keys.
        """
        return {
            "treebanks": [s.treebank for s in self.selections],
            "requested_languages": [s.language for s in self.selections],
            "selections": [s.model_dump() for s in self.selections],
            "notes": list(self.notes),
        }
