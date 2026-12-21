"""Where questions and answers are kept: ``<experiment_dir>/clarifications.json``.

This file is what makes pausing and resuming work. It is readable and may be
edited by hand::

    {
      "clarify": {
        "question": "Should clitic pronouns count as overt subjects?",
        "candidates": ["No, only full pronouns and nouns", "Yes, clitics too"],
        "context": "Clarify the subject definition\\n...",
        "answer": null,                   <- fill in to answer (or use answer_clarification)
        "answered_by": null
      }
    }

A question is recorded when it is first asked; rerunning before it is answered
repeats the same question (the model is not asked again). Once ``answer`` is
set, the clarification step returns it. An answer typed into the file counts as
the user's. Note: after the step has finished, the executor caches its result
(``result_<step>.json``); delete that file to make a changed answer take effect.
Without an experiment directory, the store lives in memory only.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Dict, List, Optional, Union

from .schemas import ClarificationRecord, ClarificationRequest

STORE_FILE = "clarifications.json"


class ClarificationStore:
    def __init__(self, experiment_dir: Optional[str] = None) -> None:
        self.experiment_dir = experiment_dir
        self._records: Dict[str, ClarificationRecord] = self._read()

    @property
    def path(self) -> Optional[str]:
        return os.path.join(self.experiment_dir, STORE_FILE) if self.experiment_dir else None

    def _read(self) -> Dict[str, ClarificationRecord]:
        if not self.path or not os.path.isfile(self.path):
            return {}
        with open(self.path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        records = {}
        for step_id, entry in (data or {}).items():
            record = ClarificationRecord.model_validate(entry)
            if record.answer is not None and not record.answered_by:
                record.answered_by = "user"  # typed into the file by hand
            records[step_id] = record
        return records

    def _write(self) -> None:
        if not self.path:
            return
        data = {k: v.model_dump() for k, v in self._records.items()}
        fd, tmp = tempfile.mkstemp(dir=self.experiment_dir, prefix=".clarifications.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)

    def get(self, step_id: str) -> Optional[ClarificationRecord]:
        return self._records.get(step_id)

    def put(self, step_id: str, record: ClarificationRecord) -> None:
        self._records[step_id] = record
        self._write()

    def answer(self, step_id: str, answer: Union[str, int], answered_by: str = "user") -> ClarificationRecord:
        """Record the answer to a (pending) question. An int picks a candidate (1-based)."""
        record = self._records.get(step_id)
        if record is None:
            raise KeyError(f"No question was asked for step '{step_id}'" + (f" (in '{self.path}')." if self.path else "."))
        record.answer = resolve_answer(answer, record.candidates)
        record.answered_by = answered_by  # type: ignore[assignment]
        self._write()
        return record

    def pending(self) -> List[ClarificationRequest]:
        return [r.request(step_id) for step_id, r in self._records.items() if r.pending]


def resolve_answer(answer: Union[str, int], candidates: List[str]) -> str:
    """An int picks a candidate (1-based); anything else is the answer itself."""
    if isinstance(answer, bool) or not isinstance(answer, (int, str)):
        raise TypeError(f"An answer must be text or a candidate number, got {type(answer).__name__}.")
    if isinstance(answer, int):
        if not 1 <= answer <= len(candidates):
            raise ValueError(f"Candidate {answer} does not exist; there are {len(candidates)}.")
        return candidates[answer - 1]
    if not answer.strip():
        raise ValueError("The answer is empty.")
    return answer.strip()


def answer_clarification(experiment_dir: str, step_id: str, answer: Union[str, int]) -> ClarificationRecord:
    """Answer the question of step ``step_id`` in an experiment; the next run continues
    from there. ``answer``: the text, or a candidate's number (1-based)."""
    return ClarificationStore(experiment_dir).answer(step_id, answer)


def pending_clarifications(experiment_dir: str) -> List[ClarificationRequest]:
    """The questions of an experiment that are still waiting for an answer."""
    return ClarificationStore(experiment_dir).pending()
