"""Data models of the clarification component (API request/response shapes)."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from ..schemas import LLMAttempt, PromptUsage

# Who answered: the user (answer supplied / typed / handler), or nobody, in
# which case the most plausible candidate was assumed.
AnsweredBy = Literal["user", "assumption"]


class ClarificationRequest(BaseModel):
    """A question waiting for the user (what a UI or a handler shows)."""

    step_id: str
    question: str
    candidates: List[str] = Field(default_factory=list, description="Possible answers, most plausible first.")
    context: str = Field("", description="What the step is about (its title and description).")


class ClarificationRecord(BaseModel):
    """One question and, once known, its answer (an entry of clarifications.json)."""

    question: str
    candidates: List[str] = Field(default_factory=list)
    context: str = ""
    answer: Optional[str] = Field(None, description="None while the question is pending.")
    answered_by: Optional[AnsweredBy] = None

    @property
    def pending(self) -> bool:
        return self.answer is None

    def request(self, step_id: str) -> ClarificationRequest:
        return ClarificationRequest(step_id=step_id, question=self.question, candidates=self.candidates,
                                    context=self.context)

    def as_output(self) -> dict:
        """The value downstream steps receive."""
        return {"question": self.question, "answer": self.answer, "answered_by": self.answered_by}


class QuestionResult(BaseModel):
    """What generating a question produced."""

    request: ClarificationRequest
    prompts: List[PromptUsage] = Field(default_factory=list, description="Where each prompt was read from.")
    attempts: List[LLMAttempt] = Field(default_factory=list)


class ClarificationRequested(Exception):
    """Raised to pause a run until the user answers a question.

    ``question``, ``candidates`` and ``step_id`` describe the question; the
    message also says how to answer it and resume (``how_to_answer``).
    """

    def __init__(
        self,
        question: str,
        step_id: str,
        candidates: Optional[List[str]] = None,
        how_to_answer: str = "",
    ) -> None:
        self.question = question
        self.step_id = step_id
        self.candidates = list(candidates or [])
        self.how_to_answer = how_to_answer
        lines = [f"Step '{step_id}' needs an answer: {question}"]
        lines += [f"  {i}. {c}" for i, c in enumerate(self.candidates, 1)]
        if how_to_answer:
            lines.append(how_to_answer)
        super().__init__("\n".join(lines))

    @property
    def request(self) -> ClarificationRequest:
        return ClarificationRequest(step_id=self.step_id, question=self.question, candidates=self.candidates)


