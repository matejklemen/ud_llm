"""Core logic of clarification: write a question, and settle on an answer.

    ask_question(task, llm)        the model writes a question + candidate answers
    assume(record)                 no user: take the most plausible candidate
    ask_in_console(request)        a handler that asks on the terminal

The model is asked for two values (whatever outputs the plan declared for the
step): ``question`` and ``candidates`` -- a few short possible answers, the most
plausible first. The step's declared outputs later hold the *answer* (see runner.py).
Independent of plans and executors.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Union

from llm_backends import LLMClient

from ..llm_step import LLMTask, OutputSpec, prompted_system, run_llm_step
from ..prompting import LoadedPrompt, PromptSource
from ..schemas import PromptUsage
from .prompts import MAIN_PROMPT
from .schemas import ClarificationRecord, ClarificationRequest, QuestionResult

QUESTION_OUTPUTS = [
    OutputSpec("question", "text", "One short, targeted question for the user, answerable in a sentence."),
    OutputSpec(
        "candidates", "list of strings",
        "2 to 4 short, distinct possible answers (interpretations), the most plausible first.",
    ),
]

NO_CANDIDATE_ANSWER = "No answer was given; proceed with the most plausible interpretation and state it as an assumption."


def _candidates(value: Any) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(c).strip() for c in value if str(c).strip()]


def check_question(outputs: Dict[str, Any]) -> List[str]:
    problems = []
    if not isinstance(outputs.get("question"), str) or not outputs["question"].strip():
        problems.append("'question' must be a non-empty string.")
    if not _candidates(outputs.get("candidates")):
        problems.append("'candidates' must be a list of 2 to 4 short possible answers, the most plausible first.")
    return problems


def ask_question(
    task: LLMTask,
    llm: LLMClient,
    *,
    role_prompt: str = "",
    prompt: Union[PromptSource, LoadedPrompt, None] = None,
    max_attempts: int = 2,
) -> QuestionResult:
    """Have the model write the question for ``task`` (its title, description and
    inputs say what is ambiguous)."""
    system, loaded = prompted_system(role_prompt, MAIN_PROMPT, prompt)
    step = run_llm_step(replace(task, outputs=list(QUESTION_OUTPUTS)), llm, system=system,
                        max_attempts=max_attempts, check=check_question)
    request = ClarificationRequest(
        step_id=task.step_id, question=step.outputs["question"].strip(),
        candidates=_candidates(step.outputs["candidates"]), context=f"{task.title}\n{task.description}".strip(),
    )
    return QuestionResult(request=request, prompts=[PromptUsage(**loaded.source())], attempts=step.attempts)


def assume(record: ClarificationRecord) -> ClarificationRecord:
    """No user to ask: answer with the most plausible candidate, marked as an assumption."""
    return record.model_copy(update={
        "answer": record.candidates[0] if record.candidates else NO_CANDIDATE_ANSWER,
        "answered_by": "assumption",
    })


def ask_in_console(request: ClarificationRequest) -> Optional[str]:
    """A handler for interactive runs: shows the question and its candidates on the
    terminal. Type a number to pick a candidate, or your own answer; just Enter
    takes the first (most plausible) candidate."""
    print(f"\n[clarification] {request.question}")
    for i, c in enumerate(request.candidates, 1):
        print(f"  {i}. {c}")
    reply = input("Your answer (number, text, or Enter for 1): ").strip()
    if not reply:
        return request.candidates[0] if request.candidates else None
    if reply.isdigit() and 1 <= int(reply) <= len(request.candidates):
        return request.candidates[int(reply) - 1]
    return reply
