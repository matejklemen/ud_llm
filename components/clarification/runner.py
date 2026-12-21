"""Adapter between the plan executor and the clarification logic.

The only file of this component that knows about PlanStep / ExecutionContext.
For one clarification step it decides, in this order:

  1. an answer is already recorded (clarifications.json)  -> return it;
  2. the question is recorded but unanswered               -> reuse it (no new model call);
     otherwise the model writes a question (+ candidates)   -> record it as pending;
  3. an answer was supplied for this step (``answers``)     -> record it, return it;
     clarification is turned off (``mode="assume"``)        -> take the most plausible candidate;
     a ``handler`` is given (e.g. ask_in_console)           -> ask it, return its answer;
     otherwise                                             -> pause: raise ClarificationRequested.

Every declared output receives {"question", "answer", "answered_by"}; report-typed
outputs additionally get the candidates.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, Literal, Optional, Union

from llm_backends import LLMClient

from ..common import ComponentRunner, announce_prompts, role_prompt, route_outputs, write_json
from ..llm_step import LLMTask
from ..prompting import PromptSource
from .clarification import ask_question, assume
from .prompts import MAIN_PROMPT
from .schemas import ClarificationRecord, ClarificationRequest, ClarificationRequested
from .spec import NAME, SPEC
from .store import STORE_FILE, ClarificationStore, resolve_answer

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep

Mode = Literal["ask", "assume"]
Handler = Callable[[ClarificationRequest], Optional[str]]


def how_to_answer(step_id: str, experiment_dir: Optional[str]) -> str:
    if not experiment_dir:
        return f"Answer it by passing answers={{'{step_id}': '<answer>'}} to the runner, then run the step again."
    return (
        "Answer it, then run the experiment again (finished steps are not repeated):\n"
        f"  run_experiment(..., clarification_answers={{'{step_id}': '<answer or candidate number>'}}), or\n"
        f"  answer_clarification('{experiment_dir}', '{step_id}', '<answer or candidate number>'), or\n"
        f"  fill in \"answer\" for '{step_id}' in {experiment_dir}/{STORE_FILE}."
    )


def make_clarification_runner(
    llm: LLMClient,
    *,
    mode: Mode = "ask",
    handler: Optional[Handler] = None,
    answers: Optional[Dict[str, Union[str, int]]] = None,
    prompt: Optional[PromptSource] = None,
    max_attempts: int = 2,
    experiment_dir: Optional[str] = None,
    pause: Optional[bool] = None,
) -> ComponentRunner:
    """clarification: ask the user a targeted question (sparingly).

    ``mode``: "ask" (default) pauses the run until the question is answered, unless
    ``handler`` answers it right away; "assume" never asks and continues with the
    most plausible candidate (used when clarification is turned off).
    ``handler(request)``: returns the answer text (None/empty = no answer: pause),
    e.g. :func:`ask_in_console`. ``answers``: answers supplied in advance, by step
    id (text, or a candidate's number). ``pause=False`` is the old name of
    ``mode="assume"``. ``prompt``: custom prompt file(s), checked here.
    Questions and answers are kept in ``<experiment_dir>/clarifications.json``.
    """
    if pause is False:
        mode = "assume"
    if mode not in ("ask", "assume"):
        raise ValueError(f"Unknown clarification mode {mode!r}; expected 'ask' or 'assume'.")
    MAIN_PROMPT.check_source(prompt)
    supplied = dict(answers or {})

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        store = ClarificationStore(experiment_dir)
        record = store.get(step.id)

        if record is not None and not record.pending:
            print(f"\tclarification: using the recorded answer ({record.answered_by}): {record.answer}")
        else:
            if record is None:
                loaded = MAIN_PROMPT.load(prompt)
                announce_prompts(NAME, [loaded])
                result = ask_question(
                    LLMTask.from_step(step, inputs), llm,
                    role_prompt=role_prompt(step, ctx, fallback=SPEC), prompt=loaded, max_attempts=max_attempts,
                )
                write_json(experiment_dir, f"clarification_{step.id}.json", result.model_dump())
                request = result.request
                record = ClarificationRecord(question=request.question, candidates=request.candidates,
                                             context=request.context)
                store.put(step.id, record)
                print(f"\tclarification: question for step '{step.id}': {record.question}")
            else:
                print(f"\tclarification: the question of step '{step.id}' is still unanswered: {record.question}")

            if step.id in supplied:
                record = store.answer(step.id, supplied[step.id], answered_by="user")
            elif mode == "assume":
                record = assume(record)
                store.put(step.id, record)
                print(f"\tclarification: clarification is off; assuming: {record.answer}")
            elif handler is not None and (reply := handler(record.request(step.id))):
                record = store.answer(step.id, resolve_answer(reply, record.candidates), answered_by="user")
            else:
                raise ClarificationRequested(
                    record.question, step_id=step.id, candidates=record.candidates,
                    how_to_answer=how_to_answer(step.id, experiment_dir),
                )

        report = {**record.as_output(), "candidates": record.candidates}
        return route_outputs(step, result=record.as_output(), report=report)

    return run
