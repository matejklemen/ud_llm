"""clarification: ask the user a targeted question -- sparingly -- and resume with the answer.

Where to change what:
    spec.py            how the planner describes the component (keeps it a last resort)
    default_prompts/   main.txt: how to ask (custom prompts: SYSTEM_SETTINGS/clarification/main.txt
                       or prompt=... in code; see prompts.py)
    clarification.py   writing the question + candidates; assuming; the console handler
    store.py           clarifications.json: pending questions and answers (pause/resume)
    schemas.py         request / record models and the ClarificationRequested pause
    runner.py          wiring into the plan executor: which answer to use, or pause

Turning clarification off for an experiment (``allow_clarification=False`` in
plan_experiment / run_experiment): the planner is not offered the component, and
clarification steps already in a plan continue with an assumption instead of asking.

Answering a paused run::

    from components.clarification import answer_clarification, pending_clarifications

    pending_clarifications("EXPERIMENT_RUNS/x")      # what is waiting
    answer_clarification("EXPERIMENT_RUNS/x", "clarify", "Only full pronouns")  # or a candidate number
    # ... then run the experiment again
"""
from .clarification import NO_CANDIDATE_ANSWER, ask_in_console, ask_question, assume, check_question
from .prompts import MAIN_PROMPT
from .runner import how_to_answer, make_clarification_runner
from .schemas import ClarificationRecord, ClarificationRequest, ClarificationRequested, QuestionResult
from .spec import NAME, SPEC
from .store import STORE_FILE, ClarificationStore, answer_clarification, pending_clarifications

__all__ = [
    "NAME",
    "SPEC",
    "MAIN_PROMPT",
    "NO_CANDIDATE_ANSWER",
    "STORE_FILE",
    "ask_question",
    "assume",
    "ask_in_console",
    "check_question",
    "how_to_answer",
    "answer_clarification",
    "pending_clarifications",
    "ClarificationStore",
    "ClarificationRecord",
    "ClarificationRequest",
    "ClarificationRequested",
    "QuestionResult",
    "make_clarification_runner",
]
