"""operationalize: turn a vague linguistic notion into a measurable spec over UD.

Where to change what:
    spec.py                how the planner describes the component
    default_prompts/main.txt   the instructions given to the model (custom
                           prompts: SYSTEM_SETTINGS/operationalize/main.txt or
                           prompt=... in code; see prompts.py)
    examples.py            hand-written in-context examples
    operationalization.py  the call itself and the check of its output
    schemas.py             result models (API / UI shape)
    runner.py              wiring into the plan executor

Shared machinery: components/llm_step.py (prompting the model for JSON outputs),
components/icl.py (in-context examples), components/prompting.py (prompt files).

Typical use outside the executor::

    from llm_backends import MirascopeLLM
    from components.operationalize import operationalize_query

    result = operationalize_query("Is pro-drop frequent in Slovenian?", MirascopeLLM("openai/gpt-5-mini"))
    result.outputs["spec"]
"""
from .examples import PRACTICE_HINT, default_operationalize_examples  # importing registers the examples
from .operationalization import check_spec, operationalize, operationalize_query
from .prompts import MAIN_PROMPT
from .runner import make_operationalize_runner
from .schemas import OperationalizationResult, OperationalizeRequest
from .spec import NAME, SPEC

__all__ = [
    "NAME",
    "SPEC",
    "MAIN_PROMPT",
    "PRACTICE_HINT",
    "default_operationalize_examples",
    "check_spec",
    "operationalize",
    "operationalize_query",
    "OperationalizationResult",
    "OperationalizeRequest",
    "make_operationalize_runner",
]
