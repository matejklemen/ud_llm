"""Adapter between the plan executor and :func:`operationalize`.

The only file of this component that knows about PlanStep / ExecutionContext.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from llm_backends import LLMClient

from ..common import ComponentRunner, announce_prompts, role_prompt, write_json
from ..icl import ComponentExampleProvider
from ..llm_step import LLMTask
from ..prompting import PromptSource
from .operationalization import operationalize
from .prompts import MAIN_PROMPT
from .spec import NAME, SPEC

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep


def make_operationalize_runner(
    llm: LLMClient,
    *,
    example_provider: Optional[ComponentExampleProvider] = None,
    prompt: Optional[PromptSource] = None,
    max_attempts: int = 2,
    experiment_dir: Optional[str] = None,
) -> ComponentRunner:
    """operationalize: turn a fuzzy notion into a measurable spec over UD layers.

    ``example_provider`` (optional) supplies in-context examples, e.g.
    ``build_example_provider("operationalize", "manual")`` for the hand-written
    good-practice examples, or ``build_example_provider("operationalize", "rag",
    runs_root="EXPERIMENT_RUNS")`` for retrieval over reviewed past runs.
    ``prompt``: custom prompt file(s), checked here, so a bad file fails before
    the plan starts; without it the prompt is looked up when the step runs (see
    prompts.py). Every run prints where its prompt was read from and writes
    ``operationalize_<step>.json`` (prompt source, examples, attempts) to
    ``experiment_dir``.
    """
    MAIN_PROMPT.check_source(prompt)  # a bad file passed here fails before the plan starts

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        loaded = MAIN_PROMPT.load(prompt)
        announce_prompts(NAME, [loaded])
        result = operationalize(
            LLMTask.from_step(step, inputs), llm,
            role_prompt=role_prompt(step, ctx, fallback=SPEC),
            prompt=loaded,
            example_provider=example_provider,
            max_attempts=max_attempts,
            experiment_dir=experiment_dir,
        )
        write_json(experiment_dir, f"operationalize_{step.id}.json", result.model_dump())
        return result.outputs

    return run
