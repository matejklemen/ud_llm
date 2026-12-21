"""Adapter between the plan executor and :func:`analyze_results`.

The only file of this component that knows about PlanStep / ExecutionContext.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from llm_backends import LLMClient

from ..common import ComponentRunner, announce_prompts, role_prompt, write_json
from ..llm_step import LLMTask
from ..prompting import PromptSource
from .analysis import analyze_results
from .prompts import MAIN_PROMPT
from .spec import NAME, SPEC

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep


def make_result_analysis_runner(
    llm: LLMClient,
    *,
    prompt: Optional[PromptSource] = None,
    max_examples: int = 3,
    max_attempts: int = 2,
    experiment_dir: Optional[str] = None,
) -> ComponentRunner:
    """result_analysis: interpret raw results — compare, test, flag confounds.

    ``max_examples``: example sentences kept per answer option in the inputs
    (overridable per step via ``step.parameters["max_examples"]``).
    ``prompt``: custom prompt file(s), checked here, so a bad file fails before
    the plan starts; without it the prompt is looked up when the step runs (see
    prompts.py). Every run prints where its prompt was read from and writes
    ``result_analysis_<step>.json`` (prompt source, attempts) to ``experiment_dir``.
    """
    MAIN_PROMPT.check_source(prompt)

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        loaded = MAIN_PROMPT.load(prompt)
        announce_prompts(NAME, [loaded])
        params = getattr(step, "parameters", None) or {}
        result = analyze_results(
            LLMTask.from_step(step, inputs), llm,
            role_prompt=role_prompt(step, ctx, fallback=SPEC),
            prompt=loaded,
            max_examples=int(params.get("max_examples", max_examples)),
            max_attempts=max_attempts,
        )
        write_json(experiment_dir, f"result_analysis_{step.id}.json", result.model_dump())
        return result.outputs

    return run
