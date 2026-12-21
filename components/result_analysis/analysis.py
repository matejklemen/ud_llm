"""Core logic of result_analysis: raw results -> structured findings.

    analyze_results(task, llm)       any LLMTask (what the runner uses)
    analyze(results, llm)            just the results (scripts, an API)

Example sentences in the inputs are capped (``max_examples`` per answer option)
before they reach the model; the statistics are passed unchanged.
Independent of plans and executors.

TODO (from the original code): this should be no-op or code generation.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Union

from llm_backends import LLMClient

from ..common import cap_examples
from ..llm_step import LLMTask, OutputSpec, empty_output_problems, prompted_system, run_llm_step
from ..prompting import LoadedPrompt, PromptSource
from ..schemas import PromptUsage
from .prompts import MAIN_PROMPT
from .schemas import ResultAnalysisResult
from .spec import NAME

DEFAULT_TITLE = "Analyse the results"
DEFAULT_DESCRIPTION = (
    "Interpret the raw results: compare the relevant quantities, test differences where "
    "applicable, and flag confounds and caveats (corpus size, annotation scheme, genre)."
)


def check_findings(outputs: Dict[str, Any]) -> List[str]:
    """Problems with the produced outputs (empty list == fine)."""
    return empty_output_problems(outputs, "findings")


def analyze_results(
    task: LLMTask,
    llm: LLMClient,
    *,
    role_prompt: str = "",
    prompt: Union[PromptSource, LoadedPrompt, None] = None,
    max_examples: int = 3,
    max_attempts: int = 2,
) -> ResultAnalysisResult:
    """Produce ``task``'s outputs (the findings).

    The system prompt is ``role_prompt`` followed by the result_analysis prompt
    (``prompt``: files or an already loaded prompt; default: settings override,
    else the shipped default).
    """
    system, loaded = prompted_system(role_prompt, MAIN_PROMPT, prompt)
    trimmed = replace(task, inputs=cap_examples(task.inputs, k=max_examples))
    step = run_llm_step(trimmed, llm, system=system, max_attempts=max_attempts, check=check_findings)
    return ResultAnalysisResult(
        outputs=step.outputs, prompts=[PromptUsage(**loaded.source())], attempts=step.attempts,
        max_examples=max_examples,
    )


def analyze(
    results: Dict[str, Any],
    llm: LLMClient,
    *,
    context: Optional[Dict[str, Any]] = None,
    output_name: str = "findings",
    **kwargs: Any,
) -> ResultAnalysisResult:
    """Analyse raw results given as {name: value} (plus optional context such as
    the query or the spec); the findings are ``result.outputs[output_name]``.
    ``kwargs`` go to :func:`analyze_results` (prompt, max_examples, ...)."""
    task = LLMTask(
        component=NAME, title=DEFAULT_TITLE, description=DEFAULT_DESCRIPTION,
        inputs={**results, **(context or {})},
        outputs=[OutputSpec(output_name, "findings", "Structured findings.")],
    )
    return analyze_results(task, llm, **kwargs)
