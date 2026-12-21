"""Core logic of operationalize: a fuzzy question -> a measurable spec over UD.

    operationalize(task, llm)           any LLMTask (what the runner uses)
    operationalize_query(query, llm)    just a question (scripts, an API)

Independent of plans and executors.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from llm_backends import LLMClient

from ..icl import ComponentExampleProvider, examples_used, render_component_examples, select_examples
from ..llm_step import LLMTask, OutputSpec, empty_output_problems, prompted_system, run_llm_step
from ..prompting import LoadedPrompt, PromptSource
from ..schemas import PromptUsage
from .prompts import MAIN_PROMPT
from .schemas import OperationalizationResult
from .spec import NAME

DEFAULT_TITLE = "Operationalize the query"
DEFAULT_DESCRIPTION = (
    "Define the studied phenomenon over UD annotation layers (UPOS, FEATS, DEPREL, HEAD, ...): "
    "the unit of analysis, the measure, and any comparison dimensions."
)


def check_spec(outputs: Dict[str, Any]) -> List[str]:
    """Problems with the produced outputs (empty list == fine)."""
    return empty_output_problems(outputs, "spec")


def operationalize(
    task: LLMTask,
    llm: LLMClient,
    *,
    role_prompt: str = "",
    prompt: Union[PromptSource, LoadedPrompt, None] = None,
    example_provider: Optional[ComponentExampleProvider] = None,
    max_attempts: int = 2,
    experiment_dir: Optional[str] = None,
) -> OperationalizationResult:
    """Produce ``task``'s outputs (the spec).

    The system prompt is ``role_prompt`` followed by the operationalize prompt
    (``prompt``: files or an already loaded prompt; default: settings override,
    else the shipped default). ``example_provider`` supplies in-context examples;
    with ``experiment_dir`` their selection is logged to icl_<step_id>.json.
    """
    system, loaded = prompted_system(role_prompt, MAIN_PROMPT, prompt)

    hits = []
    if example_provider is not None:
        hits = select_examples(
            task.example_request(), example_provider, step_id=task.step_id or NAME, experiment_dir=experiment_dir
        )
    block = render_component_examples(hits, component=task.component)

    step = run_llm_step(task, llm, system=system, examples_block=block, max_attempts=max_attempts, check=check_spec)
    return OperationalizationResult(
        outputs=step.outputs,
        prompts=[PromptUsage(**loaded.source())],
        examples=examples_used(hits),
        attempts=step.attempts,
    )


def operationalize_query(
    query: str,
    llm: LLMClient,
    *,
    context: Optional[Dict[str, Any]] = None,
    output_name: str = "spec",
    **kwargs: Any,
) -> OperationalizationResult:
    """Operationalize a bare question; the spec is ``result.outputs[output_name]``.
    ``kwargs`` go to :func:`operationalize` (prompt, example_provider, ...)."""
    task = LLMTask(
        component=NAME, title=DEFAULT_TITLE, description=DEFAULT_DESCRIPTION,
        inputs={"query": query, **(context or {})},
        outputs=[OutputSpec(output_name, "spec", "The operationalized spec.")],
        input_origins={"query": "the user's question"},
    )
    return operationalize(task, llm, **kwargs)
