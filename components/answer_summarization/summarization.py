"""Core logic of answer_summarization: evidence -> the final Markdown answer.

    summarize(task, llm)                  any LLMTask (what the runner uses)
    answer_query(query, evidence, llm)    just the question and the evidence (scripts, an API)

Figure sets among the inputs are reduced to what the answer needs, the figures
prompt is added when there are figures, example sentences are capped, and after
the call every image link that does not point to a produced figure is removed
(figures.py). Independent of plans and executors.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Union

from llm_backends import LLMClient

from ..common import cap_examples
from ..llm_step import LLMTask, OutputSpec, empty_output_problems, run_llm_step
from ..prompting import LoadedPrompt, PromptSource
from ..schemas import PromptUsage
from .figures import clean_answer, collect_figures, compact_figure_sets
from .prompts import FIGURES_PROMPT, main_prompt_for
from .schemas import AnswerResult
from .spec import NAME

PromptArg = Union[PromptSource, LoadedPrompt, None]


def check_answer(outputs: Dict[str, Any]) -> List[str]:
    """Problems with the produced outputs (empty list == fine)."""
    return empty_output_problems(outputs, "answer")


def _loaded(spec: Any, source: PromptArg) -> LoadedPrompt:
    return source if isinstance(source, LoadedPrompt) else spec.load(source)


def summarize(
    task: LLMTask,
    llm: LLMClient,
    *,
    role_prompt: str = "",
    prompt: PromptArg = None,
    figures_prompt: PromptArg = None,
    max_examples: int = 3,
    max_attempts: int = 2,
    profile: Optional[str] = None,
) -> AnswerResult:
    """Write the answer for ``task``. The system prompt is ``role_prompt``, the
    main prompt and -- only if the inputs contain figures -- the figures prompt.

    ``profile``: the user profile to write for; it selects the main prompt
    ('main' for the default profile, 'profiles/<profile>' otherwise). An explicit
    ``prompt`` is used instead, whatever the profile."""
    figures = collect_figures(task.inputs)
    main_spec, notes = main_prompt_for(profile)
    for note in notes:
        print(f"\tanswer_summarization: {note}")
    main_tpl = _loaded(main_spec, prompt)
    instructions = main_spec.render(main_tpl.text)
    used_prompts = [main_tpl]
    if figures:
        figures_tpl = _loaded(FIGURES_PROMPT, figures_prompt)
        instructions += "\n\n" + FIGURES_PROMPT.render(figures_tpl.text)
        used_prompts.append(figures_tpl)
    system = f"{role_prompt}\n{instructions}" if role_prompt else instructions

    trimmed = replace(task, inputs=cap_examples(compact_figure_sets(task.inputs), k=max_examples))
    step = run_llm_step(trimmed, llm, system=system, max_attempts=max_attempts, check=check_answer)

    allowed = {f["path"] for f in figures}
    outputs = dict(step.outputs)
    answer_output: Optional[str] = None
    removed_all: List[str] = []
    embedded: set = set()
    for name, value in outputs.items():
        if not isinstance(value, str):
            continue
        value, removed, used = clean_answer(value, allowed)
        if removed:
            print(f"\tanswer_summarization: removed image link(s) to unknown figures: {removed}")
        if figures and not used and answer_output is None:
            print("\tanswer_summarization: figures were available but none was embedded.")
        outputs[name] = value
        removed_all += removed
        embedded |= used
        answer_output = answer_output or name

    return AnswerResult(
        outputs=outputs, answer_output=answer_output,
        figures_available=sorted(allowed), figures_embedded=sorted(embedded), removed_image_links=removed_all,
        user_profile=profile, prompts=[PromptUsage(**t.source()) for t in used_prompts], attempts=step.attempts,
    )


def answer_query(
    query: str,
    evidence: Dict[str, Any],
    llm: LLMClient,
    *,
    output_name: str = "final_answer",
    **kwargs: Any,
) -> AnswerResult:
    """Answer ``query`` from ``evidence`` ({name: findings, results, figure sets, ...});
    the Markdown is ``result.answer``. ``kwargs`` go to :func:`summarize`
    (e.g. ``profile="literal"``)."""
    task = LLMTask(
        component=NAME, title="Write answer",
        description="Answer the user's question from the evidence, as a Markdown answer.",
        inputs={"query": query, **evidence},
        outputs=[OutputSpec(output_name, "answer", "The Markdown answer for the user.")],
        input_origins={"query": "the user's question"},
    )
    return summarize(task, llm, **kwargs)
