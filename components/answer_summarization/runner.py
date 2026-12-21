"""Adapter between the plan executor and :func:`summarize`.

The only file of this component that knows about PlanStep / ExecutionContext.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Optional

from llm_backends import LLMClient

from ..common import ComponentRunner, announce_prompts, role_prompt, write_json
from ..llm_step import LLMTask
from ..prompting import PromptSource
from .figures import collect_figures
from .prompts import FIGURES_PROMPT, main_prompt_for
from .spec import NAME, SPEC
from .summarization import summarize

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep


def make_answer_summarization_runner(
    llm: LLMClient,
    *,
    answer_filename: str = "answer_{step_id}.md",
    prompt: Optional[PromptSource] = None,
    figures_prompt: Optional[PromptSource] = None,
    max_examples: int = 3,
    max_attempts: int = 2,
    user_profile: Optional[str] = None,
    experiment_dir: Optional[str] = None,
) -> ComponentRunner:
    """answer_summarization: write the grounded final answer for the user.

    If the inputs contain figure sets (from a visualization step), the model is
    told to embed them, and any image link in the answer that does not point to a
    produced figure is removed. The Markdown answer is also written to
    ``<experiment_dir>/<answer_filename>``; figure paths are relative to the
    experiment directory, so the images render when that file is opened.
    ``prompt`` / ``figures_prompt``: custom prompt files, checked here (see
    prompts.py). Every run prints where its prompts were read from and writes
    ``answer_summarization_<step>.json`` (prompt sources, figures, attempts).

    ``user_profile``: the profile to write for (see user_profiles/); it selects the
    main prompt (see prompts.py). None: the experiment's profile, from
    ``<experiment_dir>/user_profile.json``, else the default profile. A step
    parameter ``user_profile`` overrides both.
    """
    if user_profile is not None:
        from user_profiles import load_profiles

        load_profiles().get(user_profile)  # an unknown profile fails here, before the plan runs
    main_prompt_for(user_profile)[0].check_source(prompt)
    FIGURES_PROMPT.check_source(figures_prompt)

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        params = getattr(step, "parameters", None) or {}
        profile = params.get("user_profile") or user_profile or _experiment_profile(experiment_dir)
        main_spec, _ = main_prompt_for(profile)
        if profile:
            print(f"\t{NAME}: writing for the user profile '{profile}'.")
        templates = [main_spec.load(prompt)]
        if collect_figures(inputs):  # the figures prompt is only used (and needed) with figures
            templates.append(FIGURES_PROMPT.load(figures_prompt))
        announce_prompts(NAME, templates)

        result = summarize(
            LLMTask.from_step(step, inputs), llm,
            role_prompt=role_prompt(step, ctx, fallback=SPEC),
            prompt=templates[0],
            figures_prompt=templates[1] if len(templates) > 1 else None,
            max_examples=int(params.get("max_examples", max_examples)),
            max_attempts=max_attempts,
            profile=profile,
        )
        write_json(experiment_dir, f"answer_summarization_{step.id}.json", result.model_dump(exclude={"outputs"}))
        if experiment_dir and result.answer_output is not None:
            path = os.path.join(experiment_dir, answer_filename.format(step_id=step.id))
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(result.answer.rstrip() + "\n")
            print(f"\tanswer_summarization: wrote the answer to '{path}'.")
        return result.outputs

    return run


def _experiment_profile(experiment_dir: Optional[str]) -> Optional[str]:
    from user_profiles import load_experiment_profile

    saved = load_experiment_profile(experiment_dir)
    return saved.profile if saved else None
