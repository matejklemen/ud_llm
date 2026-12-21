"""Adapter between the plan executor and :func:`visualize`.

The only file of this component that knows about PlanStep / ExecutionContext:
it places the figures in ``<experiment_dir>/<figures_subdir>/<step.id>/``, finds
the user's question, writes the logs, and stores the figure set under every
declared output.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Optional

from llm_backends import LLMClient

from ..common import ComponentRunner, announce_prompts, output_names, role_prompt, user_query, write_json
from ..llm_step import LLMTask
from ..prompting import PromptSource
from .palette import PALETTE_FILE
from .prompts import CODE_PROMPT, DESIGN_PROMPT, REPAIR_PROMPT
from .spec import NAME, SPEC
from .visualization import VisualizationError, visualize

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep


def make_visualization_runner(
    llm: LLMClient,
    *,
    max_attempts: int = 3,
    max_design_attempts: int = 2,
    max_figures: int = 3,
    timeout_seconds: int = 120,
    python_executable: Optional[str] = None,
    figures_subdir: str = "figures",
    fail_on_error: bool = False,
    design_prompt: Optional[PromptSource] = None,
    code_prompt: Optional[PromptSource] = None,
    repair_prompt: Optional[PromptSource] = None,
    experiment_dir: Optional[str] = None,
) -> ComponentRunner:
    """visualization: design figures for the user's question, then plot them.

    See visualization.py for the stages. Figures go to
    ``<experiment_dir>/<figures_subdir>/<step.id>/``; colours are shared by all
    visualization steps of a run via ``<figures_subdir>/palette.json``.
    ``max_figures`` can be overridden per step via ``step.parameters``.
    ``design_prompt`` / ``code_prompt`` / ``repair_prompt``: custom prompt files,
    checked here (see prompts.py for the default lookup).

    Every run prints where its prompts were read from. With ``experiment_dir``:
    ``viz_attempts_<step>.json`` (design and every attempt, also when the step
    fails), ``visualization_<step>.json`` (prompt sources) and
    ``intermediate_<step>.py`` (the accepted code).
    """
    DESIGN_PROMPT.check_source(design_prompt)
    CODE_PROMPT.check_source(code_prompt)
    REPAIR_PROMPT.check_source(repair_prompt)

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        base_dir = experiment_dir or "."
        params = getattr(step, "parameters", None) or {}
        rel_dir = os.path.join(figures_subdir, step.id)
        templates = [DESIGN_PROMPT.load(design_prompt), CODE_PROMPT.load(code_prompt), REPAIR_PROMPT.load(repair_prompt)]
        announce_prompts(NAME, templates)

        try:
            result = visualize(
                LLMTask.from_step(step, inputs), llm,
                query=user_query(inputs, ctx),
                output_dir=os.path.join(base_dir, rel_dir),
                rel_dir=rel_dir,
                palette_path=os.path.join(base_dir, figures_subdir, PALETTE_FILE),
                role_prompt=role_prompt(step, ctx, fallback=SPEC),
                design_prompt=templates[0], code_prompt=templates[1], repair_prompt=templates[2],
                max_attempts=max_attempts,
                max_design_attempts=max_design_attempts,
                max_figures=int(params.get("max_figures", max_figures)),
                timeout_seconds=timeout_seconds,
                python_executable=python_executable,
                fail_on_error=fail_on_error,
            )
        except VisualizationError as e:
            write_json(experiment_dir, f"viz_attempts_{step.id}.json", e.attempts)
            raise

        write_json(experiment_dir, f"viz_attempts_{step.id}.json", result.attempts)
        write_json(experiment_dir, f"visualization_{step.id}.json", {"prompts": [p.model_dump() for p in result.prompts]})
        figure_set = result.figure_set.model_dump()
        if experiment_dir and figure_set["code"]:
            with open(os.path.join(experiment_dir, f"intermediate_{step.id}.py"), "w", encoding="utf-8") as fh:
                print(figure_set["code"], file=fh)
        return {name: figure_set for name in output_names(step)}

    return run
