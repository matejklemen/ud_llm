"""Adapter between the plan executor and :func:`select_treebanks`.

The only file of this component that knows about PlanStep / ExecutionContext:
it pulls the query and hints out of the step's inputs, calls the core logic,
writes the logs, and maps the result onto the step's declared outputs.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Optional

from llm_backends import LLMClient

from ..common import QUERY_PARAMS, ComponentRunner, announce_prompts, role_prompt, route_outputs, user_query, write_json
from ..prompting import PromptSource
from .prompts import MAIN_PROMPT, REPAIR_PROMPT
from .metadata import DEFAULT_METADATA_PATH, DEFAULT_UD_ROOT, TreebankCatalog
from .selection import DatasetSelectionError, select_treebanks
from .spec import NAME, SPEC

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep


def _is_treebank_set(value: Any) -> bool:
    return isinstance(value, dict) and "treebanks" in value


def make_dataset_selection_runner(
    llm: LLMClient,
    *,
    metadata_path: str = DEFAULT_METADATA_PATH,
    data_root: Optional[str] = None,
    max_attempts: int = 3,
    max_per_language: int = 1,
    timeout_seconds: int = 30,
    show_language_families: bool = False,
    prompt: Optional[PromptSource] = None,
    repair_prompt: Optional[PromptSource] = None,
    experiment_dir: Optional[str] = None,
) -> ComponentRunner:
    """dataset_selection: choose concrete UD treebanks for the query's languages.

    Works with any :class:`llm_backends.LLMClient`. The query comes from the
    step's ``query`` input if bound, else from the run's external ``query``;
    every other non-dataset input (e.g. the planner's ``languages``) is passed
    to the model as a hint. ``max_per_language`` can be overridden per step via
    ``step.parameters``.

    ``prompt`` / ``repair_prompt``: custom templates (a .txt path, a directory of
    .txt parts, or a list of paths joined in order). Without them, the override in
    SYSTEM_SETTINGS/dataset_selection/ is used if present, else the shipped
    default (see components/dataset_selection/prompts.py). Files passed here are
    checked here, so a bad file fails before the plan starts.

    Every run states where each prompt was read from: printed when the step
    starts, under ``prompts`` in a report-typed output, and in the log file.
    Writes ``intermediate_<step>.py`` (the accepted code) and
    ``dataset_selection_<step>.json`` (all attempts, prompt sources) to ``experiment_dir``.
    """
    MAIN_PROMPT.check_source(prompt)  # bad files passed here fail before the plan starts
    REPAIR_PROMPT.check_source(repair_prompt)
    root = data_root or DEFAULT_UD_ROOT
    catalog: Dict[str, TreebankCatalog] = {}  # loaded on first use

    def get_catalog() -> TreebankCatalog:
        if "c" not in catalog:
            catalog["c"] = TreebankCatalog.from_file(metadata_path, data_root=root)
        return catalog["c"]

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        query = user_query(inputs, ctx)
        if not query:
            raise DatasetSelectionError(f"Step '{step.id}': no user query among the inputs or the run's externals.")
        hints = {k: v for k, v in inputs.items() if k not in QUERY_PARAMS and not _is_treebank_set(v)}
        params = getattr(step, "parameters", None) or {}
        # Read the prompts now (files may have been edited since the runner was built)
        # and say where they come from; select_treebanks uses exactly these texts.
        templates = [MAIN_PROMPT.load(prompt), REPAIR_PROMPT.load(repair_prompt)]
        announce_prompts(NAME, templates)

        result = select_treebanks(
            query, llm, get_catalog(),
            hints=hints,
            role_prompt=role_prompt(step, ctx, fallback=SPEC),
            max_attempts=max_attempts,
            max_per_language=int(params.get("max_per_language", max_per_language)),
            timeout_seconds=timeout_seconds,
            show_language_families=show_language_families,
            prompt=templates[0],
            repair_prompt=templates[1],
            on_attempt=lambda a: print(
                f"\tdataset_selection attempt {a.attempt}: "
                + ("ok" if not (a.hard_problems or a.soft_problems) else "; ".join(a.hard_problems + a.soft_problems)[:300])
            ),
        )

        if experiment_dir:
            with open(os.path.join(experiment_dir, f"intermediate_{step.id}.py"), "w", encoding="utf-8") as fh:
                print(result.code.strip(), file=fh)

        write_json(experiment_dir, f"dataset_selection_{step.id}.json", result.model_dump())
        for note in result.notes:
            print(f"\tdataset_selection: {note}")
        report = {
            "selected": len(result.selections),
            "languages": sorted({s.language for s in result.selections}),
            "attempts": len(result.attempts),
            "prompts": [p.model_dump() for p in result.prompts],
            "notes": result.notes,
        }
        return route_outputs(step, result=result.to_step_output(), report=report)

    return run
