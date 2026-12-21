"""Adapter between the plan executor and :func:`generate_code`.

The only file of this component that knows about PlanStep / ExecutionContext:
it finds and loads the treebanks, calls the core, writes the logs, and stores
the code artifact under every declared output.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Optional

from llm_backends import LLMClient

from ..common import ComponentRunner, announce_prompts, output_names, role_prompt, write_json
from ..icl import ComponentExampleProvider
from ..llm_step import LLMTask
from ..prompting import PromptSource
from ..treebanks import DEFAULT_UD_ROOT, load_treebanks, resolve_treebank_selection
from .generation import CodeGenerationError, generate_code
from .prompts import MAIN_PROMPT, REPAIR_PROMPT
from .spec import NAME, SPEC

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep


def make_code_generation_runner(
    llm: LLMClient,
    *,
    example_provider: Optional[ComponentExampleProvider] = None,
    data_root: str = DEFAULT_UD_ROOT,
    max_test_sentences: Optional[int] = None,
    max_attempts: int = 4,
    test_timeout_seconds: Optional[int] = 600,
    prompt: Optional[PromptSource] = None,
    repair_prompt: Optional[PromptSource] = None,
    experiment_dir: Optional[str] = None,
) -> ComponentRunner:
    """code_generation: write CoNLL-U-processing code and make sure it runs.

    Loads the selected treebanks (from the step's inputs, else from memory; see
    components/treebanks.py), then writes, test-runs and repairs the code (see
    generation.py). ``max_test_sentences`` caps the test run for very large
    corpora; the accepted code's result is cached for code_execution only when
    the test ran on the full treebanks. ``prompt`` / ``repair_prompt``: custom
    prompt files, checked here (see prompts.py for the default lookup).

    Every run prints where its prompts were read from. Logs in ``experiment_dir``:
    ``codegen_attempts_<step>.json`` (every attempt, also when generation fails),
    ``code_generation_<step>.json`` (prompt sources, examples, warnings) and
    ``intermediate_<step>.py`` (the accepted code).
    """
    MAIN_PROMPT.check_source(prompt)
    REPAIR_PROMPT.check_source(repair_prompt)

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        selection, found_in = resolve_treebank_selection(inputs, ctx)
        if found_in == "memory":
            print(f"\tcode_generation: no treebanks among the inputs; using {selection} from memory.")
        data = load_treebanks(selection, data_root, max_sentences=max_test_sentences)
        templates = [MAIN_PROMPT.load(prompt), REPAIR_PROMPT.load(repair_prompt)]
        announce_prompts(NAME, templates)

        try:
            result = generate_code(
                LLMTask.from_step(step, inputs), llm, data,
                role_prompt=role_prompt(step, ctx, fallback=SPEC),
                prompt=templates[0], repair_prompt=templates[1],
                example_provider=example_provider,
                max_attempts=max_attempts,
                test_timeout_seconds=test_timeout_seconds,
                remember=max_test_sentences is None,
                treebanks_found_in=found_in,
                experiment_dir=experiment_dir,
            )
        except CodeGenerationError as e:
            write_json(experiment_dir, f"codegen_attempts_{step.id}.json", [a.model_dump() for a in e.attempts])
            raise

        write_json(experiment_dir, f"codegen_attempts_{step.id}.json", [a.model_dump() for a in result.attempts])
        write_json(experiment_dir, f"code_generation_{step.id}.json", {
            "prompts": [p.model_dump() for p in result.prompts],
            "examples": [e.model_dump() for e in result.examples],
            "validation": result.artifact.validation.model_dump(),
        })
        if result.warnings:
            print(f"\tcode_generation warnings: {result.warnings}")
        artifact = result.artifact.model_dump()
        if experiment_dir:
            with open(os.path.join(experiment_dir, f"intermediate_{step.id}.py"), "w", encoding="utf-8") as fh:
                print(artifact["source"], file=fh)
        return {name: artifact for name in output_names(step)}

    return run
