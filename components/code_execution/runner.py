"""Adapter between the plan executor and :func:`execute`.

The only file of this component that knows about PlanStep / ExecutionContext:
it finds the code artifact and the treebanks among the inputs, runs the code,
logs a report, and maps the result onto the step's declared outputs.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Dict, Optional

from ..code_artifact import CodeExecutionError
from ..common import ComponentRunner, route_outputs, write_json
from ..treebanks import DEFAULT_UD_ROOT, load_treebanks, resolve_treebank_selection
from .execution import execute, find_code_artifact

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep

# Options of the earlier (never implemented) subprocess sandbox; accepted so that
# existing configurations keep working, but they have no effect.
_IGNORED_OPTIONS = ("cpu_seconds", "mem_bytes", "sandbox_command", "python_executable")


def make_code_execution_runner(
    *,
    data_root: str = DEFAULT_UD_ROOT,
    timeout_seconds: Optional[int] = None,
    use_cache: bool = True,
    experiment_dir: Optional[str] = None,
    **ignored: Any,
) -> ComponentRunner:
    """code_execution: run a code artifact against the selected treebanks (no LLM).

    Loads the full selected treebanks (from the step's inputs, else from memory;
    see components/treebanks.py) and runs the artifact's ``solve(treebanks)``
    in-process -- NOT a security sandbox. ``timeout_seconds``: wall-clock limit
    (POSIX main thread only; None = no limit). ``use_cache``: reuse
    code_generation's test-run result for the same code and data.

    Outputs: every report-typed output (name/type mentioning report, log, error,
    exec, trace) gets the execution report; every other output gets the result.
    Problems with the result are printed and reported, not raised; a failing
    solve() raises :class:`CodeExecutionError` naming the line of generated code.
    Writes ``code_execution_<step>.json`` (the report) to ``experiment_dir``.
    """
    unknown = sorted(set(ignored) - set(_IGNORED_OPTIONS))
    if unknown:
        raise TypeError(f"make_code_execution_runner() got unexpected option(s) {unknown}.")
    if ignored:
        warnings.warn(
            f"code_execution ignores {sorted(ignored)}: generated code runs in-process "
            "(there is no subprocess sandbox).", stacklevel=2,
        )

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        artifact = find_code_artifact(inputs)
        selection, found_in = resolve_treebank_selection(inputs, ctx)
        if found_in == "memory":
            print(f"\tcode_execution: no treebanks among the inputs; using {selection} from memory.")
        treebanks = load_treebanks(selection, data_root)
        if not treebanks:
            raise CodeExecutionError(f"code_execution: none of the selected treebanks was found under '{data_root}'.")

        result = execute(
            artifact, treebanks, timeout_seconds=timeout_seconds, use_cache=use_cache, treebanks_found_in=found_in
        )
        report = result.report
        if report.hard_problems or report.soft_problems:
            print(f"\tcode_execution WARNING for step '{step.id}': {report.hard_problems + report.soft_problems}")
        write_json(experiment_dir, f"code_execution_{step.id}.json", report.model_dump())
        return route_outputs(step, result=result.output, report=report.model_dump())

    return run
