"""Core logic of code_execution: run a code artifact's ``solve(treebanks)``.

No model is involved: this only executes code (see components/code_artifact.py
for the contract) and reports problems with its result; interpreting the result
is result_analysis's job.

    execute(artifact, treebanks)              loaded treebanks (what the runner uses)
    execute_on(artifact, selection, data_root)   (language, treebank id) pairs (scripts, an API)

If code_generation already test-ran the same code on the same (full) treebanks,
its cached result is reused instead of running the code again.
The code runs IN-PROCESS: this is NOT a security sandbox.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..code_artifact import (
    ENTRYPOINT,
    RESULT_CACHE,
    CodeExecutionError,
    call_solve,
    generated_traceback,
    normalise_code_artifact,
    remember_result,
    result_key,
    result_problems,
)
from ..treebanks import DEFAULT_UD_ROOT, load_treebanks
from .schemas import ExecutionReport, ExecutionResult

# Input names under which a plan typically hands over the code.
CODE_PARAMS = ("code", "script", "program", "artifact", "extraction_code")


def find_input(
    inputs: Dict[str, Any],
    *,
    prefer_params: Sequence[str] = (),
    predicate: Optional[Callable[[Any], bool]] = None,
) -> Any:
    """Locate one input by preferred param name, else by a value predicate."""
    for name in prefer_params:
        if name in inputs:
            return inputs[name]
    if predicate is not None:
        for value in inputs.values():
            if predicate(value):
                return value
    return None


def find_code_artifact(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """The code artifact among a step's inputs (by name, else by shape), normalised."""
    val = find_input(
        inputs,
        prefer_params=CODE_PARAMS,
        predicate=lambda v: (isinstance(v, dict) and "source" in v)
        or (isinstance(v, str) and ("def " in v or "\n" in v)),
    )
    if val is None:
        raise CodeExecutionError("code_execution: no code artifact among the inputs.")
    return normalise_code_artifact(val)


def execute(
    artifact: Dict[str, Any],
    treebanks: List[Dict[str, Any]],
    *,
    timeout_seconds: Optional[int] = None,
    use_cache: bool = True,
    treebanks_found_in: Optional[str] = None,
) -> ExecutionResult:
    """Run ``artifact`` on loaded ``treebanks`` (see components/treebanks.py).

    Raises :class:`CodeExecutionError` if the artifact is not Python, there are no
    treebanks, or solve() raises. Problems with the returned value (not a dict,
    all-zero statistics, no examples, ...) do not raise; they are in the report.
    ``timeout_seconds``: wall-clock limit (POSIX main thread only); None = no limit.
    """
    artifact = normalise_code_artifact(artifact)
    if (artifact.get("language") or "python").lower() != "python":
        raise CodeExecutionError(f"code_execution only runs Python here; got language {artifact.get('language')!r}.")
    if not treebanks:
        raise CodeExecutionError("code_execution: no treebank data to run on.")
    source = artifact["source"]
    n_sentences = sum(len(tb["treebank_data"]) for tb in treebanks)

    cached = RESULT_CACHE.get(result_key(source, treebanks)) if use_cache else None
    seconds = 0.0
    if cached is not None:
        print("\tcode_execution: reusing the result of code_generation's test run on the same data.")
        output = json.loads(cached)
    else:
        start = time.perf_counter()
        try:
            output = call_solve(source, treebanks, timeout_seconds)
        except CodeExecutionError:
            raise
        except Exception as e:  # noqa: BLE001 -- report where in the generated code it failed
            raise CodeExecutionError(f"{ENTRYPOINT}() raised an exception on the data:\n{generated_traceback(e, source)}") from e
        seconds = round(time.perf_counter() - start, 3)
        remember_result(source, treebanks, output)

    hard, soft = result_problems(output, n_sentences)
    report = ExecutionReport(
        treebanks=[tb["id"] for tb in treebanks], sentences=n_sentences, treebanks_found_in=treebanks_found_in,
        reused_test_run=cached is not None, seconds=seconds, hard_problems=hard, soft_problems=soft,
    )
    return ExecutionResult(output=output, report=report)


def execute_on(
    artifact: Dict[str, Any],
    selection: Sequence[Tuple[str, str]],
    data_root: str = DEFAULT_UD_ROOT,
    **kwargs: Any,
) -> ExecutionResult:
    """Load the (language, treebank id) pairs from ``data_root`` and run ``artifact``
    on them. ``kwargs`` go to :func:`execute`."""
    treebanks = load_treebanks(selection, data_root)
    if not treebanks:
        raise CodeExecutionError(f"code_execution: none of the selected treebanks was found under '{data_root}'.")
    return execute(artifact, treebanks, **kwargs)
