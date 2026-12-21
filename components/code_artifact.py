"""The code artifact: the contract between code_generation and code_execution.

A code artifact is ``{"language": "python", "source": "...", "entrypoint": "solve",
"output_schema": {...}, "validation": {...}}``. Its source defines
``solve(treebanks)`` (treebanks as in components/treebanks.py) returning a
JSON-serialisable dict: statistics first, then a flat ``examples`` list.

Shared by code_generation (test runs on the real data) and code_execution:
running ``solve``, checking its result, and a cache so that code_execution does
not recompute what code_generation's test run already computed.
Generated code runs in-process: THIS IS NOT A SECURITY SANDBOX.
"""
from __future__ import annotations

import hashlib
import json
import signal
import threading
import traceback
from typing import Any, Dict, List, Optional, Tuple

from .common import RunnerError

ENTRYPOINT = "solve"


class CodeExecutionError(RunnerError):
    """Running generated code failed at the harness level (not just a non-zero exit)."""


class _Timeout(Exception):
    pass


# ---- running solve(treebanks) ----------------------------------------------- #
def call_solve(source: str, treebanks: List[Dict[str, Any]], timeout_seconds: Optional[int] = None) -> Any:
    """exec ``source`` and return ``solve(treebanks)``. The time limit uses
    SIGALRM, so it is only enforced on POSIX in the main thread."""
    use_alarm = bool(timeout_seconds) and hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    if use_alarm:
        def _on_alarm(signum, frame):
            raise _Timeout(f"solve() did not finish within {timeout_seconds} s")
        previous = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(int(timeout_seconds))
    try:
        namespace: Dict[str, Any] = {"__name__": "generated_analysis"}
        exec(compile(source, "<generated>", "exec"), namespace)
        if not callable(namespace.get(ENTRYPOINT)):
            raise CodeExecutionError("the code defines no function `solve`")
        return namespace[ENTRYPOINT](treebanks)
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)


def generated_traceback(exc: BaseException, source: str) -> str:
    """Traceback restricted to the generated code's own frames, with its lines."""
    src_lines = source.splitlines()
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<generated>"]
    out = []
    for f in frames[-4:]:
        line = src_lines[f.lineno - 1].strip() if f.lineno and 0 < f.lineno <= len(src_lines) else ""
        out.append(f"  line {f.lineno}, in {f.name}: {line}")
    out.append(f"{type(exc).__name__}: {exc}")
    return "\n".join(out)


# ---- result cache (code_generation's test run -> code_execution) ----------- #
RESULT_CACHE: Dict[tuple, str] = {}


def result_key(source: str, treebanks: List[Dict[str, Any]]) -> tuple:
    data = tuple((tb["path"], len(tb["treebank_data"])) for tb in treebanks)
    return hashlib.sha256(source.encode("utf-8")).hexdigest(), data


def remember_result(source: str, treebanks: List[Dict[str, Any]], result: Any) -> None:
    try:
        RESULT_CACHE[result_key(source, treebanks)] = json.dumps(result)
    except (TypeError, ValueError):
        pass


# ---- checking a result ------------------------------------------------------ #
def numeric_leaves(value: Any) -> List[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [value]
    if isinstance(value, dict):
        return [x for v in value.values() for x in numeric_leaves(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in numeric_leaves(v)]
    return []


def result_problems(result: Any, n_sentences: int) -> Tuple[List[str], List[str]]:
    """(hard, soft) problems with a solve() result. Hard problems make the code
    unusable; soft ones (all-zero statistics, no examples) are very likely bugs but
    can be legitimate, so they trigger a repair attempt yet do not block the code."""
    if not isinstance(result, dict):
        return [f"solve() returned {type(result).__name__}, expected a dict."], []
    try:
        json.dumps(result)
    except (TypeError, ValueError) as e:
        return [f"The result is not JSON-serialisable ({e}); use string keys and lists, not sets/tuples."], []
    stats = {k: v for k, v in result.items() if k != "examples"}
    if not stats:
        return ["The result contains no statistics (only 'examples' or nothing)."], []
    soft: List[str] = []
    numbers = numeric_leaves(stats)
    if not numbers:
        soft.append("The statistics contain no numbers.")
    elif not any(numbers):
        soft.append(
            f"Every number in the statistics is 0 on {n_sentences} sentences. That almost "
            "always means a condition never matches the data. Re-check each condition against the DATA "
            "PROFILE (exact UPOS/DEPREL/FEATS values, feats as a dict, deprel subtypes, integer ids/heads)."
        )
    examples = result.get("examples")
    if not isinstance(examples, list) or (any(numbers) and not examples):
        soft.append('The result needs a non-empty flat list under "examples" (last key).')
    elif examples and not all(isinstance(e, dict) and "answer" in e for e in examples):
        soft.append('Every item in "examples" must be a dict with an "answer" key.')
    return [], soft


# ---- artifact shape ----------------------------------------------------------- #
def normalise_code_artifact(val: Any) -> Dict[str, Any]:
    if isinstance(val, dict) and "source" in val:
        val.setdefault("language", "python")
        val.setdefault("entrypoint", None)
        return val
    if isinstance(val, str):
        return {"language": "python", "source": val, "entrypoint": None, "output_schema": None}
    # Unknown shape: wrap it so nothing downstream crashes on attribute access.
    return {"language": "python", "source": "", "entrypoint": None, "output_schema": None, "raw": val}
