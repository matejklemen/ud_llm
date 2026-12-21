"""Treebank data on disk: where a treebank's CoNLL-U file is, and loading it.

Shared by dataset_selection (is a treebank available locally?), code_generation
(test runs) and code_execution. Both of the latter hand the generated
``solve(treebanks)`` exactly the same structure::

    [{"id": <treebank id>, "language": <name>, "path": <.conllu>, "treebank_data": [TokenList, ...]}]
"""
from __future__ import annotations

import os
from itertools import islice
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import conllu
from tqdm import tqdm

from .common import is_dataset_value

if TYPE_CHECKING:
    from planning import ExecutionContext

DEFAULT_UD_ROOT = "UD_data"

_TREEBANK_CACHE: Dict[tuple, List[Any]] = {}


def treebank_file(data_root: str, treebank_id: str) -> Optional[str]:
    """The treebank's train split, else its test split, else any .conllu file."""
    data_dir = os.path.join(data_root, treebank_id)
    if not os.path.isdir(data_dir):
        return None
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".conllu"))
    for suffix in ("train.conllu", "test.conllu"):
        hit = next((f for f in files if f.endswith(suffix)), None)
        if hit:
            return os.path.join(data_dir, hit)
    return os.path.join(data_dir, files[0]) if files else None


def selection_from_value(val: Any) -> List[Tuple[str, str]]:
    """(language, treebank_id) pairs from one dataset_selection value."""
    if isinstance(val, dict) and "treebanks" in val:  # dataset_selection output
        return list(zip(val.get("requested_languages", []), val["treebanks"]))
    if isinstance(val, list):  # [{lang: treebank_id}, ...]
        return [next(iter(d.items())) for d in val if isinstance(d, dict) and len(d) == 1]
    return []


def treebank_selection(inputs: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(language, treebank_id) pairs from ALL dataset_selection values among the
    inputs (several when e.g. each language was selected in its own step)."""
    pairs: List[Tuple[str, str]] = []
    for val in inputs.values():
        if is_dataset_value(val) or isinstance(val, list):
            pairs += [p for p in selection_from_value(val) if p not in pairs]
    return pairs


def resolve_treebank_selection(
    inputs: Dict[str, Any], ctx: "ExecutionContext"
) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    """The treebanks a step should work on, and where they were found.

    1. the step's own inputs (the normal case);
    2. otherwise every dataset_selection result already in memory -- a safety net
       for plans in which the planner forgot the binding (plans are normally
       auto-wired, see planning/plan.py, _wire_code_generation_data).
    """
    pairs = treebank_selection(inputs)
    if pairs:
        return pairs, "inputs"
    memory = getattr(ctx, "memory", None)
    stored = memory.snapshot() if memory is not None and hasattr(memory, "snapshot") else {}
    pairs = treebank_selection({k: v for k, v in stored.items() if is_dataset_value(v)})
    return pairs, ("memory" if pairs else None)


def load_treebanks(
    selection: Sequence[Tuple[str, str]],
    data_root: str = DEFAULT_UD_ROOT,
    *,
    max_sentences: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Parse the selected treebanks (optionally only the first ``max_sentences``
    sentences of each). Parsed data is cached, so per-language code_execution
    steps do not re-read the same files. Missing treebanks are skipped."""
    out: List[Dict[str, Any]] = []
    for lang, tb_id in selection:
        path = treebank_file(data_root, tb_id)
        if path is None:
            print(f"\tNo CoNLL-U file found for treebank '{tb_id}' under '{data_root}'; skipping it.")
            continue
        key = (path, max_sentences)
        if key not in _TREEBANK_CACHE:
            with open(path, "r", encoding="utf-8") as fh:
                sents = conllu.parse_incr(fh)
                if max_sentences is not None:
                    sents = islice(sents, max_sentences)
                _TREEBANK_CACHE[key] = list(tqdm(sents, desc=f"Reading {tb_id}"))
        out.append({"id": tb_id, "language": lang, "path": path, "treebank_data": _TREEBANK_CACHE[key]})
    return out
