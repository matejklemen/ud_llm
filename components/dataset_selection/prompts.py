"""The prompts of dataset_selection and how the model's reply is read.

Two editable templates (see components/prompting.py for where overrides go):

  main    the request for ``select_treebank``; default: default_prompts/main.txt
          (the original prompt, unchanged)
  repair  appended to ``main`` after a failed attempt; default: default_prompts/repair.txt

Override them with SYSTEM_SETTINGS/dataset_selection/main.txt (or a directory
SYSTEM_SETTINGS/dataset_selection/main/ of .txt parts), or pass files in code:
``select_treebanks(..., prompt="my_prompt.txt")`` /
``make_dataset_selection_runner(..., prompt=["task.txt", "constraints.txt"])``.
Placeholders are written {{user_query}}; any other brace (JSON, code) is plain text.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_backends import strip_reasoning

from ..prompting import PromptSpec, register
from .metadata import TreebankCatalog
from .sandbox import ENTRYPOINT
from .spec import NAME

_DEFAULTS = Path(__file__).resolve().parent / "default_prompts"

MAIN_PROMPT = register(PromptSpec(
    component=NAME,
    name="main",
    default_path=_DEFAULTS / "main.txt",
    description="Asks the model for select_treebank(treebank_metadata). Sent as the user message.",
    required=("user_query",),
    variables={
        "user_query": "The user's question.",
        "maybe_language_family_options": (
            "'. Possible values: <families>' when show_language_families is on, else '' "
            "(meant to follow the language_family description)."
        ),
        "language_families": "All language_family values in the metadata, '; '-separated.",
        "available_languages": "All language names in the metadata, ', '-separated.",
        "hints": (
            "Inputs the experiment plan gave the step besides the query (e.g. languages, spec), "
            "one '- name: value' line each; '(none)' if there are none."
        ),
        "max_per_language": "How many treebanks per language are kept (int).",
    },
))

REPAIR_PROMPT = register(PromptSpec(
    component=NAME,
    name="repair",
    default_path=_DEFAULTS / "repair.txt",
    description="Appended (after a blank line) to the main prompt when the previous attempt failed.",
    variables={
        "code": "The previous attempt's code.",
        "output": "What it returned (JSON), or '(nothing: it failed)'.",
        "problems": "The problems found, one '- ...' line each.",
    },
))

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _render_value(value: Any, limit: int = 2000) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " … [truncated]"


def main_values(
    query: str,
    *,
    catalog: TreebankCatalog,
    hints: Optional[Dict[str, Any]] = None,
    show_language_families: bool = False,
    max_per_language: int = 1,
) -> Dict[str, Any]:
    """The values of every variable of the main prompt."""
    families = "; ".join(catalog.language_families())
    return {
        "user_query": query,
        "maybe_language_family_options": f". Possible values: {families}" if show_language_families else "",
        "language_families": families,
        "available_languages": ", ".join(catalog.languages()),
        "hints": "\n".join(f"- {k}: {_render_value(v)}" for k, v in (hints or {}).items()) or "(none)",
        "max_per_language": max_per_language,
    }


def repair_values(code: str, output: Any, problems: List[str]) -> Dict[str, Any]:
    """The values of every variable of the repair prompt."""
    return {
        "code": code,
        "output": "(nothing: it failed)" if output is None else _render_value(output, 1500),
        "problems": "\n".join(f"- {p}" for p in problems),
    }


def extract_code(reply: str) -> str:
    """The code in a model reply: the longest fenced block defining the entrypoint,
    else the longest fenced block, else the whole reply (reasoning removed)."""
    text = strip_reasoning(reply)
    blocks = [b.strip("\n") for b in _CODE_BLOCK_RE.findall(text)]
    with_entry = [b for b in blocks if re.search(rf"^def {ENTRYPOINT}\(", b, re.M)]
    if with_entry or blocks:
        return max(with_entry or blocks, key=len)
    return text.strip()


def static_problems(source: str) -> List[str]:
    """Problems found without running the code (empty list == looks runnable)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == ENTRYPOINT), None)
    if fn is None:
        return [f"The code defines no top-level function `{ENTRYPOINT}(treebank_metadata)`."]
    if len(fn.args.args) != 1:
        return [f"`{ENTRYPOINT}` must take exactly one argument (treebank_metadata)."]
    return []
