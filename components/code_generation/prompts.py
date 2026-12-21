"""The prompts of code_generation.

  main    the contract for the generated code (appended to the component role in
          the system prompt). Parsing depends on its REPLY FORMAT: one ```python block.
  repair  appended to the user message after a failed attempt.

Each is read from the first of:
  * files passed in code: ``make_code_generation_runner(..., prompt="my.txt",
    repair_prompt=...)`` (or a directory of .txt parts, or a list of paths);
  * SYSTEM_SETTINGS/code_generation/<name>.txt (or a directory of parts <name>/);
  * SYSTEM_SETTINGS/code_generation.txt -- main only: its old location, still read;
  * the shipped default, default_prompts/<name>.txt.

The user message itself (step, inputs, DATA PROFILE, reply instruction) is built
in generation.py. Placeholders are written {{name}}; all other text, braces
included, is sent as written.
"""
from __future__ import annotations

from pathlib import Path

from ..prompting import PromptSpec, register
from .spec import NAME

_DEFAULTS = Path(__file__).resolve().parent / "default_prompts"

MAIN_PROMPT = register(PromptSpec(
    component=NAME,
    name="main",
    default_path=_DEFAULTS / "main.txt",
    description=(
        "The contract for the generated CoNLL-U analysis code; appended to the component role in "
        "the system prompt. Parsing depends on its REPLY FORMAT (one ```python block)."
    ),
    variables={},
    legacy_override="code_generation.txt",
))

REPAIR_PROMPT = register(PromptSpec(
    component=NAME,
    name="repair",
    default_path=_DEFAULTS / "repair.txt",
    description="Appended (after a blank line) to the user message when the previous attempt failed.",
    variables={
        "code": "The previous attempt's code.",
        "result": (
            "What solve() returned on the data (JSON, truncated), or "
            "'(none: the code did not run to the end)' after a syntax error or an exception."
        ),
        "problems": "The problems found, one '- ...' line each.",
        "result_section": (
            "Optional alternative to {{result}}: 'ITS RESULT ON THE DATA:\\n<result>\\n' when there "
            "is a result, else nothing (the section is left out)."
        ),
    },
))
