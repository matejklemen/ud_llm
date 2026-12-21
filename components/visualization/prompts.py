"""The prompts of visualization.

  design  stage 1: deciding what the figures should show (appended to the
          component role in the system prompt). Parsing depends on its JSON reply format.
  code    stage 2: the contract for the plotting code (appended to the component
          role). Parsing depends on make_figures(data, output_dir), its return
          format and the ```python reply.
  repair  appended to the stage-2 user message after a failed attempt.

Each is read from the first of:
  * files passed in code: ``make_visualization_runner(..., design_prompt=...,
    code_prompt=..., repair_prompt=...)`` (a .txt path, a directory of parts, a list);
  * SYSTEM_SETTINGS/visualization/<name>.txt (or a directory of parts <name>/);
  * SYSTEM_SETTINGS/visualization_design.txt / visualization_code.txt (their old
    locations, still read);
  * the shipped default, default_prompts/<name>.txt.

The user messages (question, step, inputs, data structure, design) are built in
design.py and visualization.py. Placeholders are written {{name}}; all other
text, braces included, is sent as written.
"""
from __future__ import annotations

from pathlib import Path

from ..prompting import PromptSpec, register
from .spec import NAME

_DEFAULTS = Path(__file__).resolve().parent / "default_prompts"

DESIGN_PROMPT = register(PromptSpec(
    component=NAME,
    name="design",
    default_path=_DEFAULTS / "design.txt",
    description=(
        "Stage 1: deciding what the figures should show. Parsing depends on its JSON reply format."
    ),
    variables={},
    legacy_override="visualization_design.txt",
))

CODE_PROMPT = register(PromptSpec(
    component=NAME,
    name="code",
    default_path=_DEFAULTS / "code.txt",
    description=(
        "Stage 2: the contract for the plotting code. Parsing depends on make_figures(data, "
        "output_dir), its return format and the ```python reply."
    ),
    variables={},
    legacy_override="visualization_code.txt",
))

REPAIR_PROMPT = register(PromptSpec(
    component=NAME,
    name="repair",
    default_path=_DEFAULTS / "repair.txt",
    description="Appended (after a blank line) to the stage-2 user message when the previous attempt failed.",
    variables={
        "code": "The previous attempt's plotting code.",
        "returned": (
            "What make_figures() returned (JSON, truncated), or "
            "'(nothing: make_figures() did not run to the end)'."
        ),
        "problems": "The problems found, one '- ...' line each.",
    },
))
