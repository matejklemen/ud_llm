"""The planner's prompt: rules for decomposing a query into a plan of components.

It is the planner's system message; the user message is the query (or, for a
sub-plan, the step to expand). The text is read, fresh for every planner call,
from the first of:

  * SYSTEM_SETTINGS/planner/main.txt (or a directory of .txt parts main/);
  * SYSTEM_SETTINGS/planner.txt (its old location, still read);
  * the shipped default, default_prompts/main.txt.

Placeholders are written {{name}}; all other text, braces included, is sent as written.
"""
from __future__ import annotations

from pathlib import Path

from components.prompting import PromptSpec, register

PLANNER_PROMPT = register(PromptSpec(
    component="planner",
    name="main",
    default_path=Path(__file__).resolve().parent / "default_prompts" / "main.txt",
    description="Experiment planner: rules for decomposing a query into a plan of components.",
    variables={
        "registry": "The component menu: each component's purpose, inputs, outputs and limitations.",
        "examples": "Worked example plans for other queries ('' when examples are off).",
        "feedback": "Problems with the previous attempt, to fix ('' on the first attempt).",
    },
    required=("registry", "examples", "feedback"),
    legacy_override="planner.txt",
))
