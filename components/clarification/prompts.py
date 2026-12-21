"""The prompt of clarification: how to ask the user a question.

It is appended to the component role in the system prompt; the user message is
the shared one of components/llm_step.py and asks for two outputs: ``question``
and ``candidates`` (see clarification.py). The text is read from the first of:

  * a file passed in code: ``make_clarification_runner(..., prompt="my.txt")``
    (or a directory of .txt parts, or a list of paths);
  * SYSTEM_SETTINGS/clarification/main.txt (or a directory of parts main/);
  * SYSTEM_SETTINGS/clarification.txt (its old location, still read);
  * the shipped default, default_prompts/main.txt.

Placeholders are written {{name}}; this prompt has none, so all text is sent as written.
"""
from __future__ import annotations

from pathlib import Path

from ..prompting import PromptSpec, register
from .spec import NAME

MAIN_PROMPT = register(PromptSpec(
    component=NAME,
    name="main",
    default_path=Path(__file__).resolve().parent / "default_prompts" / "main.txt",
    description="How to ask the user a question. Appended to the component role in the system prompt.",
    variables={},
    legacy_override="clarification.txt",
))
