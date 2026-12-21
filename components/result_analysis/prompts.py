"""The prompt of result_analysis: how to interpret the raw results.

It is appended to the component role in the system prompt; the user message
(the step, its inputs, the outputs to produce) is the shared one of
components/llm_step.py. The text is read from the first of:

  * a file passed in code: ``make_result_analysis_runner(..., prompt="my.txt")``
    (or a directory of .txt parts, or a list of paths);
  * SYSTEM_SETTINGS/result_analysis/main.txt (or a directory of parts main/);
  * SYSTEM_SETTINGS/result_analysis.txt (its old location, still read);
  * the shipped default, default_prompts/main.txt.

Placeholders are written {{name}}; this prompt has none, so all text, braces
included, is sent as written.
"""
from __future__ import annotations

from pathlib import Path

from ..prompting import PromptSpec, register
from .spec import NAME

MAIN_PROMPT = register(PromptSpec(
    component=NAME,
    name="main",
    default_path=Path(__file__).resolve().parent / "default_prompts" / "main.txt",
    description="How to interpret the raw results. Appended to the component role in the system prompt.",
    variables={},
    legacy_override="result_analysis.txt",
))
