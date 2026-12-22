"""The prompt of profile detection: the instructions of the decision.

  detect   what to decide and how (the options and their descriptions come from
           the profile set, profiles.py). No placeholders.

Read from the first of: an explicit source passed in code;
SYSTEM_SETTINGS/user_profiles/detect.txt (or a directory of parts detect/); the
shipped default, default_prompts/detect.txt.
"""
from __future__ import annotations

from pathlib import Path

from components.prompting import PromptSpec, register

DETECT_PROMPT = register(PromptSpec(
    component="user_profiles",
    name="detect",
    default_path=Path(__file__).resolve().parent / "default_prompts" / "detect.txt",
    description="Instructions for detecting the user profile from the query (the options come from the profile set).",
    variables={},
))
