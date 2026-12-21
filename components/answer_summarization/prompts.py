"""The prompts of answer_summarization.

  main     structure and rules of the final answer (appended to the component
           role in the system prompt), for the default user profile.
  profiles/<profile>
           the same, for another user profile (e.g. profiles/literal): used
           instead of ``main`` when the experiment's profile is <profile>. A
           profile without one uses ``main``. One exists for every profile in
           the profile set (user_profiles/), so new profiles appear here at once.
  figures  how to embed figures; appended after the main prompt only when the
           inputs contain figures from a visualization step.

Each is read from the first of:
  * files passed in code: ``make_answer_summarization_runner(..., prompt=...,
    figures_prompt=...)`` (a .txt path, a directory of parts, a list);
  * SYSTEM_SETTINGS/answer_summarization/<name>.txt (or a directory of parts <name>/);
  * SYSTEM_SETTINGS/answer_summarization.txt / answer_summarization_figures.txt
    (their old locations, still read);
  * the shipped default, default_prompts/<name>.txt (profiles/<profile>.txt).

The user message is the shared one of components/llm_step.py. Placeholders are
written {{name}}; these prompts have none, so all text is sent as written.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from ..prompting import PromptSpec, register, register_provider, registered_prompt
from .spec import NAME

_DEFAULTS = Path(__file__).resolve().parent / "default_prompts"

MAIN_PROMPT = register(PromptSpec(
    component=NAME,
    name="main",
    default_path=_DEFAULTS / "main.txt",
    description="Structure and rules of the final answer. Appended to the component role in the system prompt.",
    variables={},
    legacy_override="answer_summarization.txt",
))

FIGURES_PROMPT = register(PromptSpec(
    component=NAME,
    name="figures",
    default_path=_DEFAULTS / "figures.txt",
    description="How to embed figures; added after the main prompt only when figures exist.",
    variables={},
    legacy_override="answer_summarization_figures.txt",
))


def profile_prompt(profile: str) -> PromptSpec:
    """The answer prompt of a (non-default) user profile, registered on first use."""
    existing = registered_prompt(f"{NAME}/profiles/{profile}")
    if existing is not None:
        return existing
    return register(PromptSpec(
        component=NAME,
        name=f"profiles/{profile}",
        default_path=_DEFAULTS / "profiles" / f"{profile}.txt",
        description=f"The main prompt for the user profile '{profile}' (replaces 'main' for these users).",
        variables=dict(MAIN_PROMPT.variables),
        required=MAIN_PROMPT.required,
    ))


def main_prompt_for(profile: Optional[str]) -> Tuple[PromptSpec, List[str]]:
    """The main prompt to use for ``profile`` and any notes about the choice.
    The default profile (and no profile) use ``main``; another profile uses its
    own prompt, or ``main`` if it has none."""
    from user_profiles import load_profiles

    if profile is None or profile == load_profiles().default:
        return MAIN_PROMPT, []
    spec = profile_prompt(profile)
    if spec.is_available():
        return spec, []
    return MAIN_PROMPT, [f"the user profile '{profile}' has no answer prompt ({spec.default_path}); using 'main'"]


def _register_profile_prompts() -> None:
    from user_profiles import load_profiles

    profiles = load_profiles()
    for name in profiles.names():
        if name != profiles.default:
            profile_prompt(name)


register_provider(_register_profile_prompts)
