"""The prompts of the whole system, for the page's back room: reading, changing, resetting.

A prompt "<component>/<name>" is taken from the first of these that has it:

  1. the user's own version:   users/<user>/settings/<component>/<name>.txt
  2. its default:              what the agent itself would use (components/prompting.py),
                               i.e. SYSTEM_SETTINGS/ if it is there, else the shipped file

The page only ever writes the first, so removing it brings the default back. Which prompts
can be changed is set in config.EDITABLE_PROMPTS. ``apply_to`` hands them to an experiment.
"""
from __future__ import annotations

import json
import shutil
import warnings
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict, List, Optional

import system_settings

from . import config

MAX_PROMPT = 50_000
ANSWER = "answer_summarization"


class InvalidPrompt(ValueError):
    """The prompt cannot be used; the message says why."""


# ---- user profiles ----------------------------------------------------------------- #
def profile_set() -> Dict[str, Any]:
    """The user profiles, from the same files as user_profiles/profiles.py
    (which is not imported, as it loads the whole agent)."""
    own = system_settings.settings_dir() / "user_profiles.json"
    path = own if own.is_file() else config.PROJECT_DIR / "user_profiles" / "default_profiles.json"
    return json.loads(path.read_text(encoding="utf-8"))


def profiles() -> List[Dict[str, str]]:
    return [{"name": p["name"], "label": p["label"]} for p in profile_set()["profiles"]]


def profile_label(name: Optional[str]) -> Optional[str]:
    return next((p["label"] for p in profiles() if p["name"] == name), name)


def profile_of(key: str) -> Optional[str]:
    """The profile that an answer prompt is for; None if it is for all of them."""
    if key == f"{ANSWER}/main":
        return profile_set()["default"]
    start = f"{ANSWER}/profiles/"
    return key[len(start):] if key.startswith(start) else None


# ---- reading ------------------------------------------------------------------------- #
def _specs() -> Dict[str, Any]:
    """The agent's own catalogue of prompts. The first call loads the agent (some seconds)."""
    try:
        return {spec.key: spec for spec in system_settings.prompt_specs()}
    except ModuleNotFoundError as error:
        raise InvalidPrompt(f"The Python package '{error.name}' is missing. Run: pip install -r requirements.txt") from None


def _default(spec: Any) -> str:
    from components.prompting import PromptError

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return spec.load().text
        except PromptError as error:
            if profile_of(spec.key):  # a profile without a prompt of its own uses the main one
                return _default(_specs()[f"{ANSWER}/main"])
            return f"(This prompt cannot be read: {error})"


def is_editable(key: str) -> bool:
    return any(fnmatch(key, pattern) for pattern in config.EDITABLE_PROMPTS)


def _own_file(settings: Path, key: str) -> Path:
    return settings / f"{key}.txt"


def all_prompts(settings: Path) -> List[Dict[str, Any]]:
    result = []
    for key, spec in _specs().items():
        own, default = _own_file(settings, key), _default(spec)
        result.append({
            "key": key,
            "component": spec.component,
            "title": profile_label(profile_of(key)) or spec.name.replace("_", " "),
            "profile": profile_of(key),
            "description": spec.description,
            "variables": dict(spec.variables),
            "editable": is_editable(key),
            "changed": own.is_file(),
            "text": own.read_text(encoding="utf-8").strip("\n") if own.is_file() else default,
            "default": default,
        })
    return result


# ---- changing -------------------------------------------------------------------------- #
def check(key: Any, text: Any) -> str:
    """The text, cleaned up, if it can be used as the prompt ``key``."""
    spec = _specs().get(key) if isinstance(key, str) else None
    if spec is None:
        raise InvalidPrompt(f"There is no prompt '{key}'.")
    if not is_editable(key):
        raise InvalidPrompt("This prompt cannot be changed here.")
    text = text.replace("\r\n", "\n").strip() if isinstance(text, str) else ""
    if not text:
        raise InvalidPrompt("The prompt is empty.")
    if len(text) > MAX_PROMPT:
        raise InvalidPrompt(f"The prompt is too long: at most {MAX_PROMPT} characters are possible.")
    problems = spec.check(text)
    if problems:
        raise InvalidPrompt(" ".join(problems))
    return text


def save(settings: Path, key: Any, text: Any) -> None:
    """Use ``text`` for new experiments. Saving the default is the same as resetting."""
    text = check(key, text)
    if text == _default(_specs()[key]).strip():
        return reset(settings, key)
    write(settings, key, text)


def write(settings: Path, key: str, text: str) -> None:
    file = _own_file(settings, key)
    file.parent.mkdir(parents=True, exist_ok=True)
    new = file.with_name(file.name + ".new")
    new.write_text(text + "\n", encoding="utf-8")
    new.replace(file)  # at once, so that it is never half-written


def reset(settings: Path, key: Any = None) -> None:
    """Back to the default: one prompt, or all of them (``key`` None)."""
    if key is not None and key not in _specs():
        raise InvalidPrompt(f"There is no prompt '{key}'.")
    for k in _specs() if key is None else [key]:
        _own_file(settings, k).unlink(missing_ok=True)


def apply_to(target: Path, settings: Path) -> None:
    """Make ``target`` a settings folder for the agent: the project's settings with the user's
    own prompts on top. An experiment gets its own, so later changes do not affect it."""
    project = system_settings.settings_dir()
    if project.is_dir():
        shutil.copytree(project, target)
    target.mkdir(parents=True, exist_ok=True)
    for file in settings.rglob("*.txt"):
        place = target / file.relative_to(settings)
        shutil.rmtree(place.with_suffix(""), ignore_errors=True)  # a folder of parts would clash with the file
        place.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, place)
