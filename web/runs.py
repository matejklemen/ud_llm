"""Creating experiments, starting and continuing them, and answering their questions.

An experiment is planned and run by a worker process (processes.py). Its state is not
stored but worked out from the process and the files (``state``).
"""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config, processes, prompts

SETTINGS_FILE = "web_settings.json"
SETTINGS_FOLDER = "settings"  # the prompts this experiment uses, if not the agent's own
PLAN_FILE = "experiment_plan.json"
ERROR_FILE = "run_error.json"
LOG_FILE = "run_log.txt"
QUESTIONS_FILE = "clarifications.json"  # see components/clarification/store.py
MAX_QUERY = 2000


class InvalidRequest(ValueError):
    """The user asked for something that cannot be done; the message says why."""


# ---- the choices on the page ------------------------------------------------------ #
def options() -> Dict[str, Any]:
    """What can be chosen for a new experiment, and what is preselected."""
    profiles = prompts.profiles()
    names = [p["name"] for p in profiles]
    return {
        "models": config.MODELS,
        "examples": config.EXAMPLE_QUESTIONS,
        "profiles": [*profiles, {"name": "auto", "label": "Detect from the question"}],
        "defaults": {
            "model": config.MODELS[0]["name"],
            "profile": config.DEFAULT_PROFILE if config.DEFAULT_PROFILE in [*names, "auto"] else names[0],
            "clarification": config.DEFAULT_CLARIFICATION,
        },
    }


# ---- new experiments ---------------------------------------------------------------- #
def create(root: Path, settings: Path, query: Any, model: Any, profile: Any, clarification: Any) -> Path:
    """Make the folder of a new experiment in ``root`` and start it. ``settings``: the user's."""
    query = query.strip() if isinstance(query, str) else ""
    if not query:
        raise InvalidRequest("Write a question first.")
    if len(query) > MAX_QUERY:
        raise InvalidRequest(f"The question is too long: {len(query)} characters, at most {MAX_QUERY} are possible.")
    if model not in [m["name"] for m in config.MODELS]:
        raise InvalidRequest(f"The model '{model}' is not in the list of models.")
    if profile not in [p["name"] for p in options()["profiles"]]:
        raise InvalidRequest(f"There is no user profile '{profile}'.")
    if not isinstance(clarification, bool):
        raise InvalidRequest("'clarification' must be true or false.")
    folder = new_folder(root, query)
    (folder / "user_query.txt").write_text(query, encoding="utf-8")
    choices = {"model": model, "profile": profile, "allow_clarification": clarification}
    (folder / SETTINGS_FILE).write_text(json.dumps(choices, indent=4), encoding="utf-8")
    prompts.apply_to(folder / SETTINGS_FOLDER, settings)
    start(folder)
    return folder


def new_folder(root: Path, query: str) -> Path:
    """<date>_<time>_<start of the question>, e.g. 2026-12-22_10-05-31_which-word-order."""
    plain = unicodedata.normalize("NFKD", query).encode("ascii", "ignore").decode().lower()
    words = re.sub(r"[^a-z0-9]+", "-", plain)[:40].strip("-")
    return _free_folder(root, "_".join(filter(None, [datetime.now().strftime("%Y-%m-%d_%H-%M-%S"), words])))


def _free_folder(root: Path, base: str) -> Path:
    """Make the folder ``base``, or ``base``_2, _3, ... if there is one already."""
    number = 1
    while True:
        folder = root / (base if number == 1 else f"{base}_{number}")
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            number += 1


# ---- planning and running ------------------------------------------------------------------ #
def start(folder: Path) -> None:
    """Plan and run an experiment, or continue it after a failure or cancellation."""
    if not (folder / SETTINGS_FILE).is_file():
        raise InvalidRequest("This experiment was not made on this page, so it cannot be run here.")
    with processes.lock:
        if processes.is_running(folder):
            raise InvalidRequest("This experiment is already running.")
        _clean_up(folder)
        processes.launch(folder, ["run", str(folder)], folder / LOG_FILE, folder / SETTINGS_FOLDER)


def _clean_up(folder: Path) -> None:
    """Remove what an earlier attempt left behind that would make this one fail as well."""
    (folder / ERROR_FILE).unlink(missing_ok=True)
    for file in [folder / PLAN_FILE, *folder.glob("input_*.json"), *folder.glob("result_*.json")]:
        if file.is_file() and _json(file) is None:  # half-written when the process was stopped
            file.unlink()
    if _json(folder / "plan_issues.json"):  # the executor refuses such a plan: make a new one
        (folder / PLAN_FILE).unlink(missing_ok=True)


def pending_question(folder: Path) -> Optional[Dict[str, Any]]:
    """The question that the experiment waits for: {step, question, candidates}, or None."""
    for step, entry in (_json(folder / QUESTIONS_FILE) or {}).items():
        if entry.get("answer") is None:
            return {"step": step, "question": entry.get("question"), "candidates": entry.get("candidates") or []}
    return None


def answer(folder: Path, step: Any, text: Any) -> None:
    """Record the user's answer to the question of ``step`` and continue the experiment.
    ``text`` None: the user leaves it to the agent, which takes its most plausible candidate."""
    question = pending_question(folder)
    if question is None or question["step"] != step:
        raise InvalidRequest("This question has been answered already.")
    if text is None:
        if not question["candidates"]:
            raise InvalidRequest("There is nothing to choose from here, so please write an answer.")
        given = {"answer": question["candidates"][0], "answered_by": "assumption"}
    elif isinstance(text, str) and 0 < len(text.strip()) <= MAX_QUERY:
        given = {"answer": text.strip(), "answered_by": "user"}
    else:
        raise InvalidRequest(f"Write an answer first (at most {MAX_QUERY} characters).")
    questions = _json(folder / QUESTIONS_FILE)
    questions[step].update(given)
    new = folder / (QUESTIONS_FILE + ".new")
    new.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    new.replace(folder / QUESTIONS_FILE)  # at once, so that it is never half-written
    start(folder)


def state(folder: Path, has_plan: bool, finished: bool) -> Optional[Dict[str, Any]]:
    """What is happening to an experiment made on the page: 'planning', 'running', 'waiting'
    (for the user's answer), 'failed' or 'stopped' (cancelled, or the server was closed).
    None when it is finished, and for experiments not made on the page."""
    if not (folder / SETTINGS_FILE).is_file():
        return None
    if processes.is_running(folder):
        return {"state": "running" if has_plan else "planning", "seconds": processes.seconds(folder)}
    if finished:
        return None
    log = processes.read_log(folder / LOG_FILE)
    error = _json(folder / ERROR_FILE)
    if error:
        return {"state": "failed", "error": error.get("error"), "log": log}
    question = pending_question(folder)
    if question:
        return {"state": "waiting", **question}
    return {"state": "stopped", "log": log}


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
