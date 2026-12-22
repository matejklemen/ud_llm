"""Whose data a request works with.

There is one user for now. To support several, change only ``current_user``
(e.g. return the name of whoever is logged in): every path is derived from it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from . import config


def current_user() -> str:
    return config.DEFAULT_USER


def experiments_dir(user: str) -> Path:
    return _folder(user, "experiments")


def settings_dir(user: str) -> Path:
    """The user's own prompts (see prompts.py)."""
    return _folder(user, "settings")


def trials_dir(user: str) -> Path:
    """Answers written to try out a prompt (see trials.py)."""
    return _folder(user, "trials")


def experiment_sources(user: str) -> Dict[str, Path]:
    """Where experiments are looked for: name used in URLs -> folder."""
    return {"mine": experiments_dir(user), "runs": Path(config.COMMAND_LINE_RUNS)}


def _folder(user: str, name: str) -> Path:
    path = Path(config.USERS_DIR) / user / name
    path.mkdir(parents=True, exist_ok=True)
    return path
