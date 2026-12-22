"""Plans one experiment, in a process of its own:  python -m web.planning_worker <folder>

web/runs.py starts it. The folder holds the question (user_query.txt) and the choices
made on the page (web_settings.json); the planner adds the plan. If planning fails,
the reason is saved in planning_error.json for the page to show.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from . import config
from .runs import ERROR_FILE, SETTINGS_FILE


def explain(error: Exception) -> str:
    """What went wrong, with what to do about it for the usual setup problems."""
    if isinstance(error, ModuleNotFoundError):
        return f"The Python package '{error.name}' is missing. Run: pip install -r requirements.txt"
    if type(error).__name__ == "MissingAPIKeyError":
        return "There is no API key for this model. Copy .env.example to .env, fill in the key, and try again."
    return f"{type(error).__name__}: {error}"


def plan(folder: Path) -> None:
    from dotenv import load_dotenv

    load_dotenv(config.PROJECT_DIR / ".env")
    from planning import plan_experiment

    settings = json.loads((folder / SETTINGS_FILE).read_text(encoding="utf-8"))
    profile = settings["profile"]
    if profile == "auto":  # a profile left by a failed attempt would be used instead of detecting it
        (folder / "user_profile.json").unlink(missing_ok=True)
    plan_experiment(
        str(folder),
        model=settings["model"],
        icl_mode="manual",
        max_subplan_depth=0,
        allow_clarification=settings["allow_clarification"],
        user_profile=None if profile == "auto" else profile,
        profile_detection=config.PROFILE_DETECTION,
    )


def main() -> int:
    folder = Path(sys.argv[1])
    try:
        plan(folder)
    except Exception as error:  # noqa: BLE001 -- whatever it is, the page has to show it
        traceback.print_exc()
        (folder / ERROR_FILE).write_text(json.dumps({"error": explain(error)}, ensure_ascii=False), encoding="utf-8")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
