"""Does the work of the page that takes long, in a process of its own (see processes.py):

    python -m web.worker run <experiment>              plan and run an experiment
    python -m web.worker trial <experiment> <folder>   write its answer again (trials.py)

"run": the experiment's folder holds the question (user_query.txt) and the choices made on
the page (web_settings.json). An experiment that has a plan is not planned again, and
finished steps are not repeated, so starting it again continues where it stopped.
If something fails, the reason is saved in a file for the page to show.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import traceback
from pathlib import Path

from . import config, runs, trials
from .runs import PLAN_FILE, SETTINGS_FILE


def explain(error: Exception) -> str:
    """What went wrong, with what to do about it for the usual setup problems."""
    if isinstance(error, ModuleNotFoundError):
        return f"The Python package '{error.name}' is missing. Run: pip install -r requirements.txt"
    if type(error).__name__ == "MissingAPIKeyError":
        return "There is no API key for this model. Copy .env.example to .env, fill in the key, and try again."
    return f"{type(error).__name__}: {error}"


def load_keys() -> None:
    from dotenv import load_dotenv

    load_dotenv(config.PROJECT_DIR / ".env")


def work(folder: Path) -> None:
    from components.clarification import ClarificationRequested
    from planning import plan_experiment, run_experiment

    settings = json.loads((folder / SETTINGS_FILE).read_text(encoding="utf-8"))
    common = {
        "model": settings["model"],
        "allow_clarification": settings["allow_clarification"],
        "profile_detection": config.PROFILE_DETECTION,
    }
    if not (folder / PLAN_FILE).is_file():
        profile = settings["profile"]
        if profile == "auto":  # a profile left by a failed attempt would be used instead of detecting it
            (folder / "user_profile.json").unlink(missing_ok=True)
        plan_experiment(
            str(folder), icl_mode="manual", max_subplan_depth=0,
            user_profile=None if profile == "auto" else profile, **common,
        )
    try:
        run_experiment(str(folder), **common)  # uses the profile saved while planning
    except ClarificationRequested as question:
        # Not a failure: the question is in clarifications.json, where the page finds it
        # and puts the answer (runs.answer). The experiment is then started again.
        print(question)


def stop_with_the_server() -> None:
    """End this process when the server ends, however that happens, so that no forgotten
    experiment keeps calling a paid model. The server holds the other end of our standard
    input; reading from it returns only when the server is gone."""
    def watch() -> None:
        os.read(0, 1)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def main() -> int:
    stop_with_the_server()
    what, folder = sys.argv[1], Path(sys.argv[2])
    target = Path(sys.argv[3]) if what == "trial" else None
    error_file = target.parent / trials.ERROR_FILE if target else folder / runs.ERROR_FILE
    try:
        load_keys()
        if target:
            trials.write(folder, target)
        else:
            work(folder)
    except Exception as error:  # noqa: BLE001 -- whatever it is, the page has to show it
        traceback.print_exc()
        error_file.write_text(json.dumps({"error": explain(error)}, ensure_ascii=False), encoding="utf-8")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
