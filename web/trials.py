"""Trying a prompt out: writing an experiment's answer again with it.

Only the answer step runs, on the results the experiment already has. The experiment
itself is never changed; its trials are kept in users/<user>/trials/<source>/<name>/:

    <number>/request.json   what was asked for: {key, prompt, profile, model}
    <number>/settings/      the prompts used: the user's own, and the one being tried
    <number>/result.json    the finished answer and what it was made with
    error.json, log.txt     of the last attempt
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from . import config, experiments, processes, prompts

REQUEST_FILE = "request.json"
RESULT_FILE = "result.json"
ERROR_FILE = "error.json"
LOG_FILE = "log.txt"


class InvalidTrial(ValueError):
    """The prompt cannot be tried out like this; the message says why."""


def start(experiment: Path, folder: Path, settings: Path, data: Dict[str, Any]) -> None:
    """``data``: {key, text, model, profile}; ``profile`` only counts for prompts that are
    not for one profile."""
    key = data.get("key")
    text = prompts.check(key, data.get("text"))
    if not key.startswith(f"{prompts.ANSWER}/"):
        raise InvalidTrial("Only prompts for the answer can be tried out.")
    if experiments.find_answer(experiment) is None:
        raise InvalidTrial("This experiment has no answer yet.")
    if data.get("model") not in [m["name"] for m in config.MODELS]:
        raise InvalidTrial(f"The model '{data.get('model')}' is not in the list of models.")
    profile = prompts.profile_of(key) or data.get("profile")
    if profile not in [p["name"] for p in prompts.profiles()]:
        raise InvalidTrial(f"There is no user profile '{profile}'.")

    with processes.lock:
        if processes.is_running(folder):
            raise InvalidTrial("An answer is already being written for this experiment.")
        for old in _numbered(folder):  # leftovers of failed or cancelled attempts
            if not (old / RESULT_FILE).is_file():
                shutil.rmtree(old, ignore_errors=True)
        (folder / ERROR_FILE).unlink(missing_ok=True)
        target = folder / str(max([int(p.name) for p in _numbered(folder)], default=0) + 1)
        target.mkdir(parents=True)
        prompts.apply_to(target / "settings", settings)
        prompts.write(target / "settings", key, text)
        request = {"key": key, "prompt": text, "profile": profile, "model": data["model"]}
        (target / REQUEST_FILE).write_text(json.dumps(request, indent=2, ensure_ascii=False), encoding="utf-8")
        processes.launch(folder, ["trial", str(experiment), str(target)], folder / LOG_FILE, target / "settings")


def write(experiment: Path, target: Path) -> None:
    """Run the answer step alone (in the worker process: loads the agent)."""
    from components.answer_summarization import make_answer_summarization_runner
    from llm_backends import MirascopeLLM
    from planning import ExecutionContext, Memory, default_registry, load_plan, read_query

    request = json.loads((target / REQUEST_FILE).read_text(encoding="utf-8"))
    step_id = experiments.find_answer(experiment)["step"]
    step = next(s for s in _all_steps(load_plan(str(experiment))) if s.id == step_id)
    step.parameters.pop("user_profile", None)  # would take priority over the chosen profile
    inputs = json.loads((experiment / f"input_{step_id}.json").read_text(encoding="utf-8"))
    run = make_answer_summarization_runner(
        MirascopeLLM(request["model"]), user_profile=request["profile"], experiment_dir=str(target))
    memory = Memory(external={"query": read_query(str(experiment))})
    outputs = run(step, inputs, ExecutionContext(memory, default_registry()))
    result = {**request, "markdown": next(v for v in outputs.values() if isinstance(v, str) and v.strip()),
              "created": datetime.now().timestamp()}
    new = target / (RESULT_FILE + ".new")
    new.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    new.replace(target / RESULT_FILE)


def _all_steps(plan: Any) -> List[Any]:
    return [s for step in plan.steps for s in [step, *(_all_steps(step.subplan) if step.subplan else [])]]


def _numbered(folder: Path) -> List[Path]:
    return sorted((p for p in folder.glob("*") if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))


def overview(experiment: Path, folder: Path) -> Dict[str, Any]:
    """The experiment's own answer (number 0), the finished trials, and what is happening."""
    own = experiments.overview(experiment)
    answers = []
    if own["answer"]:
        answers.append({"number": 0, "markdown": own["answer"]["markdown"], "profile_label": own["profile"], "model": own["model"]})
    for path in _numbered(folder):
        result = experiments.read_dict(path / RESULT_FILE)
        if result:
            answers.append({"number": int(path.name), **result, "profile_label": prompts.profile_label(result.get("profile"))})
    state = None
    if processes.is_running(folder):
        state = {"state": "writing", "seconds": processes.seconds(folder)}
    elif (folder / ERROR_FILE).is_file():
        state = {"state": "failed", "error": experiments.read_dict(folder / ERROR_FILE).get("error"),
                 "log": processes.read_log(folder / LOG_FILE)}
    return {"answers": answers, "run": state}
