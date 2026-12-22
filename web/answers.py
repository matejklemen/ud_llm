"""Versions of an experiment's answer.

The first is written when the experiment runs. Others are written by the answer step
alone, with another prompt or for another profile, from the same results. Each is a
folder <experiment>/answers/<number>/; nothing the experiment produced is changed.

    prompt.json     what was asked for: {profile, prompt, model}
    version.json    the finished answer and what it was made with
    ...             the logs of answer_summarization
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import prompts

FOLDER = "answers"
REQUEST_FILE = "prompt.json"
VERSION_FILE = "version.json"


def _json(path: Path) -> Dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def request(folder: Path, profile: str, text: str, model: str) -> Path:
    """Prepare the folder of a new version. Leftovers of failed or cancelled ones are removed."""
    root = folder / FOLDER
    for old in root.glob("*"):
        if old.is_dir() and not (old / VERSION_FILE).is_file():
            shutil.rmtree(old, ignore_errors=True)
    numbers = [int(p.name) for p in root.glob("*") if p.name.isdigit()]
    target = root / str(max(numbers, default=1) + 1)  # the experiment's own answer is number 1
    target.mkdir(parents=True)
    (target / REQUEST_FILE).write_text(
        json.dumps({"profile": profile, "prompt": text, "model": model}, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def unfinished(folder: Path) -> Dict[str, Any]:
    """What was asked for in the attempt that failed: {profile, prompt, model}."""
    found = [p for p in (folder / FOLDER).glob("*") if p.is_dir() and not (p / VERSION_FILE).is_file()]
    return _json(found[0] / REQUEST_FILE) if found else {}


def write(folder: Path, target: Path) -> None:
    """Run the experiment's answer step alone (in the worker process: loads the agent)."""
    from components.answer_summarization import make_answer_summarization_runner
    from components.prompting import PromptText
    from llm_backends import MirascopeLLM
    from planning import ExecutionContext, Memory, default_registry, load_plan, read_query

    from .experiments import answer_step

    asked = _json(target / REQUEST_FILE)
    plan = load_plan(str(folder))
    step_id = answer_step(folder)
    step = next(s for s in _all_steps(plan) if s.id == step_id)
    inputs = json.loads((folder / f"input_{step_id}.json").read_text(encoding="utf-8"))
    run = make_answer_summarization_runner(
        MirascopeLLM(asked["model"]), prompt=PromptText(asked["prompt"], "web editor"),
        user_profile=asked["profile"], experiment_dir=str(target),
    )
    step.parameters.pop("user_profile", None)  # would take priority over the chosen profile
    memory = Memory(external={"query": read_query(str(folder))})
    outputs = run(step, inputs, ExecutionContext(memory, default_registry()))
    version = {**asked, "markdown": next(v for v in outputs.values() if isinstance(v, str) and v.strip()),
               "created": datetime.now().timestamp()}
    new = target / (VERSION_FILE + ".new")
    new.write_text(json.dumps(version, indent=2, ensure_ascii=False), encoding="utf-8")
    new.replace(target / VERSION_FILE)


def _all_steps(plan: Any) -> List[Any]:
    return [s for step in plan.steps for s in [step, *(_all_steps(step.subplan) if step.subplan else [])]]


def versions(folder: Path, first: Optional[Dict[str, Any]], profile: Optional[str], model: Optional[str]) -> List[Dict[str, Any]]:
    """All finished answers, oldest first. ``first``: the experiment's own ({step, markdown})."""
    if first is None:
        return []
    found = [{"number": 1, "markdown": first["markdown"], "profile": profile, "model": model,
              "prompt": _first_prompt(folder, first["step"])}]
    for path in sorted((p for p in (folder / FOLDER).glob("*") if p.name.isdigit()), key=lambda p: int(p.name)):
        version = _json(path / VERSION_FILE)
        if version:
            found.append({"number": int(path.name), **version})
    for version in found:
        version["profile_label"] = prompts.label(version["profile"]) if version["profile"] else None
    return found


def _first_prompt(folder: Path, step: str) -> Optional[str]:
    """The prompt of the experiment's own answer, if its log names a file that is still there."""
    used = _json(folder / f"answer_summarization_{step}.json").get("prompts") or [{}]
    try:
        return "\n\n".join(Path(f).read_text(encoding="utf-8").strip("\n") for f in used[0]["files"]) or None
    except (OSError, KeyError, TypeError, ValueError):
        return None
