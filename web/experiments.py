"""Reading experiment folders (see planning/experiment.py for what they contain).

Everything here only reads files, and does not import the agent, so viewing
works without its dependencies or an API key. Files that are missing or broken
(old, unfinished or failed runs) lead to missing parts, never to an error.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from . import runs

ANSWER = "answer_summarization"
DATASETS = "dataset_selection"
FIGURE_TYPES = {".png", ".jpg", ".jpeg", ".svg", ".webp"}


class NotFound(LookupError):
    """There is no such experiment, step or figure."""


# ---- files --------------------------------------------------------------------- #
def read_json(path: Path) -> Any:
    """The file's content, or None if it is missing or not valid JSON. NaN and
    Infinity, which browsers cannot parse, are returned as text."""
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=str)
    except (OSError, ValueError):
        return None


def read_dict(path: Path) -> Dict[str, Any]:
    value = read_json(path)
    return value if isinstance(value, dict) else {}


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


# ---- finding experiments --------------------------------------------------------- #
def is_experiment(folder: Path) -> bool:
    return folder.is_dir() and any((folder / f).is_file() for f in ("user_query.txt", "experiment_plan.json"))


def find_experiment(sources: Dict[str, Path], source: str, name: str) -> Path:
    if source in sources and name not in ("", ".", "..") and not set(name) & set("/\\\0"):
        folder = sources[source] / name
        if is_experiment(folder):
            return folder
    raise NotFound(f"There is no experiment '{name}'.")


def list_experiments(sources: Dict[str, Path]) -> List[Dict[str, Any]]:
    """A summary of every experiment, newest first."""
    found = [
        {"source": source, **summary(folder)}
        for source, root in sources.items() if root.is_dir()
        for folder in root.iterdir() if is_experiment(folder)
    ]
    return sorted(found, key=lambda e: e["updated"], reverse=True)


# ---- plans ------------------------------------------------------------------------- #
def dicts(value: Any) -> List[Dict[str, Any]]:
    return [x for x in value if isinstance(x, dict)] if isinstance(value, list) else []


def ordered_steps(plan: Any) -> List[Dict[str, Any]]:
    """One plan's steps in the order the executor runs them."""
    # The same algorithm as planning/validation.py, topological_order.
    steps = [s for s in dicts(plan.get("steps")) if s.get("id")] if isinstance(plan, dict) else []
    ids = {s["id"] for s in steps}
    missing = {s["id"]: set(s.get("depends_on") or []) & ids for s in steps}
    queue, order = [s for s in steps if not missing[s["id"]]], []
    while queue:
        step = queue.pop(0)
        order.append(step)
        for other in steps:
            if step["id"] in missing[other["id"]]:
                missing[other["id"]].discard(step["id"])
                if not missing[other["id"]]:
                    queue.append(other)
    return order if len(order) == len(steps) else steps  # a cycle cannot run, but can be shown


def walk_steps(plan: Any, depth: int = 0) -> Iterator[Tuple[Dict[str, Any], int]]:
    """(step, depth) for every step; a sub-plan's steps follow the step they expand."""
    for step in ordered_steps(plan):
        yield step, depth
        yield from walk_steps(step.get("subplan"), depth + 1)


def step_status(folder: Path, step: Dict[str, Any], run: Optional[Dict[str, Any]] = None) -> str:
    """'done', 'running', 'failed', 'waiting' (for the user's answer), 'unfinished'
    (started, no result) or 'not run'. ``run``: the experiment's ``run_state``."""
    if step.get("subplan"):
        parts = {step_status(folder, s, run) for s in ordered_steps(step["subplan"])}
        if len(parts) == 1:
            return parts.pop()
        return next((s for s in ("running", "failed", "waiting") if s in parts), "unfinished")
    if (folder / f"result_{step['id']}.json").is_file():
        return "done"
    question = read_dict(folder / runs.QUESTIONS_FILE).get(step["id"])
    if isinstance(question, dict) and question.get("answer") is None:
        return "waiting"
    if not (folder / f"input_{step['id']}.json").is_file():
        return "not run"
    return {"running": "running", "failed": "failed"}.get((run or {}).get("state"), "unfinished")


def run_state(folder: Path, plan: Any) -> Optional[Dict[str, Any]]:
    """Whether the experiment is being planned or run, or why not (see runs.state)."""
    steps = ordered_steps(plan)
    return runs.state(folder, bool(steps), bool(steps) and all(step_status(folder, s) == "done" for s in steps))


# ---- what the API returns ------------------------------------------------------------ #
def summary(folder: Path) -> Dict[str, Any]:
    plan = read_dict(folder / "experiment_plan.json")
    run = run_state(folder, plan)
    steps = [
        {"id": s["id"], "title": s.get("title") or s["id"], "component": s.get("component") or "",
         "depends_on": s.get("depends_on") or [], "status": step_status(folder, s, run)}
        for s in ordered_steps(plan)
    ]
    statuses = [s["status"] for s in steps]
    files = [folder / "user_query.txt", folder / "experiment_plan.json", *folder.glob("result_*.json")]
    return {
        "name": folder.name,
        "query": read_text(folder / "user_query.txt") or str(plan.get("query") or folder.name),
        "steps": steps,  # enough to draw a small picture of the plan
        "steps_done": statuses.count("done"),
        "steps_total": len(statuses),
        "run": run,
        "updated": max(f.stat().st_mtime for f in files if f.is_file()),
    }


def overview(folder: Path) -> Dict[str, Any]:
    """The question, the answer, the plan and the essentials."""
    plan = read_dict(folder / "experiment_plan.json")
    profile = read_dict(folder / "user_profile.json")
    essentials = summary(folder)
    settings = read_dict(folder / runs.SETTINGS_FILE)
    # Of a copied command-line run, it is not known which model it was made with.
    model = None if settings.get("copy_of") else settings.get("model")
    return {
        **essentials,
        "answer": find_answer(folder),
        "treebanks": find_treebanks(folder, plan),
        "profile": profile.get("label") or profile.get("profile"),
        "profile_detected": profile.get("method") in ("decisions_api", "llm"),
        "model": model,
        "plan": {
            "steps": [
                {
                    "id": s["id"],
                    "title": s.get("title") or s["id"],
                    "component": s.get("component") or "",
                    "depends_on": s.get("depends_on") or [],
                    "depth": depth,
                    "status": step_status(folder, s, essentials["run"]),
                }
                for s, depth in walk_steps(plan)
            ],
            **{k: plan.get(k) for k in ("interpretation", "assumptions", "open_questions", "expected_deliverable")},
            "issues": read_json(folder / "plan_issues.json") or [],
        },
    }


def find_answer(folder: Path) -> Optional[Dict[str, str]]:
    """The Markdown of the last finished answer step, and which step wrote it."""
    plan = read_dict(folder / "experiment_plan.json")
    for step, _ in reversed(list(walk_steps(plan))):
        if step.get("component") == ANSWER:
            result = read_dict(folder / f"result_{step['id']}.json")
            text = next((v for v in result.values() if isinstance(v, str) and v.strip()), None)
            if text:
                return {"step": step["id"], "markdown": text}
    return None


def find_treebanks(folder: Path, plan: Any) -> List[str]:
    found: List[str] = []
    for step, _ in walk_steps(plan):
        if step.get("component") == DATASETS:
            for value in read_dict(folder / f"result_{step['id']}.json").values():
                names = value.get("treebanks") if isinstance(value, dict) else None
                found += [str(n) for n in names or [] if str(n) not in found]
    return found


def step_details(folder: Path, step_id: str) -> Dict[str, Any]:
    """One step: what it was asked, what it received, what it produced, and its logs."""
    plan = read_dict(folder / "experiment_plan.json")
    steps = [s for s, _ in walk_steps(plan)]
    step = next((s for s in steps if s["id"] == step_id), None)
    if step is None:
        raise NotFound(f"There is no step '{step_id}'.")
    producer = {o.get("name"): s for s in steps if not s.get("subplan") for o in dicts(s.get("outputs"))}
    known = {b["param"]: b.get("value") for b in dicts(step.get("inputs")) if b.get("source") == "const" and b.get("param")}
    inputs = {**known, **read_dict(folder / f"input_{step_id}.json")}
    result = read_dict(folder / f"result_{step_id}.json")
    return {
        "id": step_id,
        "component": step.get("component") or "",
        "description": step.get("description") or "",
        "rationale": step.get("rationale"),
        "parameters": step.get("parameters") or {},
        "status": step_status(folder, step, run_state(folder, plan)),
        "inputs": [
            {
                "name": b.get("param"),
                "from_step": (producer.get(b.get("variable")) or {}).get("title"),
                "from_component": (producer.get(b.get("variable")) or {}).get("component"),
                "source": b.get("source"),
                "available": b.get("param") in inputs,  # False until the step that makes it has run
                "value": inputs.get(b.get("param")),
            }
            for b in dicts(step.get("inputs"))
        ],
        "outputs": [
            {"name": o.get("name"), "type": o.get("type"), "description": o.get("description"),
             "available": o.get("name") in result, "value": result.get(o.get("name"))}
            for o in dicts(step.get("outputs"))
        ],
        "clarification": read_dict(folder / runs.QUESTIONS_FILE).get(step_id),
        **step_logs(folder, step),
    }


def step_logs(folder: Path, step: Dict[str, Any]) -> Dict[str, Any]:
    """The component's log files: model attempts, in-context examples, the rest.
    Which of them exist depends on the component and on the agent's version."""
    step_id, component = step["id"], step.get("component")
    log = read_dict(folder / f"{component}_{step_id}.json")
    attempts = log.pop("attempts", None)
    for name in (f"codegen_attempts_{step_id}.json", f"viz_attempts_{step_id}.json"):
        attempts = read_json(folder / name) or attempts
    return {
        "attempts": dicts(attempts),
        "examples": dicts(read_json(folder / f"icl_{step_id}.json")),
        "log": log,
    }


def figure_file(folder: Path, relative: str) -> Path:
    """An image inside the experiment folder; nothing else is served."""
    root = folder.resolve()
    path = (root / relative).resolve()
    if path.is_relative_to(root) and path.suffix.lower() in FIGURE_TYPES and path.is_file():
        return path
    raise NotFound(f"There is no figure '{relative}'.")
