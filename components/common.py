"""Helpers shared by component runners.

Nothing here knows about any single component; it only deals with the
PlanStep / inputs / ExecutionContext contract of the executor.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional

from .prompting import PromptSpec, register

if TYPE_CHECKING:  # type hints only; a runtime import would be circular
    from planning import ExecutionContext, PlanStep

# A runner takes (step, resolved_inputs, ctx) and returns {output_name: value}.
ComponentRunner = Callable[["PlanStep", Dict[str, Any], "ExecutionContext"], Dict[str, Any]]

# Input names under which a plan may hand a step the user's question.
QUERY_PARAMS = ("query", "user_query", "question")

_REPORT_HINTS = ("report", "log", "error", "exec", "trace", "diagnostic")


class RunnerError(RuntimeError):
    """A runner could not fulfil its contract (e.g. malformed model output)."""


def output_names(step: "PlanStep") -> List[str]:
    return [o.name for o in step.outputs]


def looks_reportish(output: Any) -> bool:
    """Whether a declared output looks like a report/log rather than the result."""
    blob = f"{getattr(output, 'type', '')} {getattr(output, 'name', '')}".lower()
    return any(k in blob for k in _REPORT_HINTS)


def route_outputs(step: "PlanStep", *, result: Any, report: Any = None) -> Dict[str, Any]:
    """Assign a computed ``result`` (and optional ``report``) onto declared outputs.

    Report-typed outputs (type/name mentioning report/log/error/exec) get
    ``report``; everything else gets ``result``. Every declared output is filled.
    """
    assigned: Dict[str, Any] = {}
    for o in step.outputs:
        assigned[o.name] = report if (report is not None and looks_reportish(o)) else result
    return assigned


def user_query(inputs: Dict[str, Any], ctx: "ExecutionContext") -> Optional[str]:
    """The user's question: from the step's inputs if bound, else the runtime 'query'."""
    for key in QUERY_PARAMS:
        if isinstance(inputs.get(key), str):
            return inputs[key]
    memory = getattr(ctx, "memory", None)
    try:
        q = memory.external("query") if memory is not None else None
    except KeyError:
        q = None
    return q if isinstance(q, str) else None


# The opening of every LLM component's system prompt (role, purpose, limitations).
ROLE_PROMPT = register(PromptSpec(
    component="shared",
    name="component_role",
    default_path=Path(__file__).resolve().parent / "default_prompts" / "component_role.txt",
    description="Opening of every component's system prompt (role, purpose, limitations).",
    variables={
        "component": "The component's name, e.g. 'operationalize'.",
        "purpose": "What the component is for (from its spec, or the planner's registry).",
        "limitations": "What it must not be asked to do.",
    },
    required=("component", "purpose", "limitations"),
    legacy_override="component_role.txt",
))


def role_prompt(step: "PlanStep", ctx: "ExecutionContext", fallback: Optional[Mapping[str, str]] = None) -> str:
    """The opening of every component's system prompt (the 'component_role' prompt),
    filled with the component's purpose and limitations: from the planner's
    registry if it has the component, else from ``fallback`` (a component SPEC)."""
    spec = (getattr(ctx, "registry", None) or {}).get(step.component)
    fallback = fallback or {}
    purpose = getattr(spec, "purpose", "") or fallback.get("purpose") or f"the '{step.component}' component"
    limits = getattr(spec, "limitations", "") or fallback.get("limitations") or "none stated"
    return ROLE_PROMPT.render(ROLE_PROMPT.load().text, component=step.component, purpose=purpose, limitations=limits)


def as_text(value: Any, limit: int = 20000) -> str:
    """Render a value for a prompt: JSON where possible, truncated if huge."""
    if isinstance(value, str):
        s = value
    else:
        try:
            s = json.dumps(value, ensure_ascii=False, default=str, indent=2)
        except Exception:
            s = repr(value)
    if len(s) > limit:
        s = s[:limit] + f"\n… [truncated, {len(s)} chars total]"
    return s


def is_dataset_value(value: Any) -> bool:
    """A treebank-selection / corpus value: data a step operates on."""
    if isinstance(value, dict):
        return "treebanks" in value or "treebank_data" in value
    if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
        return all("treebank_data" in x or "path" in x for x in value)
    return False


def is_code_artifact(value: Any) -> bool:
    """A code_generation artifact: {"language", "source", "entrypoint", ...}."""
    return isinstance(value, dict) and isinstance(value.get("source"), str)


# Fields that, if present on every example dict, identify its answer option.
# "answer" is what the code-generation contract asks for; the rest are fallbacks.
EXAMPLE_GROUP_KEYS = ("answer", "category", "label", "option", "value", "class", "group", "type")


def cap_examples(value: Any, k: int, _in_examples: bool = False) -> Any:
    """Return a copy of ``value`` keeping at most ``k`` examples per answer option.

    Only data under a key containing "example" is trimmed; statistics are left
    untouched. Handles dict-of-lists (one list per option, possibly nested per
    treebank) and flat lists of example dicts grouped by a category-like field.
    The original object (stored in memory) is not modified.
    """
    if isinstance(value, dict):
        return {
            key: cap_examples(v, k, _in_examples or (isinstance(key, str) and "example" in key.lower()))
            for key, v in value.items()
        }
    if isinstance(value, list):
        if not _in_examples:
            return [cap_examples(v, k) for v in value]
        if value and all(isinstance(x, dict) for x in value):
            group_key = next((g for g in EXAMPLE_GROUP_KEYS if all(g in x for x in value)), None)
            if group_key is None:
                return value[:k]
            kept: List[Any] = []
            seen: Dict[str, int] = {}
            for x in value:
                g = str(x[group_key])
                if seen.get(g, 0) < k:
                    seen[g] = seen.get(g, 0) + 1
                    kept.append(x)
            return kept
        if value and all(isinstance(x, (list, tuple)) for x in value):
            return [cap_examples(list(x), k, True) for x in value]
        return value[:k]
    return value


def is_figure_set(value: Any) -> bool:
    """A visualization result: {"figures": [...], "figure_dir": ..., ...}."""
    return isinstance(value, dict) and isinstance(value.get("figures"), list) and "figure_dir" in value


# A fenced Python block in a model reply (code_generation, visualization).
CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def value_shape(value: Any, depth: int = 0) -> Any:
    """A compact type sketch of a value (e.g. a code artifact's output_schema)."""
    if depth > 3:
        return "..."
    if isinstance(value, dict):
        items = list(value.items())
        shown = {str(k): value_shape(v, depth + 1) for k, v in items[:8]}
        if len(items) > 8:
            shown["..."] = f"{len(items) - 8} more keys"
        return shown
    if isinstance(value, list):
        return [value_shape(value[0], depth + 1)] if value else []
    return type(value).__name__


def write_json(experiment_dir: Optional[str], filename: str, obj: Any) -> Optional[str]:
    """Write a log file into the experiment directory (no-op without one)."""
    if not experiment_dir:
        return None
    path = os.path.join(experiment_dir, filename)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=4, ensure_ascii=False, default=str)
    return path


def announce_prompts(component: str, loaded: List[Any]) -> None:
    """Print where each prompt of a step was read from (LoadedPrompt objects)."""
    for p in loaded:
        print(f"\t{component}: {p.source_summary()}")
