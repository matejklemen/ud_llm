"""Core logic of visualization: results + the user's question -> saved figures.

    visualize(task, llm, ...)                     any LLMTask (what the runner uses)
    visualize_data(data, llm, query, output_dir)  just data (scripts, an API)

1. DESIGN (design.py): what to show, or that no figure would help.
2. CODE: the model implements the design as ``make_figures(data, output_dir)``,
   colouring categories with ``color_for(label)`` (palette.py).
3. RUN + CHECK (sandbox.py, checks.py); problems are fed back (the repair
   prompt), up to ``max_attempts`` times; the best attempt's files are kept.

Visualization is an optional extra: by default a step that never produces a
working figure returns a *skipped* figure set (with the reason) instead of
failing; ``fail_on_error=True`` raises :class:`VisualizationError` instead.
Independent of plans and executors.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Union

from llm_backends import LLMClient

from ..common import (
    CODE_BLOCK_RE,
    RunnerError,
    as_text,
    cap_examples,
    is_code_artifact,
    is_dataset_value,
    is_figure_set,
    value_shape,
)
from ..llm_step import LLMTask, OutputSpec, format_inputs, prompted_system
from ..prompting import LoadedPrompt, PromptSource
from ..schemas import PromptUsage
from . import design as design_stage
from .checks import check_figures
from .palette import PALETTE_FILE, read_palette, write_palette
from .prompts import CODE_PROMPT, DESIGN_PROMPT, REPAIR_PROMPT
from .sandbox import clear_figure_dir, run_plotting_code
from .schemas import FigureSet, VisualizationResult
from .spec import NAME

NO_VIZ_RE = re.compile(r"^\s*NO_VISUALIZATION\b\s*:?\s*(.*)$", re.IGNORECASE | re.DOTALL)
NOT_RETURNED = "(nothing: make_figures() did not run to the end)"

PromptArg = Union[PromptSource, LoadedPrompt, None]


class VisualizationError(RunnerError):
    """No figure could be produced (only with fail_on_error); ``attempts`` holds the log."""

    def __init__(self, message: str, attempts: List[Dict[str, Any]]) -> None:
        super().__init__(message)
        self.attempts = attempts


def plot_data(inputs: Dict[str, Any], max_examples: int = 3) -> Dict[str, Any]:
    """The inputs as handed to make_figures(): no treebank data, no code artifacts,
    no other figure sets, example lists capped (they are never plotted)."""
    kept = {
        k: v for k, v in inputs.items()
        if not is_dataset_value(v) and not is_code_artifact(v) and not is_figure_set(v)
    }
    return cap_examples(kept, k=max_examples)


def context_message(task: LLMTask, query: Optional[str], data: Dict[str, Any]) -> str:
    """The part of the user message shared by both stages."""
    shapes = "\n".join(f"- `{k}`: {as_text(value_shape(v), 1500)}" for k, v in data.items())
    return (
        f"USER QUESTION: {query or '(not available)'}\n\n"
        f"STEP: {task.title}\nWHAT THIS STEP MUST DO:\n{task.description}\n\n"
        f"INPUTS (these are the keys of `data`):\n{format_inputs(data, task.input_origins)}\n\n"
        f"DATA STRUCTURE (type sketch of each input):\n{shapes or '(no inputs)'}\n\n"
    )


def repair_values(source: str, returned: Any, problems: List[str]) -> Dict[str, Any]:
    """The values of every variable of the repair prompt."""
    return {
        "code": source,
        "returned": as_text(returned, 2000) if returned is not None else NOT_RETURNED,
        "problems": "\n".join(f"- {p}" for p in problems),
    }


def build_figure_set(
    step_id: str, rel_dir: str, figures: Sequence[Dict[str, Any]], source: Optional[str],
    design: Optional[Dict[str, Any]], *, attempts: int, skip_reason: Optional[str] = None,
    warnings: Sequence[str] = (),
) -> FigureSet:
    listed = [
        {"id": f"{step_id}_fig{i}", "path": os.path.join(rel_dir, f["file"]).replace(os.sep, "/"),
         "title": f["title"], "caption": f["caption"], "takeaway": f["takeaway"], "kind": f["kind"]}
        for i, f in enumerate(figures, 1)
    ]
    excluded: List[Dict[str, str]] = []
    for f in (design or {}).get("figures") or []:
        excluded += [e for e in f["excluded"] if e not in excluded]
    return FigureSet(
        figures=listed,
        excluded=excluded if listed else [],
        figure_dir=rel_dir.replace(os.sep, "/"),
        skipped=not listed,
        skip_reason=skip_reason if not listed else None,
        design=design,
        code=source,
        validation={"attempts": attempts, "warnings": list(warnings)},
    )


def _loaded(spec: Any, source: PromptArg) -> LoadedPrompt:
    return source if isinstance(source, LoadedPrompt) else spec.load(source)


def visualize(
    task: LLMTask,
    llm: LLMClient,
    *,
    query: Optional[str],
    output_dir: str,
    rel_dir: Optional[str] = None,
    palette_path: Optional[str] = None,
    role_prompt: str = "",
    design_prompt: PromptArg = None,
    code_prompt: PromptArg = None,
    repair_prompt: PromptArg = None,
    max_attempts: int = 3,
    max_design_attempts: int = 2,
    max_figures: int = 3,
    timeout_seconds: int = 120,
    python_executable: Optional[str] = None,
    fail_on_error: bool = False,
) -> VisualizationResult:
    """Design and draw figures for ``task``'s inputs into ``output_dir``.

    ``rel_dir``: how ``output_dir`` is written in the figure paths (default:
    ``output_dir`` itself; the runner passes it relative to the experiment
    directory). ``palette_path``: the shared colour file (default:
    palette.json next to ``output_dir``).
    """
    rel_dir = rel_dir if rel_dir is not None else output_dir
    palette_path = palette_path or os.path.join(os.path.dirname(os.path.normpath(output_dir)), PALETTE_FILE)
    os.makedirs(output_dir, exist_ok=True)
    step_id = task.step_id or NAME

    design_system, design_tpl = prompted_system(role_prompt, DESIGN_PROMPT, design_prompt)
    code_system, code_tpl = prompted_system(role_prompt, CODE_PROMPT, code_prompt)
    repair_tpl = _loaded(REPAIR_PROMPT, repair_prompt)
    prompts = [PromptUsage(**t.source()) for t in (design_tpl, code_tpl, repair_tpl)]

    data = plot_data(task.inputs)
    context = context_message(task, query, data)
    attempts: List[Dict[str, Any]] = []

    def finish(figures, source, design, **kw) -> VisualizationResult:
        fs = build_figure_set(step_id, rel_dir, figures, source, design, attempts=len(attempts), **kw)
        return VisualizationResult(figure_set=fs, attempts=attempts, prompts=prompts)

    # ---- Stage 1: design ---------------------------------------------------------
    design = design_stage.run_design(
        llm, design_system, context, max_figures=max_figures, max_attempts=max_design_attempts
    )
    attempts.append({"stage": "design", "design": design})
    if design is not None and design["no_visualization"]:
        print(f"\tvisualization: no figures by design ({design['no_visualization'][:200]})")
        clear_figure_dir(output_dir)
        return finish([], None, design, skip_reason=design["no_visualization"])
    if design is None:
        print("\tvisualization: no valid design; writing code from the data alone.")

    # ---- Stage 2: code, run, check, repair ---------------------------------------
    base_user = (
        context
        + f"FIGURE DESIGN (implement exactly):\n{design_stage.design_text(design, max_figures)}\n\n"
        + "Reply with one ```python block containing the complete module."
    )
    best: Optional[Dict[str, Any]] = None
    feedback = ""
    skip_reason: Optional[str] = None
    # Colours assigned before this step; every attempt starts from them, and only
    # the accepted attempt's assignments are kept (a rejected attempt that drew,
    # say, "invalid" must not reserve a colour for it).
    base_palette = read_palette(palette_path)
    for n in range(1, max_attempts + 1):
        print(f"\tAttempt {n}...")
        reply = llm.complete(code_system, base_user + feedback)
        blocks = CODE_BLOCK_RE.findall(reply)
        no_viz = NO_VIZ_RE.match(reply)
        if not blocks and no_viz:
            skip_reason = no_viz.group(1).strip() or "the model judged that no figure would help"
            attempts.append({"attempt": n, "skipped": skip_reason})
            break
        source = max((b.strip("\n") for b in blocks), key=len) if blocks else reply.strip()
        clear_figure_dir(output_dir)
        write_palette(palette_path, base_palette)
        returned, error = run_plotting_code(
            source, data, output_dir, timeout_seconds=timeout_seconds,
            python_executable=python_executable, palette_path=palette_path,
        )
        attempt_palette = read_palette(palette_path)
        if error:
            figures, hard, soft = [], ["make_figures() failed:\n" + error], []
        elif returned == []:
            skip_reason = "the plotting code returned no figures"
            figures, hard, soft = [], [], []
        else:
            figures, hard, soft = check_figures(returned, output_dir, max_figures, design)
        record = {"attempt": n, "source": source, "returned": returned, "hard_problems": hard, "soft_problems": soft}
        attempts.append(record)
        if figures and (best is None or (len(hard), len(soft)) < (len(best["hard_problems"]), len(best["soft_problems"]))):
            # Snapshot the files of this attempt: the next attempt clears the directory.
            snapshot = {}
            for f in figures:
                with open(os.path.join(output_dir, f["file"]), "rb") as fh:
                    snapshot[f["file"]] = fh.read()
            best = {**record, "figures": figures, "files": snapshot, "palette": attempt_palette}
        if returned == [] and not error:
            break
        if figures and not hard and not soft:
            break
        feedback = "\n\n" + REPAIR_PROMPT.render(repair_tpl.text, **repair_values(source, returned, hard + soft))

    write_palette(palette_path, best["palette"] if best is not None else base_palette)
    if best is None:
        last = attempts[-1] if attempts else {}
        reason = skip_reason or "; ".join(last.get("hard_problems") or []) or "no working plotting code"
        if fail_on_error and not skip_reason:
            raise VisualizationError(f"visualization step '{step_id}' produced no figure: {reason}", attempts)
        clear_figure_dir(output_dir)
        print(f"\tvisualization: no figures ({reason[:200]})")
        return finish([], None, design, skip_reason=reason)

    # Restore the best attempt's files (a later, worse attempt may have replaced them).
    clear_figure_dir(output_dir)
    for name, blob in best["files"].items():
        with open(os.path.join(output_dir, name), "wb") as fh:
            fh.write(blob)
    warnings = best["hard_problems"] + best["soft_problems"]
    if warnings:
        print(f"\tvisualization warnings: {warnings}")
    print(f"\tvisualization: saved {len(best['figures'])} figure(s) to '{output_dir}'.")
    return finish(best["figures"], best["source"], design, warnings=warnings)


def visualize_data(
    data: Dict[str, Any],
    llm: LLMClient,
    query: Optional[str],
    output_dir: str,
    **kwargs: Any,
) -> VisualizationResult:
    """Draw figures of ``data`` ({name: results}) that answer ``query``, saved in
    ``output_dir``. ``kwargs`` go to :func:`visualize` (prompts, max_figures, ...)."""
    task = LLMTask(
        component=NAME, title="Plot the results",
        description="Show what answers the user's question; leave out bookkeeping.",
        inputs=dict(data), outputs=[OutputSpec("figures", "figures")],
    )
    return visualize(task, llm, query=query, output_dir=output_dir, **kwargs)
