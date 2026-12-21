"""One experiment = one directory: plan the question in it, then run the plan.

    <experiment_dir>/user_query.txt       the question (written by the caller)
    <experiment_dir>/experiment_plan.json the plan          (plan_experiment)
    <experiment_dir>/plan_issues.json     remaining validation issues
    <experiment_dir>/icl_examples.json    the examples the planner saw
    <experiment_dir>/...                  step inputs/results and component logs (run_experiment)
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

from component_runners import build_runners
from components.prompting import PromptSource
from llm_backends import MirascopeLLM
from user_profiles import (
    DECISIONS_MODEL,
    DecisionsAPIDecider,
    LLMDecider,
    ProfileDetection,
    default_detection,
    detect_profile,
    given_profile,
    load_experiment_profile,
    load_profiles,
    save_experiment_profile,
)

from .default_examples import default_examples
from .examples import RetrievalExampleProvider, StaticExampleProvider, load_examples_from_runs
from .executor import Memory, PlanExecutor
from .plan import ExperimentPlan
from .planner import ExperimentPlanner
from .registry import default_registry, registry_without_clarification

QUERY_FILE = "user_query.txt"
PLAN_FILE = "experiment_plan.json"
PLAN_ISSUES_FILE = "plan_issues.json"


def read_query(experiment_dir: str) -> str:
    with open(os.path.join(experiment_dir, QUERY_FILE), "r", encoding="utf-8") as fh:
        return fh.read().strip()


def load_plan(experiment_dir: str) -> Optional[ExperimentPlan]:
    """The experiment's saved plan, or None if it has none."""
    plan_path = os.path.join(experiment_dir, PLAN_FILE)
    if not os.path.exists(plan_path):
        return None
    with open(plan_path, "r", encoding="utf-8") as fh:
        return ExperimentPlan.model_validate(json.load(fh))


PROFILE_DETECTION_MODES = ("decisions", "llm", "off")


def decide_user_profile(
    experiment_dir: str,
    *,
    model: str,
    detection: str = "decisions",
    user_profile: Optional[str] = None,
    decisions_model: str = DECISIONS_MODEL,
    redo: bool = False,
) -> ProfileDetection:
    """The user profile of an experiment, saved as ``user_profile.json``.

    ``user_profile``: a profile name to use without detecting (replaces a saved one).
    Otherwise a saved profile is reused (unless ``redo``), or it is detected from the
    query with ``detection``:
      "decisions"  OpenAI's Decisions API (``decisions_model``), falling back to ``model``;
      "llm"        ``model`` (any mirascope model id) only;
      "off"        no detection: the default profile.
    If every detector fails, the default profile is used; the reasons are in the file.
    """
    if detection not in PROFILE_DETECTION_MODES:
        raise ValueError(f"Unknown profile detection {detection!r}; expected one of {PROFILE_DETECTION_MODES}.")
    profiles = load_profiles()
    if user_profile is not None:
        result = given_profile(user_profile, profiles)
    else:
        saved = load_experiment_profile(experiment_dir)
        if saved is not None and not redo:
            return saved
        if detection == "off":
            result = default_detection(profiles, notes=["profile detection is off"])
        else:
            deciders = [LLMDecider(MirascopeLLM(model))]
            if detection == "decisions":
                deciders.insert(0, DecisionsAPIDecider(decisions_model))
            result = detect_profile(read_query(experiment_dir), deciders, profiles=profiles)
    save_experiment_profile(experiment_dir, result)
    print(f"Using {result.summary()}.")
    for note in result.notes:
        print(f"  - {note}")
    return result


def plan_experiment(
    experiment_dir: str,
    *,
    model: str,
    icl_mode: str = "manual",
    max_subplan_depth: int = 0,
    runs_root: Optional[str] = None,
    format_mode: Optional[str] = None,
    allow_clarification: bool = True,
    planner_prompt: Optional[PromptSource] = None,
    user_profile: Optional[str] = None,
    profile_detection: str = "decisions",
    **model_params: Any,
) -> tuple[ExperimentPlan, list[str]]:
    """Plan the question in ``<experiment_dir>/user_query.txt`` and save the plan
    (experiment_plan.json), its validation issues (plan_issues.json) and the
    in-context examples the planner saw (icl_examples.json).

    ``icl_mode``: "none" | "manual" | "rag". For "rag", the example pool is the
    hand-written examples plus reviewed runs in ``runs_root`` (default: the parent
    of ``experiment_dir``); mark a run as reviewed by creating an empty
    `icl_approved` file in its directory.

    ``model`` is any mirascope model id (see llm_backends), ``format_mode`` the
    planner's structured-output mode (None: chosen per model), and
    ``model_params`` mirascope call params (temperature, max_tokens, ...).

    ``allow_clarification``: True (default) offers the planner the `clarification`
    component (to be used sparingly, as its description says); False leaves it off
    the menu, so the plan resolves every ambiguity by stating an assumption.

    ``planner_prompt``: the planner's prompt for this run only -- a .txt file, a
    directory of parts, or ``PromptText(...)``; None (default) uses the saved one.

    ``user_profile`` / ``profile_detection``: the user profile is decided first and
    saved as user_profile.json -- see :func:`decide_user_profile`. The plan does not
    depend on it; components that adapt to it read it when the plan runs.
    """
    query = read_query(experiment_dir)
    decide_user_profile(experiment_dir, model=model, detection=profile_detection, user_profile=user_profile)
    if icl_mode == "manual":
        example_provider = StaticExampleProvider(default_examples())
    elif icl_mode == "rag":
        pool = default_examples() + load_examples_from_runs(
            runs_root or os.path.dirname(os.path.abspath(experiment_dir)), require_marker="icl_approved"
        )
        example_provider = RetrievalExampleProvider(pool, k=2)  # embed=OpenAIEmbedder() for dense retrieval
    elif icl_mode == "none":
        example_provider = None
    else:
        raise ValueError(f"Unknown icl_mode {icl_mode!r}; expected 'none', 'manual' or 'rag'.")

    registry = default_registry() if allow_clarification else registry_without_clarification(default_registry())
    planner = ExperimentPlanner(
        model=model, registry=registry, max_subplan_depth=max_subplan_depth, example_provider=example_provider,
        format_mode=format_mode, prompt=planner_prompt, **model_params,
    )
    if not allow_clarification:
        print("Clarification is turned off: the planner is not offered the `clarification` component.")
    print(f"Planning with '{planner.model}' (format mode '{planner.format_mode}'): {query}", flush=True)
    plan, issues = planner.plan(query)
    with open(os.path.join(experiment_dir, "icl_examples.json"), "w", encoding="utf-8") as _f:
        json.dump(planner.examples_log, fp=_f, indent=4, ensure_ascii=False)
    with open(os.path.join(experiment_dir, PLAN_ISSUES_FILE), "w", encoding="utf-8") as _f:
        json.dump(issues, fp=_f, indent=4, ensure_ascii=False)
    with open(os.path.join(experiment_dir, PLAN_FILE), "w", encoding="utf-8") as _f:
        json.dump(json.loads(plan.model_dump_json()), fp=_f, indent=4, ensure_ascii=False)
    if issues:
        print("ISSUES FOUND WITH THE PRODUCED PLAN:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("Successfully built an experiment plan!")
    print(f"Saved experiment plan to '{os.path.join(experiment_dir, PLAN_FILE)}'.", flush=True)
    return plan, issues


def run_experiment(
    experiment_dir: str,
    *,
    model: str,
    stop_after: Optional[int] = None,
    runner_kwargs: Optional[dict[str, Any]] = None,
    allow_clarification: bool = True,
    clarification_answers: Optional[dict[str, Any]] = None,
    user_profile: Optional[str] = None,
    profile_detection: str = "decisions",
) -> Memory:
    """Run the saved plan of an experiment. Steps whose ``result_<step>.json``
    exists are loaded from it instead of being run again.

    ``model`` (any mirascope model id, see llm_backends) is used by every LLM
    component (``runner_kwargs["code_llm"]`` may set a separate client for code
    generation and visualization).

    Clarification: with ``allow_clarification`` (default), a clarification step
    pauses the run by raising :class:`ClarificationRequested` (its message says how
    to answer), unless ``runner_kwargs["clarification_handler"]`` answers at once
    (e.g. ``ask_in_console``). Answer and resume by running again with
    ``clarification_answers={step_id: answer or candidate number}`` -- finished
    steps are not repeated. With ``allow_clarification=False`` nothing is asked:
    clarification steps continue with the most plausible interpretation, marked as
    an assumption. Questions and answers are kept in ``clarifications.json``.

    User profile: the one saved when planning is used (``user_profile`` replaces
    it; if none was saved, it is detected now with ``profile_detection``) and is
    passed to the components that adapt to it (answer_summarization).
    """
    plan = load_plan(experiment_dir)
    if plan is None:
        raise FileNotFoundError(f"No {PLAN_FILE} in '{experiment_dir}'. Plan the experiment first.")
    runner_kwargs = dict(runner_kwargs or {})
    if "llm" in runner_kwargs:
        raise ValueError("Pass the model as `model`, not as runner_kwargs['llm'].")
    runner_kwargs.setdefault("allow_clarification", allow_clarification)
    if clarification_answers:
        runner_kwargs["clarification_answers"] = {**runner_kwargs.get("clarification_answers", {}), **clarification_answers}
    profile = decide_user_profile(experiment_dir, model=model, detection=profile_detection, user_profile=user_profile)
    runner_kwargs.setdefault("user_profile", profile.profile)
    runners = build_runners(MirascopeLLM(model), experiment_dir=experiment_dir, **runner_kwargs)
    executor = PlanExecutor(experiment_dir, runners, registry=default_registry(), stop_after=stop_after)
    return executor.run(plan, external={"query": read_query(experiment_dir)})
