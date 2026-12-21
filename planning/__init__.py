"""Planning and running experiments: query -> plan of components -> results.

Where to change what:
    registry.py          the component menu offered to the planner (each component
                         describes itself in components/<name>/spec.py)
    plan.py              the plan schema (steps, input/output bindings, auto-wiring)
    validation.py        plan checks (structure, data flow, recursion) and rendering
    planner.py           the planner LLM call, its repair loop and sub-plan expansion
    prompts.py           the planner's prompt ('planner/main'; default in default_prompts/main.txt)
    examples.py          in-context example machinery (static, retrieval, harvesting)
    default_examples.py  the hand-written example plans
    executor.py          running a plan: memory, runners, per-step result caching
    experiment.py        plan_experiment / run_experiment on an experiment directory
                         (and the experiment's user profile; see user_profiles/)
"""
from .default_examples import default_examples
from .examples import (
    CompositeExampleProvider,
    ExampleProvider,
    PlanExample,
    RetrievalExampleProvider,
    RetrievedExample,
    StaticExampleProvider,
    load_examples,
    load_examples_from_runs,
    render_examples,
    save_examples,
    validate_example,
)
from .executor import ExecutionContext, Memory, PlanExecutor, resolve_inputs
from .experiment import (
    PLAN_FILE,
    PLAN_ISSUES_FILE,
    QUERY_FILE,
    decide_user_profile,
    load_plan,
    plan_experiment,
    read_query,
    run_experiment,
)
from .plan import QUERY_INPUT, ExperimentPlan, InputBinding, OutputVar, PlanStep
from .planner import ExperimentPlanner
from .prompts import PLANNER_PROMPT
from .registry import SUBPLAN, ComponentSpec, default_registry, registry_without_clarification
from .validation import count_nodes, render_plan, validate_dataflow, validate_expanded_plan, validate_plan

__all__ = [
    "ComponentSpec", "SUBPLAN", "default_registry", "registry_without_clarification",
    "QUERY_INPUT", "ExperimentPlan", "InputBinding", "OutputVar", "PlanStep",
    "count_nodes", "render_plan", "validate_dataflow", "validate_expanded_plan", "validate_plan",
    "PlanExample", "RetrievedExample", "ExampleProvider", "StaticExampleProvider",
    "RetrievalExampleProvider", "CompositeExampleProvider", "render_examples",
    "save_examples", "load_examples", "load_examples_from_runs", "validate_example", "default_examples",
    "ExperimentPlanner", "PLANNER_PROMPT",
    "Memory", "ExecutionContext", "PlanExecutor", "resolve_inputs",
    "QUERY_FILE", "PLAN_FILE", "PLAN_ISSUES_FILE", "read_query", "load_plan", "plan_experiment", "run_experiment",
    "decide_user_profile",
]
