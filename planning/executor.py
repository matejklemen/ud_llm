"""Running a plan: a memory blackboard, the component runners, and the executor.

The planner produces a data-flow graph; this module runs it. Storing and loading
intermediate results is exactly: a step's outputs are written to a flat `Memory`
keyed by variable name, and a downstream step's inputs are loaded back out by
those names. Externals (the user query, any runtime injections) live in a
separate read-only namespace, so "a value that is not a preceding step's
output" is a first-class case.

Files in the experiment directory, per step:
    input_<step>.json    the step's resolved inputs (reused if present)
    result_<step>.json   the step's outputs; if present, the step is not run again
    memory.json          all produced variables, rewritten after every step
Delete a step's result file to make it run again.
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

from components.common import ComponentRunner, as_text

from .plan import QUERY_INPUT, ExperimentPlan, PlanStep
from .registry import SUBPLAN, ComponentSpec, default_registry
from .validation import topological_order, validate_expanded_plan

_PREVIEW_CHARS = 600  # how much of a step's inputs/outputs is printed


class Memory:
    """A flat, single-writer blackboard for intermediate results.

    Two namespaces:
      * produced variables (written by steps, read by later steps);
      * externals (supplied once at run start; read-only).
    """

    def __init__(self, external: Optional[dict[str, Any]] = None) -> None:
        self._store: dict[str, Any] = {}
        self._external: dict[str, Any] = dict(external or {})

    # -- produced variables --------------------------------------------------
    def store(self, name: str, value: Any) -> None:
        if name in self._store:
            raise KeyError(f"variable '{name}' already written (single-writer blackboard).")
        self._store[name] = value

    def load(self, name: str) -> Any:
        if name not in self._store:
            raise KeyError(f"variable '{name}' has not been produced yet.")
        return self._store[name]

    def has(self, name: str) -> bool:
        return name in self._store

    # -- externals -----------------------------------------------------------
    def external(self, key: str) -> Any:
        if key not in self._external:
            raise KeyError(f"external input '{key}' was not supplied at run time.")
        return self._external[key]

    def snapshot(self) -> dict[str, Any]:
        """A copy of all produced variables (for inspection/logging)."""
        return dict(self._store)


class ExecutionContext:
    """Everything a runner might need beyond its resolved inputs."""

    def __init__(self, memory: Memory, registry: dict[str, ComponentSpec]) -> None:
        self.memory = memory
        self.registry = registry


def resolve_inputs(step: PlanStep, memory: Memory) -> dict[str, Any]:
    """Load every input binding of a step into a plain {param: value} dict:
    `variable` inputs from the blackboard, `external` inputs from the runtime
    namespace, `const` inputs straight from the plan."""
    kwargs: dict[str, Any] = {}
    for b in step.inputs:
        if b.source == "variable":
            kwargs[b.param] = memory.load(b.variable)  # type: ignore[arg-type]
        elif b.source == "external":
            kwargs[b.param] = memory.external(b.key)  # type: ignore[arg-type]
        else:  # const
            kwargs[b.param] = b.value
    return kwargs


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: str, value: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(value, fh, indent=4, ensure_ascii=False)


def _preview(value: Any) -> str:
    return as_text(value, _PREVIEW_CHARS)


class PlanExecutor:
    """Runs a validated, expanded plan by walking its DAG in topological order.

    For each concrete step: resolve inputs from memory -> call the component's
    runner -> store the declared outputs back to memory. Subplan steps run their
    sub-plan in the SAME memory (so inherited variables are simply already there),
    then the executor checks the sub-plan produced the outputs the parent promised.
    A runner receives (step, inputs, context) and returns {output name: value}
    for every declared output; it never touches memory itself.
    """

    def __init__(
        self,
        experiment_dir: str,
        runners: dict[str, ComponentRunner],
        registry: Optional[dict[str, ComponentSpec]] = None,
        *,
        stop_after: Optional[int] = None,
    ) -> None:
        """``stop_after``: stop (without error) after this many steps of the top-level
        plan have run; None runs the whole plan."""
        self.experiment_dir = experiment_dir
        self.runners = runners
        self.registry = registry or default_registry()
        self.stop_after = stop_after

    def run(self, plan: ExperimentPlan, external: dict[str, Any], *, validate: bool = True) -> Memory:
        """Execute `plan`. `external` MUST include every runtime key the plan reads
        (at minimum ``"query"``). Returns the populated memory."""
        if QUERY_INPUT not in external:
            raise ValueError(f"`external` must include the '{QUERY_INPUT}' key.")
        if validate:
            issues = validate_expanded_plan(plan, self.registry, external_inputs=frozenset(external))
            if issues:
                raise ValueError("Refusing to run an invalid plan:\n  - " + "\n  - ".join(issues))

        memory = Memory(external=external)
        ctx = ExecutionContext(memory=memory, registry=self.registry)
        self._run_scope(plan, ctx, top_level=True)
        return memory

    def _run_scope(self, plan: ExperimentPlan, ctx: ExecutionContext, *, top_level: bool = False) -> None:
        order = topological_order(plan)
        if order is None:
            raise ValueError("Cannot execute a cyclic plan scope.")
        by_id = {s.id: s for s in plan.steps}
        for n, sid in enumerate(order):
            if top_level and self.stop_after is not None and n == self.stop_after:
                print(f"Stopping after {self.stop_after} steps (stop_after).")
                return
            print(f"Running step {sid}: {by_id[sid].title}...", flush=True)
            self._run_step(by_id[sid], ctx)
            _write_json(os.path.join(self.experiment_dir, "memory.json"), ctx.memory.snapshot())

        if top_level:
            print("[Result of last step]")
            for name in by_id[order[-1]].output_names():
                print(f"\t{name} = {_preview(ctx.memory.load(name))}")

    def _run_step(self, step: PlanStep, ctx: ExecutionContext) -> None:
        if step.component == SUBPLAN:
            if step.subplan is None:
                raise ValueError(f"Subplan step '{step.id}' was never expanded.")
            # The sub-plan reads inherited variables straight from the shared
            # blackboard (they are already stored) and writes its outputs there.
            self._run_scope(step.subplan, ctx)
            for name in step.output_names():
                if not ctx.memory.has(name):
                    raise ValueError(
                        f"Subplan step '{step.id}' promised output '{name}', but its sub-plan did not produce it."
                    )
            return

        runner = self.runners.get(step.component)
        if runner is None:
            raise ValueError(f"No runner registered for component '{step.component}'.")

        inputs_path = os.path.join(self.experiment_dir, f"input_{step.id}.json")
        if os.path.exists(inputs_path):
            inputs = _read_json(inputs_path)
        else:
            inputs = resolve_inputs(step, ctx.memory)
            _write_json(inputs_path, inputs)
        print(f"Inputs: {_preview(inputs)}")

        result_path = os.path.join(self.experiment_dir, f"result_{step.id}.json")
        if os.path.exists(result_path):
            print(f"Using the cached result '{result_path}'.")
            result = _read_json(result_path)
        else:
            result = runner(step, inputs, ctx)
            if not isinstance(result, dict):
                raise TypeError(
                    f"Runner for '{step.component}' (step '{step.id}') must return a dict "
                    f"of output name -> value; got {type(result).__name__}."
                )
            _write_json(result_path, result)
        print(f"Outputs: {_preview(result)}")

        # Store exactly the declared outputs; a runner that omits one is a bug.
        for name in step.output_names():
            if name not in result:
                raise ValueError(
                    f"Step '{step.id}' ({step.component}) declared output '{name}' but its runner did not return it."
                )
            ctx.memory.store(name, result[name])
