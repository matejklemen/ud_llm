"""The plan schema: what the planner produces and the executor runs.

A plan is a list of steps; each step names a component, the inputs it reads
(earlier steps' outputs, runtime inputs such as the query, or constants) and
the outputs it writes. Ordering is derived from these bindings, and two
bindings the planner tends to forget are added automatically (see
ExperimentPlan._reconcile_dataflow).

The `subplan` field is hidden from the LLM's JSON schema via SkipJsonSchema:
the model generates FLAT plans (a step is either concrete or a `subplan` node
with no children); our expansion code fills `subplan` in afterwards. This
keeps the generated schema non-recursive and stops the model trying to nest.

`depends_on` is ALSO hidden from the schema: it is derived from the `inputs`
bindings (a step depends on whoever produces the variables it consumes), so the
LLM never has to keep two representations of the same data flow in sync.
"""
from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, BeforeValidator, Field, model_validator
from pydantic.json_schema import SkipJsonSchema, WithJsonSchema

from components.visualization import NAME as VISUALIZATION

# The reserved external key every plan is guaranteed to receive at run time.
QUERY_INPUT = "query"


class OutputVar(BaseModel):
    """A named result a step writes to memory for downstream steps to load."""

    name: str = Field(
        ...,
        description=(
            "Unique variable name (globally unique across the whole plan tree, "
            "snake_case), e.g. 'word_order_spec'. Downstream steps load the result "
            "from memory under exactly this name."
        ),
    )
    type: str = Field(
        ...,
        description=(
            "Coarse logical type of the value, e.g. 'spec', 'treebank_set', "
            "'code', 'table', 'findings', 'answer'. Used for light compatibility "
            "checks and documentation, not runtime enforcement."
        ),
    )
    description: str = Field("", description="What the value contains, in one line.")


InputSource = Literal["variable", "external", "const"]

# ---- LLM-facing schema for the two free-form fields ------------------------ #
# mirascope v2 sends structured output to OpenAI as a STRICT schema (in both the
# "tool" and "strict" modes): every subschema needs a type, and every object must
# list all its properties with additionalProperties=false. `Any` and
# `dict[str, Any]` cannot be expressed that way, so for these two fields the LLM
# sees a strict-compatible schema, while validation stays as permissive as before
# (hand-built plans and saved experiment_plan.json files load unchanged).
_SCALAR_SCHEMAS = [{"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}]

# A const binding's `value`: a scalar, a list of scalars, or null.
_CONST_VALUE_SCHEMA = {
    "anyOf": [*_SCALAR_SCHEMAS, {"type": "array", "items": {"anyOf": _SCALAR_SCHEMAS}}, {"type": "null"}]
}

# A step's `parameters`: a JSON-encoded object (strict mode has no free-form dicts).
_PARAMETERS_SCHEMA = {
    "type": "string",
    "description": (
        "Static, non-dataflow component config/knobs only, as a JSON-encoded object, "
        'e.g. "{\\"max_sents\\": 5000}"; use "{}" for none. Anything that flows in as '
        "data belongs in `inputs`, not here."
    ),
}


def _parse_parameters(value: Any) -> Any:
    """Accept `parameters` as a dict (hand-built / saved plans) or as the JSON
    string the LLM emits under the strict schema."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as e:
            raise ValueError(f"`parameters` must be a JSON object string, got {value!r} ({e}).") from e
        if not isinstance(value, dict):
            raise ValueError(f"`parameters` must decode to a JSON object, got {type(value).__name__}.")
    return value


class InputBinding(BaseModel):
    """Binds one component parameter to a concrete source of data.

    Exactly one source shape is populated, keyed by `source`:
      * source == 'variable' -> read `variable` (an earlier step's output) from memory;
      * source == 'external' -> read `key` from the values supplied when the plan is
        run (the user query is `key='query'`; other runtime injections fit too);
      * source == 'const'    -> use the literal `value` embedded in the plan.
    """

    param: str = Field(
        ...,
        description="The local parameter name the component reads this value as.",
    )
    source: InputSource = Field(
        ...,
        description="Where the value comes from: 'variable', 'external', or 'const'.",
    )
    variable: Optional[str] = Field(
        None,
        description="For source=='variable': the producing step's output variable name.",
    )
    key: Optional[str] = Field(
        None,
        description="For source=='external': the runtime input key (e.g. 'query').",
    )
    value: Annotated[Optional[Any], WithJsonSchema(_CONST_VALUE_SCHEMA)] = Field(
        None,
        description="For source=='const': the literal value to pass through.",
    )

    @model_validator(mode="after")
    def _check_shape(self) -> "InputBinding":
        if self.source == "variable":
            if not self.variable:
                raise ValueError(f"input '{self.param}': source 'variable' needs `variable`.")
            self.key = None
            self.value = None
        elif self.source == "external":
            if not self.key:
                raise ValueError(f"input '{self.param}': source 'external' needs `key`.")
            self.variable = None
            self.value = None
        elif self.source == "const":
            if self.value is None:
                raise ValueError(f"input '{self.param}': source 'const' needs a non-null `value`.")
            self.variable = None
            self.key = None
        return self


class PlanStep(BaseModel):
    id: str = Field(..., description="Short unique slug, e.g. 'op', 'data_sl', 'analyse'.")
    title: str = Field(..., description="Human-readable step name.")
    component: str = Field(..., description="Name of the executor component (must be in the registry).")
    description: str = Field(
        ...,
        description="Precisely what this step does and what its output must contain.",
    )
    inputs: list[InputBinding] = Field(
        default_factory=list,
        description=(
            "Named parameters this step consumes, each bound to a source "
            "(variable / external / const). The data flow of the plan."
        ),
    )
    outputs: list[OutputVar] = Field(
        default_factory=list,
        description=(
            "Named variables this step writes to memory. Downstream steps reference "
            "these names in their `inputs`. Names must be globally unique."
        ),
    )
    # Stored as a dict; the LLM sees (and emits) a JSON string, see _PARAMETERS_SCHEMA.
    parameters: Annotated[
        dict[str, Any], BeforeValidator(_parse_parameters), WithJsonSchema(_PARAMETERS_SCHEMA)
    ] = Field(default_factory=dict)
    rationale: Optional[str] = Field(None, description="Why this step exists (optional).")

    # ---- Derived / filled by the framework, hidden from the LLM's schema. ----
    # `produces`: a human-readable summary, synthesised from `outputs` if omitted.
    produces: SkipJsonSchema[Optional[str]] = Field(
        default=None,
        description="Human summary of the outputs (auto-derived if omitted).",
    )
    # `depends_on`: derived from `inputs` (variable sources) at validation time.
    depends_on: SkipJsonSchema[list[str]] = Field(
        default_factory=list,
        description="IDs of steps whose output this step consumes (derived from `inputs`).",
    )
    # For component=='subplan': the expanded sub-plan (filled at plan time).
    subplan: SkipJsonSchema[Optional["ExperimentPlan"]] = Field(
        default=None,
        description="For component=='subplan': the expanded sub-plan (filled at plan time).",
    )

    def variable_inputs(self) -> list[str]:
        """Names of the produced variables this step consumes."""
        return [b.variable for b in self.inputs if b.source == "variable" and b.variable]

    def output_names(self) -> list[str]:
        return [o.name for o in self.outputs]


def _upstream_ids(steps: list[PlanStep], producer_of: dict[str, str], step_id: str) -> set[str]:
    """Ids of every step (transitively) feeding `step_id` within one scope."""
    by_id = {s.id: s for s in steps}
    seen, todo = set(), [step_id]
    while todo:
        cur = by_id.get(todo.pop())
        if cur is None:
            continue
        for v in cur.variable_inputs():
            dep = producer_of.get(v)
            if dep and dep not in seen and dep != cur.id:
                seen.add(dep)
                todo.append(dep)
    return seen


def _wire_visualization_into_summary(steps: list[PlanStep], producer_of: dict[str, str]) -> None:
    """Make sure the final answer consumes every visualization step's figures.

    A figure set nobody reads is wasted work, and the planner sometimes forgets
    the binding. If an answer_summarization step consumes no output of a
    visualization step in the same scope, bind that step's first output (unless
    that would create a cycle). Idempotent; noted in the rationale.
    """
    viz_steps = [s for s in steps if s.component == VISUALIZATION and s.outputs]
    if not viz_steps:
        return
    for step in steps:
        if step.component != "answer_summarization":
            continue
        consumed = set(step.variable_inputs())
        added = []
        for viz in viz_steps:
            if consumed & set(viz.output_names()):
                continue
            if step.id in _upstream_ids(steps, producer_of, viz.id):  # would be a cycle
                continue
            out = viz.outputs[0]
            params = {b.param for b in step.inputs}
            param = "figures" if "figures" not in params else f"figures_{viz.id}"
            step.inputs.append(InputBinding(param=param, source="variable", variable=out.name))
            added.append(f"'{out.name}' from step '{viz.id}'")
        if added:
            note = f"[auto-wired: consumes {', '.join(added)} so the answer can embed the figures]"
            step.rationale = f"{step.rationale} {note}" if step.rationale else note


def _wire_code_generation_data(steps: list[PlanStep], producer_of: dict[str, str]) -> None:
    """Make sure every code_generation step consumes the selected treebanks.

    code_generation test-runs its code on the treebanks, so it needs the
    dataset_selection output -- and the dependency that orders it after
    dataset_selection. If a code_generation step consumes no variable produced by
    a dataset_selection step of the same scope, bind the output(s) of every such
    step (unless that would create a cycle). Idempotent; noted in the rationale.
    """
    selectors = [s for s in steps if s.component == "dataset_selection" and s.outputs]
    if not selectors:
        return

    def upstream(step_id: str) -> set[str]:
        return _upstream_ids(steps, producer_of, step_id)

    selector_ids = {s.id for s in selectors}
    for step in steps:
        if step.component != "code_generation":
            continue
        if any(producer_of.get(v) in selector_ids for v in step.variable_inputs()):
            continue
        added = []
        for sel in selectors:
            if step.id in upstream(sel.id):  # sel already depends on this step: would be a cycle
                continue
            out = next((o for o in sel.outputs if "treebank" in f"{o.type} {o.name}".lower()), sel.outputs[0])
            params = {b.param for b in step.inputs}
            param = "treebanks" if "treebanks" not in params else f"treebanks_{sel.id}"
            step.inputs.append(InputBinding(param=param, source="variable", variable=out.name))
            added.append(f"'{out.name}' from step '{sel.id}'")
        if added:
            note = f"[auto-wired: consumes {', '.join(added)} so the code can be tested on the data]"
            step.rationale = f"{step.rationale} {note}" if step.rationale else note


class ExperimentPlan(BaseModel):
    query: str
    interpretation: str = Field(..., description="The query restated as a precise goal.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Choices made to resolve under-specification.",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Genuine uncertainties, incl. suspected capability gaps.",
    )
    steps: list[PlanStep]
    expected_deliverable: str = Field(..., description="What the user ultimately receives.")

    @model_validator(mode="after")
    def _reconcile_dataflow(self) -> "ExperimentPlan":
        """Derive each step's `depends_on` from its variable inputs, and synthesise
        `produces` summaries. Runs on every construction (LLM output or hand-built),
        so ordering is always consistent with the declared data flow within a scope.
        A variable produced elsewhere (an inherited/parent-scope var) adds no local
        edge -- cross-scope ordering is carried by the subplan step that owns it.
        """
        producer_of: dict[str, str] = {}
        for s in self.steps:
            for name in s.output_names():
                producer_of.setdefault(name, s.id)  # first writer wins locally

        _wire_code_generation_data(self.steps, producer_of)
        _wire_visualization_into_summary(self.steps, producer_of)

        for s in self.steps:
            derived = {
                producer_of[v]
                for v in s.variable_inputs()
                if v in producer_of and producer_of[v] != s.id
            }
            s.depends_on = sorted(set(s.depends_on) | derived)
            if s.produces is None:
                if s.outputs:
                    s.produces = "; ".join(f"{o.name} ({o.type})" for o in s.outputs)
                else:
                    s.produces = "(no downstream variables)"
        return self


PlanStep.model_rebuild()
ExperimentPlan.model_rebuild()
