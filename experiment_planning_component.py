from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Optional, Protocol, Sequence
from dotenv import load_dotenv

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from system_settings import load_prompt


# --------------------------------------------------------------------------- #
# 1. Capability registry: what the planner is allowed to hand work off to.
# --------------------------------------------------------------------------- #
class ComponentSpec(BaseModel):
    """Description of one executor component, rendered into the planner prompt.

    Keeping this data-driven (rather than a hard enum) is what makes the planner
    extensible: the LLM's menu of allowed `component` values is exactly the keys
    of the registry you pass in.
    """

    name: str
    purpose: str = Field(..., description="What this component is for, in one line.")
    inputs: str = Field(..., description="What it expects to consume.")
    produces: str = Field(..., description="What it emits for downstream steps.")
    limitations: str = Field("", description="What it must NOT be asked to do.")


SUBPLAN = "subplan"  # reserved component name for recursive decomposition
VISUALIZATION = "visualization"

# The reserved external key every plan is guaranteed to receive at run time.
QUERY_INPUT = "query"


def default_registry() -> dict[str, ComponentSpec]:
    """The standard component menu for a UD-treebank analysis agent.

    Add/replace entries to teach the planner about new capabilities.
    """
    specs = [
        ComponentSpec(
            name="operationalize",
            purpose=(
                "Turn a potentially vague linguistic notion in the user query into a more precise and measurable "
                "specification over UD annotation layers. Assume an interpretation. Avoid over-explaining and over-specifying the phenomenon."
            ),
            inputs="The raw query and any clarified intent.",
            produces=(
                "A formal spec: a concise detailed definition of the studied phenomenon, how it relates to the "
                "Universal Dependencies fields (UPOS, FEATS, DEPREL, HEAD, ...), and any comparison dimensions present."
            ),
            limitations="Does not touch data or write code; pure reasoning.",
        ),
        ComponentSpec(
            name="dataset_selection",
            purpose="Choose concrete UD treebanks/subsets for the experiment. Unless specifically asked, select one treebank per language.",
            inputs="Target languages/registers and the operationalized spec.",
            produces=(
                "A dict of two-letter language codes and treebank names for each."
            ),
            limitations="Selects data only; does not compute over it. Only chooses treebank name, does not resolve its path.",
        ),
        ComponentSpec(
            name="code_generation",
            purpose="Generate CoNLL-U-processing code for the studied phenomenon. Handles examples where the phenomenon cannot be studied separately.",
            inputs="The operationalized spec and selected treebanks.",
            produces="Executable code (e.g. a script/function) plus its intended output schema.",
            limitations="Writes code; does not run it (see code_execution).",
        ),
        ComponentSpec(
            name="code_execution",
            purpose="Run generated code against the selected treebanks and capture results.",
            inputs="Generated code + resolved dataset paths.",
            produces="Raw numeric/tabular results (often counts), logs, and any errors.",
            limitations="Executes only; does not interpret results.",
        ),
        ComponentSpec(
            name="result_analysis",
            purpose="Interpret raw results: compare, test, and flag confounds.",
            inputs="Raw results from one or more computation steps.",
            produces=(
                "Structured findings: comparisons, effect sizes / significance where "
                "applicable, and caveats (corpus size, scheme differences, genre)."
            ),
            limitations="Analyses numbers; does not compute them or write prose answers.",
        ),
        ComponentSpec(
            name=VISUALIZATION,
            purpose=(
                "Design figures that make the answer to the user's question easy to see (leaving out "
                "bookkeeping such as invalid/skipped counts), then generate and run Python (matplotlib) "
                "code for them, e.g. a bar chart of a distribution or the same measure compared across "
                "languages. Use only when a figure adds clarity beyond a small table. A plan may have "
                "several visualization steps (e.g. one per language branch)."
            ),
            inputs=(
                "The user query plus the raw execution results to plot (and optionally the analysed "
                "findings and the operationalized spec, for labels)."
            ),
            produces=(
                "A figure set: image files saved in the experiment directory, each with a path, "
                "title and caption, for answer_summarization to embed."
            ),
            limitations=(
                "Plots only numbers present in its inputs; does not read treebanks, compute new "
                "statistics, or interpret results. Not for single-number answers."
            ),
        ),
        ComponentSpec(
            name="answer_summarization",
            purpose="Write the final natural-language answer for the user.",
            inputs=(
                "Analysed findings, the original query, and the stated assumptions; "
                "ideally also the operationalized spec, selected treebanks and generated code "
                "(for the Method section), the raw execution results (for example sentences) "
                "and the figures of a visualization step, if any."
            ),
            produces=(
                "A grounded, readable Markdown answer with sections: Short answer, Explanation, "
                "Corpus evidence (with a small table and/or embedded figures where possible), and optionally "
                "Method and Further reading."
            ),
            limitations="Must not introduce claims unsupported by prior steps.",
        ),
        ComponentSpec(
            name="further_reading",
            purpose=(
                "Retrieve references relevant to the studied phenomenon from a database of verified "
                "references (semantic search)."
            ),
            inputs="The original query and, ideally, the operationalized spec.",
            produces="A ranked list of verified references (author, title, summary, similarity score).",
            limitations="Only returns database entries; does not write prose or invent references.",
        ),
        ComponentSpec(
            name="clarification",
            purpose=(
                "Ask the user a targeted question when an ambiguity is too costly "
                "to resolve by assumption. Use sparingly."
            ),
            inputs="The specific ambiguity and the candidate interpretations.",
            produces="A user-facing question; execution pauses until answered.",
            limitations="Prefer stating an assumption over asking, unless the guess is high-risk.",
        ),
        ComponentSpec(
            name=SUBPLAN,
            purpose=(
                "Decompose a step that is ITSELF a non-trivial, multi-step "
                "sub-problem into its own plan (recursive planning)."
            ),
            inputs="One complex step's goal plus inherited context (assumptions, parent goal).",
            produces="A validated sub-plan whose leaves are all concrete components.",
            limitations=(
                "Use ONLY for genuinely compound steps. NEVER use it because you are "
                "unsure which component fits -- instead pick the closest concrete "
                "component, or declare a capability gap in `open_questions` (or use "
                "`clarification`). Bounded in depth; a compound step is a POSITIVE "
                "classification, never a residual dumping ground."
            ),
        ),
    ]
    return {s.name: s for s in specs}


def _concrete_registry(registry: dict[str, ComponentSpec]) -> dict[str, ComponentSpec]:
    """Registry view without the `subplan` component (used at max depth)."""
    return {k: v for k, v in registry.items() if k != SUBPLAN}


# --------------------------------------------------------------------------- #
# 2. The plan schema (the planner's structured output).
#
# The `subplan` field is hidden from the LLM's JSON schema via SkipJsonSchema:
# the model generates FLAT plans (a step is either concrete or a `subplan` node
# with no children); our expansion code fills `subplan` in afterwards. This
# keeps the generated schema non-recursive and stops the model trying to nest.
#
# `depends_on` is ALSO hidden from the schema: it is derived from the `inputs`
# bindings (a step depends on whoever produces the variables it consumes), so the
# LLM never has to keep two representations of the same data flow in sync.
# --------------------------------------------------------------------------- #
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
    value: Optional[Any] = Field(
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
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Static, non-dataflow component config/knobs only, e.g. {'max_sents': 5000}. "
            "Anything that flows in as data belongs in `inputs`, not here."
        ),
    )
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


# --------------------------------------------------------------------------- #
# 3. DAG utilities + structural validation (no LLM involved).
# --------------------------------------------------------------------------- #
def count_nodes(plan: ExperimentPlan) -> int:
    """Total steps in a plan, counting every step inside every (nested) subplan."""
    n = 0
    for s in plan.steps:
        n += 1
        if s.subplan is not None:
            n += count_nodes(s.subplan)
    return n


def _topological_order(plan: ExperimentPlan) -> Optional[list[str]]:
    """Kahn's algorithm over one plan scope. Returns an order, or None if cyclic."""
    ids = [s.id for s in plan.steps]
    deps = {s.id: set(d for d in s.depends_on if d in ids) for s in plan.steps}
    indeg = {i: len(deps[i]) for i in ids}
    queue = [i for i in ids if indeg[i] == 0]
    order: list[str] = []
    while queue:
        n = queue.pop(0)
        order.append(n)
        for other in ids:
            if n in deps[other]:
                deps[other].discard(n)
                indeg[other] -= 1
                if indeg[other] == 0:
                    queue.append(other)
    return order if len(order) == len(ids) else None


def _terminal_steps(plan: ExperimentPlan) -> set[str]:
    """Steps within one scope that nothing else in that scope depends on."""
    depended_on = {d for s in plan.steps for d in s.depends_on}
    return {s.id for s in plan.steps if s.id not in depended_on}


def execution_levels(plan: ExperimentPlan) -> list[list[str]]:
    """Group step ids of ONE scope into levels that can run in parallel (per-language
    branches land on the same level). A subplan node is one node at this level; its
    internals are a separate scope -- recurse into `step.subplan` when you reach it.
    Raises on a cyclic scope."""
    ids = [s.id for s in plan.steps]
    deps = {s.id: set(d for d in s.depends_on if d in ids) for s in plan.steps}
    done: set[str] = set()
    levels: list[list[str]] = []
    while len(done) < len(ids):
        ready = [i for i in ids if i not in done and deps[i] <= done]
        if not ready:
            raise ValueError("Plan contains a cycle; cannot compute execution levels.")
        levels.append(ready)
        done.update(ready)
    return levels


def validate_plan(
    plan: ExperimentPlan,
    registry: dict[str, ComponentSpec],
    *,
    require_summarization: bool = True,
    allow_subplan: bool = True,
    min_steps: int = 3,
    max_steps: int = 10,
    max_subplan_fraction: float = 0.5,
) -> list[str]:
    """Validate ONE plan scope's STRUCTURE. Empty list == structurally sound.

    `require_summarization` is True for the top-level plan (the user needs a final
    answer) and False for sub-plans (a fragment that yields its parent step's
    output). `allow_subplan` is False at the maximum depth, where `subplan` is no
    longer a legal component. Over-use of `subplan` is flagged so the repair loop
    can steer the planner back toward concrete components.

    Data-flow soundness is checked separately by :func:`validate_dataflow`.
    """
    issues: list[str] = []
    steps = plan.steps
    ids = [s.id for s in steps]

    if not steps:
        return ["Plan has no steps."]

    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        issues.append(f"Duplicate step ids: {sorted(dupes)}.")

    id_set = set(ids)
    for s in steps:
        if s.component == SUBPLAN and not allow_subplan:
            issues.append(
                f"Step '{s.id}' uses 'subplan' but the maximum decomposition depth "
                f"has been reached; use a concrete component here."
            )
        elif s.component not in registry:
            allowed = sorted(k for k in registry if allow_subplan or k != SUBPLAN)
            issues.append(f"Step '{s.id}' uses unknown component '{s.component}'. Allowed: {allowed}.")
        for dep in s.depends_on:
            if dep == s.id:
                issues.append(f"Step '{s.id}' depends on itself.")
            elif dep not in id_set:
                issues.append(f"Step '{s.id}' depends on missing step '{dep}'.")

    if _topological_order(plan) is None:
        issues.append("Plan contains a dependency cycle.")

    all_components = {s.component for s in steps}
    if require_summarization:
        terminal_components = {s.component for s in steps if s.id in _terminal_steps(plan)}
        if "answer_summarization" not in all_components:
            issues.append("Plan has no answer_summarization step; the user gets no final answer.")
        elif "answer_summarization" not in terminal_components:
            issues.append(
                "answer_summarization is not a terminal step; something depends on the final answer."
            )

    # Over-use of decomposition: a plan that is mostly subplans is lazy.
    subplan_steps = [s for s in steps if s.component == SUBPLAN]
    if len(steps) >= 2 and len(subplan_steps) / len(steps) > max_subplan_fraction:
        issues.append(
            f"{len(subplan_steps)}/{len(steps)} steps are subplans; that is too many. "
            f"Only decompose genuinely compound steps; map the rest to concrete components."
        )

    if len(steps) < min_steps:
        issues.append(f"Only {len(steps)} steps; likely under-decomposed (want >= {min_steps}).")
    if len(steps) > max_steps:
        issues.append(f"{len(steps)} steps; likely too fine-grained (want <= {max_steps}).")

    return issues


def validate_dataflow(
    plan: ExperimentPlan,
    *,
    incoming_vars: frozenset[str] = frozenset(),
    allowed_external: frozenset[str] = frozenset({QUERY_INPUT}),
) -> list[str]:
    """Validate ONE plan scope's DATA FLOW. Empty list == every input resolves.

    Checks, within this scope:
      * every `variable` input names a producer -- either a step in this scope or
        an `incoming_vars` name inherited from the parent scope (a subplan's
        declared inputs);
      * no step consumes its own output;
      * every `external` input's key is in `allowed_external`;
      * output names are locally unique (global uniqueness is checked on the tree).

    Note: this does NOT check ordering -- that is guaranteed by acyclicity
    (validate_plan) plus the fact that `depends_on` is derived from these very
    bindings.
    """
    issues: list[str] = []

    # Local producers, including subplan steps: a subplan step's declared outputs
    # act as the resolvable producer for its parent scope (its own plan fills them).
    local_producers: dict[str, list[str]] = {}
    for s in plan.steps:
        for name in s.output_names():
            local_producers.setdefault(name, []).append(s.id)

    for name, writers in local_producers.items():
        if len(writers) > 1:
            issues.append(
                f"Variable '{name}' is written by multiple steps in one scope: {sorted(writers)}."
            )

    resolvable = set(local_producers) | set(incoming_vars)
    for s in plan.steps:
        for b in s.inputs:
            if b.source == "variable":
                if b.variable in s.output_names():
                    issues.append(f"Step '{s.id}' input '{b.param}' reads its own output '{b.variable}'.")
                elif b.variable not in resolvable:
                    issues.append(
                        f"Step '{s.id}' input '{b.param}' references variable "
                        f"'{b.variable}', which no step produces (and is not an "
                        f"inherited input)."
                    )
            elif b.source == "external":
                if b.key not in allowed_external:
                    issues.append(
                        f"Step '{s.id}' input '{b.param}' reads external '{b.key}', "
                        f"which is not a declared runtime input. Known: {sorted(allowed_external)}."
                    )
    return issues


def validate_expanded_plan(
    plan: ExperimentPlan,
    registry: dict[str, ComponentSpec],
    *,
    max_depth: int = 2,
    max_total_nodes: int = 30,
    external_inputs: frozenset[str] = frozenset({QUERY_INPUT}),
) -> list[str]:
    """Validate a fully expanded plan TREE. Empty list == executable.

    On top of per-scope structural + dataflow checks it enforces the recursion and
    dataflow guarantees across the whole tree:
      * every `subplan` step is expanded (leaf-executability -> termination),
      * no `subplan` survives at/after the depth limit,
      * a concrete step never carries a stray sub-plan,
      * a subplan's declared outputs are actually produced inside its sub-plan,
      * every produced variable name has exactly ONE writer across the tree
        (a subplan step is an alias, not an independent writer),
      * the whole tree stays within the node budget.
    """
    issues: list[str] = []
    # name -> list of "path:step_id" writers (excluding subplan alias steps)
    writers: dict[str, list[str]] = {}

    def note_writer(name: str, where: str) -> None:
        writers.setdefault(name, []).append(where)

    def rec(p: ExperimentPlan, depth: int, is_top: bool, incoming: frozenset[str], path: str) -> None:
        allow = depth < max_depth
        issues.extend(
            validate_plan(p, registry, require_summarization=is_top, allow_subplan=allow)
        )
        issues.extend(
            validate_dataflow(p, incoming_vars=incoming, allowed_external=external_inputs)
        )
        for s in p.steps:
            here = f"{path}{s.id}"
            if s.component == SUBPLAN:
                if s.subplan is None:
                    issues.append(
                        f"Step '{s.id}' is a 'subplan' but was never expanded "
                        f"(no executable leaves)."
                    )
                    continue
                if depth + 1 > max_depth:
                    issues.append(
                        f"Step '{s.id}' nests beyond the max decomposition depth {max_depth}."
                    )
                    continue
                # Contract: the sub-plan may read exactly the subplan step's variable
                # inputs (inherited), and must ultimately produce its declared outputs.
                child_incoming = frozenset(s.variable_inputs())
                produced_below = _all_produced(s.subplan)
                for name in s.output_names():
                    if name not in produced_below:
                        issues.append(
                            f"Subplan step '{s.id}' declares output '{name}', but its "
                            f"sub-plan never produces it."
                        )
                rec(s.subplan, depth + 1, is_top=False, incoming=child_incoming, path=f"{here}/")
            else:
                if s.subplan is not None:
                    issues.append(
                        f"Step '{s.id}' carries a sub-plan but its component is "
                        f"'{s.component}', not 'subplan'."
                    )
                for name in s.output_names():
                    note_writer(name, here)

    rec(plan, depth=0, is_top=True, incoming=frozenset(), path="")

    for name, where in writers.items():
        if len(where) > 1:
            issues.append(f"Variable '{name}' has multiple writers across the tree: {sorted(where)}.")

    total = count_nodes(plan)
    if total > max_total_nodes:
        issues.append(f"Plan tree has {total} nodes; exceeds budget of {max_total_nodes}.")

    return issues


def _all_produced(plan: ExperimentPlan) -> set[str]:
    """Every variable name produced anywhere in a plan tree (subplans included)."""
    names: set[str] = set()
    for s in plan.steps:
        names.update(s.output_names())
        if s.subplan is not None:
            names.update(_all_produced(s.subplan))
    return names


def render_plan(plan: ExperimentPlan, _indent: int = 0) -> str:
    """Pretty-print a plan (recursing into expanded sub-plans) for review/logs."""
    pad = "    " * _indent
    lines = [f"{pad}QUERY: {plan.query}", f"{pad}GOAL:  {plan.interpretation}"]
    if plan.assumptions:
        lines.append(f"{pad}Assumptions:")
        lines += [f"{pad}  - {a}" for a in plan.assumptions]
    if plan.open_questions:
        lines.append(f"{pad}Open questions:")
        lines += [f"{pad}  ? {q}" for q in plan.open_questions]
    lines.append(f"{pad}Steps:")
    for s in plan.steps:
        dep = f"  (after: {', '.join(s.depends_on)})" if s.depends_on else ""
        lines.append(f"{pad}  [{s.id}] {s.title}  <{s.component}>{dep}")
        lines.append(f"{pad}        {s.description}")
        if s.inputs:
            rendered = ", ".join(_render_binding(b) for b in s.inputs)
            lines.append(f"{pad}        in:  {rendered}")
        if s.outputs:
            rendered = ", ".join(f"{o.name}:{o.type}" for o in s.outputs)
            lines.append(f"{pad}        out: {rendered}")
        if s.subplan is not None:
            lines.append(f"{pad}        \\__ expands into:")
            lines.append(render_plan(s.subplan, _indent + 3))
    lines.append(f"{pad}Deliverable: {plan.expected_deliverable}")
    return "\n".join(lines)


def _render_binding(b: InputBinding) -> str:
    if b.source == "variable":
        return f"{b.param}<-var:{b.variable}"
    if b.source == "external":
        return f"{b.param}<-ext:{b.key}"
    return f"{b.param}<-const:{b.value!r}"


# --------------------------------------------------------------------------- #
# 4. In-context learning (ICL) examples for the planner.
#
# Worked examples ("query -> good plan") are injected into the planner prompt.
# All sources sit behind one tiny interface, `ExampleProvider`:
#   * StaticExampleProvider    -- a fixed, hand-curated set of good-practice plans;
#   * RetrievalExampleProvider -- retrieval-augmented: choose the k examples from a
#                                 (possibly large) pool most similar to the task;
#   * CompositeExampleProvider -- chain providers, e.g. 1 pinned + 2 retrieved.
#
# Every example carries a `scope`: top-level plans ("plan") and sub-plan fragments
# ("subplan") obey different rules (e.g. only top-level plans end in
# answer_summarization), so they are never mixed up in the prompt.
# --------------------------------------------------------------------------- #
ExampleScope = Literal["plan", "subplan", "any"]


class PlanExample(BaseModel):
    """One worked example: a task and a plan that solves it well."""

    query: str = Field(
        "",
        description="The task the plan answers (defaults to `plan.query`). Used for retrieval.",
    )
    plan: ExperimentPlan
    notes: list[str] = Field(
        default_factory=list,
        description="Short good-practice commentary, rendered as 'Why this plan is good'.",
    )
    scope: ExampleScope = Field(
        "plan",
        description="'plan' (top-level), 'subplan' (sub-plan fragment) or 'any'.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Free-form labels (e.g. 'comparison', 'morphology'); also indexed for retrieval.",
    )
    source: Optional[str] = Field(None, description="Provenance, e.g. a run directory.")

    @model_validator(mode="after")
    def _default_query(self) -> "PlanExample":
        if not self.query:
            self.query = self.plan.query
        return self


@dataclass(frozen=True)
class RetrievedExample:
    """An example selected for the prompt, plus its similarity (None if not retrieved)."""

    example: PlanExample
    score: Optional[float] = None


ExampleFilter = Callable[[PlanExample], bool]


class ExampleProvider(Protocol):
    """Anything that can pick in-context examples for a task.

    `text` is the retrieval text (the query for top-level plans, the step's title +
    description for sub-plans). `accept` is a planner-supplied filter (e.g. "uses
    only components in the current registry view") that providers apply BEFORE
    truncating to k, so filtered-out examples do not cost a slot.
    Results are ordered most-relevant first.
    """

    def get_examples(
        self, text: str, *, scope: ExampleScope, accept: Optional[ExampleFilter] = None
    ) -> list[RetrievedExample]: ...


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _eligible(ex: PlanExample, scope: ExampleScope, accept: Optional[ExampleFilter]) -> bool:
    if scope != "any" and ex.scope not in (scope, "any"):
        return False
    return accept is None or accept(ex)


class StaticExampleProvider:
    """Manually defined examples, always shown (in order), optionally capped at k."""

    def __init__(self, examples: Iterable[PlanExample], k: Optional[int] = None) -> None:
        self.examples = list(examples)
        self.k = k

    def get_examples(
        self, text: str, *, scope: ExampleScope, accept: Optional[ExampleFilter] = None
    ) -> list[RetrievedExample]:
        hits = [RetrievedExample(ex) for ex in self.examples if _eligible(ex, scope, accept)]
        return hits if self.k is None else hits[: self.k]


# ---- Retrieval backends ---------------------------------------------------- #
# An embedder maps a batch of texts to dense vectors, e.g. `openai_embedder()` or
# `lambda ts: SentenceTransformer(...).encode(ts)`. With no embedder we fall back
# to a dependency-free TF-IDF index, which is good enough for small pools.
Embedder = Callable[[list[str]], Sequence[Sequence[float]]]

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    "a an the of in on at to for and or is are be been what which how does do did "
    "with by from as that this it its than vs versus there their language languages".split()
)


def _tokens(text: str) -> list[str]:
    toks = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]  # unigrams + bigrams


class _TfidfIndex:
    def __init__(self, texts: list[str]) -> None:
        docs = [Counter(_tokens(t)) for t in texts]
        n = len(docs)
        df = Counter(tok for d in docs for tok in d)
        self.idf = {tok: math.log((1 + n) / (1 + c)) + 1.0 for tok, c in df.items()}
        self.vecs = [self._weigh(d) for d in docs]

    def _weigh(self, counts: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def scores(self, text: str) -> list[float]:
        q = self._weigh(Counter(_tokens(text)))
        return [sum(w * d.get(t, 0.0) for t, w in q.items()) for d in self.vecs]


def _unit(v: Sequence[float]) -> list[float]:
    v = [float(x) for x in v]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class _DenseIndex:
    def __init__(self, texts: list[str], embed: Embedder) -> None:
        self.embed = embed
        self.vecs = [_unit(v) for v in embed(texts)]

    def scores(self, text: str) -> list[float]:
        q = _unit(self.embed([text])[0])
        return [sum(a * b for a, b in zip(q, v)) for v in self.vecs]


def openai_embedder(model: str = "text-embedding-3-small") -> Embedder:
    """Dense embedder backed by the OpenAI embeddings API (client created lazily)."""
    state: dict[str, Any] = {}

    def embed(texts: list[str]) -> list[list[float]]:
        if "client" not in state:
            from openai import OpenAI

            state["client"] = OpenAI()
        resp = state["client"].embeddings.create(model=model, input=texts)
        return [d.embedding for d in resp.data]

    return embed


def _default_index_text(ex: PlanExample) -> str:
    return "\n".join([ex.query, ex.plan.interpretation, " ".join(ex.tags)])


class RetrievalExampleProvider:
    """Retrieval-augmented example selection over a pool of :class:`PlanExample`.

    Parameters
    ----------
    examples:
        The pool (hand-written examples, past runs via :func:`load_examples_from_runs`,
        a JSONL file via :func:`load_examples`, or any mix).
    k:
        How many examples to return.
    embed:
        Optional dense embedder; TF-IDF (unigrams + bigrams) is used if omitted.
        The pool is embedded once, lazily, and re-embedded only after :meth:`add`.
    min_score:
        Drop examples below this cosine similarity (an irrelevant example can hurt
        more than no example). None keeps the top-k regardless.
    exclude_exact_query:
        Never return an example whose query equals the task. Essential when the
        pool contains past runs and you evaluate on the same queries (leakage).
    """

    def __init__(
        self,
        examples: Iterable[PlanExample],
        k: int = 2,
        *,
        embed: Optional[Embedder] = None,
        min_score: Optional[float] = None,
        exclude_exact_query: bool = True,
        index_text: Callable[[PlanExample], str] = _default_index_text,
    ) -> None:
        self.examples = list(examples)
        self.k = k
        self.embed = embed
        self.min_score = min_score
        self.exclude_exact_query = exclude_exact_query
        self.index_text = index_text
        self._index: Optional[_TfidfIndex | _DenseIndex] = None

    def add(self, examples: Iterable[PlanExample]) -> None:
        self.examples.extend(examples)
        self._index = None  # rebuild lazily

    def _get_index(self) -> _TfidfIndex | _DenseIndex:
        if self._index is None:
            texts = [self.index_text(ex) for ex in self.examples]
            self._index = _DenseIndex(texts, self.embed) if self.embed else _TfidfIndex(texts)
        return self._index

    def get_examples(
        self, text: str, *, scope: ExampleScope, accept: Optional[ExampleFilter] = None
    ) -> list[RetrievedExample]:
        if not self.examples or self.k <= 0:
            return []
        scores = self._get_index().scores(text)
        task = _norm(text)
        out: list[RetrievedExample] = []
        for i in sorted(range(len(self.examples)), key=lambda j: scores[j], reverse=True):
            if self.min_score is not None and scores[i] < self.min_score:
                break
            ex = self.examples[i]
            if self.exclude_exact_query and _norm(ex.query) == task:
                continue
            if not _eligible(ex, scope, accept):
                continue
            out.append(RetrievedExample(ex, float(scores[i])))
            if len(out) >= self.k:
                break
        return out


class CompositeExampleProvider:
    """Chain providers (e.g. pinned manual examples first, then retrieved ones).

    Later providers never return an example an earlier one already chose, so a
    retriever fills its k slots with genuinely new examples.
    """

    def __init__(self, providers: Iterable[ExampleProvider], k: Optional[int] = None) -> None:
        self.providers = list(providers)
        self.k = k

    def get_examples(
        self, text: str, *, scope: ExampleScope, accept: Optional[ExampleFilter] = None
    ) -> list[RetrievedExample]:
        seen: set[str] = set()
        out: list[RetrievedExample] = []

        def fresh(ex: PlanExample) -> bool:
            return _norm(ex.query) not in seen and (accept is None or accept(ex))

        for p in self.providers:
            for hit in p.get_examples(text, scope=scope, accept=fresh):
                seen.add(_norm(hit.example.query))
                out.append(hit)
        return out if self.k is None else out[: self.k]


# ---- Validation, rendering, persistence ------------------------------------ #
def plan_components(plan: ExperimentPlan) -> set[str]:
    """Components used by a plan's own (top-level) steps."""
    return {s.component for s in plan.steps}


def validate_example(
    ex: PlanExample,
    registry: dict[str, ComponentSpec],
    *,
    external_inputs: frozenset[str] = frozenset({QUERY_INPUT}),
) -> list[str]:
    """Check an example against the same per-scope rules the planner's own output
    must pass (a bad example teaches bad habits). Empty list == usable."""
    if ex.scope == "subplan":
        # A fragment's inherited inputs are unknown here, so check structure only.
        return validate_plan(ex.plan, registry, require_summarization=False)
    return validate_plan(ex.plan, registry) + validate_dataflow(
        ex.plan, allowed_external=external_inputs
    )


# Fields the LLM never generates (hidden from its schema); keep them out of examples.
_HIDDEN_STEP_FIELDS = {"produces", "depends_on", "subplan"}


def render_example_plan(plan: ExperimentPlan, fmt: Literal["json", "text"] = "json") -> str:
    """Render a plan as the planner should emit it: JSON in the LLM-facing schema
    (default; best for format adherence) or the compact human view (cheaper)."""
    if fmt == "text":
        return render_plan(plan)
    data = plan.model_dump(
        mode="json",
        exclude_none=True,
        exclude={"steps": {"__all__": _HIDDEN_STEP_FIELDS}},
    )
    return json.dumps(data, indent=1, ensure_ascii=False)


def render_examples(hits: list[RetrievedExample], fmt: Literal["json", "text"] = "json") -> str:
    """Prompt block for the selected examples ('' when there are none)."""
    if not hits:
        return ""
    parts = [
        "\nWORKED EXAMPLES of good plans for OTHER queries. They illustrate good "
        "practice (granularity, data flow, comparison structure, what the final "
        "answer consumes). Reuse their patterns where they fit, but derive the "
        "content (phenomenon, languages, assumptions) from YOUR task, and never "
        "reference their variables -- they do not exist in your plan."
    ]
    # Providers return best-first; show the most relevant example LAST, i.e. nearest
    # to the task, where it has the most influence.
    for n, hit in enumerate(reversed(hits), 1):
        ex = hit.example
        block = [f"### Example {n}", f"Query: {ex.query}"]
        if ex.notes:
            block.append("Why this plan is good:")
            block += [f"  - {note}" for note in ex.notes]
        block.append("Plan:")
        block.append(render_example_plan(ex.plan, fmt))
        parts.append("\n".join(block))
    parts.append("(End of examples.)\n")
    return "\n\n".join(parts)


def save_examples(examples: Iterable[PlanExample], path: str) -> None:
    """Write examples as JSONL (one example per line)."""
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            print(ex.model_dump_json(), file=f)


def load_examples(path: str) -> list[PlanExample]:
    """Read examples from JSONL, or from a JSON file holding a list of examples."""
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            return [PlanExample.model_validate_json(line) for line in f if line.strip()]
        return [PlanExample.model_validate(d) for d in json.load(f)]


def load_examples_from_runs(
    runs_root: str,
    registry: Optional[dict[str, ComponentSpec]] = None,
    *,
    require_marker: Optional[str] = None,
    notes_file: str = "icl_notes.txt",
    external_inputs: frozenset[str] = frozenset({QUERY_INPUT}),
    max_depth: int = 2,
) -> list[PlanExample]:
    """Harvest a retrieval pool from past experiment directories.

    Reads every `<runs_root>/<run>/experiment_plan.json` (+ `user_query.txt`) and
    keeps the plans that pass full validation. Passing validation does not make a
    plan GOOD, so set `require_marker` (e.g. "icl_approved") to only keep runs you
    have reviewed and marked with that file. Optional `<run>/<notes_file>` lines
    become the example's good-practice notes.
    """
    registry = registry or default_registry()
    out: list[PlanExample] = []
    if not os.path.isdir(runs_root):
        return out
    for name in sorted(os.listdir(runs_root)):
        run = os.path.join(runs_root, name)
        plan_path = os.path.join(run, "experiment_plan.json")
        if not os.path.isfile(plan_path):
            continue
        if require_marker and not os.path.exists(os.path.join(run, require_marker)):
            continue
        try:
            with open(plan_path, "r", encoding="utf-8") as f:
                plan = ExperimentPlan.model_validate(json.load(f))
        except (OSError, ValueError):  # unreadable / schema drift
            continue
        if validate_expanded_plan(
            plan, registry, max_depth=max_depth, external_inputs=external_inputs
        ):
            continue
        query = plan.query
        query_path = os.path.join(run, "user_query.txt")
        if os.path.isfile(query_path):
            with open(query_path, "r", encoding="utf-8") as f:
                query = f.read().strip() or query
        notes: list[str] = []
        notes_path = os.path.join(run, notes_file)
        if os.path.isfile(notes_path):
            with open(notes_path, "r", encoding="utf-8") as f:
                notes = [ln.strip() for ln in f if ln.strip()]
        out.append(PlanExample(query=query, plan=plan, notes=notes, source=run))
    return out


# ---- Hand-written good-practice examples ----------------------------------- #
def _var(param: str, name: str) -> InputBinding:
    return InputBinding(param=param, source="variable", variable=name)


def _ext(param: str, key: str = QUERY_INPUT) -> InputBinding:
    return InputBinding(param=param, source="external", key=key)


def _const(param: str, value: Any) -> InputBinding:
    return InputBinding(param=param, source="const", value=value)


def _out(name: str, type_: str, description: str = "") -> OutputVar:
    return OutputVar(name=name, type=type_, description=description)


def default_examples() -> list[PlanExample]:
    """Manually curated examples of good planning practice.

    One single-language query and one two-language comparison, chosen to cover
    the patterns the system prompt asks for. Extend/replace for your setting.
    """
    single = ExperimentPlan(
        query="How often are subject pronouns omitted in Italian?",
        interpretation=(
            "Estimate the proportion of finite clauses in Italian whose predicate has "
            "no overt subject dependent (pro-drop rate)."
        ),
        assumptions=[
            "'Subject omission' = a finite verbal predicate with no nsubj, nsubj:pass "
            "or csubj dependent.",
            "A single general-domain Italian treebank is representative enough.",
            "Impersonal and weather verbs are counted but reported separately.",
        ],
        open_questions=["Annotation of coordinated verbs sharing one subject may inflate the rate."],
        steps=[
            PlanStep(
                id="op", title="Operationalize subject omission", component="operationalize",
                description=(
                    "Define the unit (finite clauses headed by VERB/AUX with VerbForm=Fin) "
                    "and the measure (share without an overt subject dependent)."
                ),
                inputs=[_ext("query")],
                outputs=[_out("prodrop_spec", "spec", "Definition of the clause unit and the measure.")],
            ),
            PlanStep(
                id="data", title="Select Italian treebank", component="dataset_selection",
                description="Pick one general-domain Italian UD treebank.",
                inputs=[_var("spec", "prodrop_spec"), _const("languages", ["it"])],
                outputs=[_out("treebanks", "treebank_set")],
            ),
            PlanStep(
                id="code", title="Generate counting code", component="code_generation",
                description=(
                    "Count finite clauses with and without an overt subject; keep a few "
                    "example sentence ids for each case."
                ),
                inputs=[_var("spec", "prodrop_spec"), _var("treebanks", "treebanks")],
                outputs=[_out("counting_code", "code")],
            ),
            PlanStep(
                id="run", title="Run counts", component="code_execution",
                description="Execute the counting code on the selected treebank.",
                inputs=[_var("code", "counting_code"), _var("treebanks", "treebanks")],
                outputs=[_out("raw_counts", "table", "Counts plus example sentences.")],
            ),
            PlanStep(
                id="analyse", title="Analyse omission rate", component="result_analysis",
                description=(
                    "Compute the omission rate with a confidence interval and flag "
                    "caveats (genre, corpus size, coordination)."
                ),
                inputs=[_var("results", "raw_counts"), _var("spec", "prodrop_spec")],
                outputs=[_out("findings", "findings")],
            ),
            PlanStep(
                id="reading", title="Find references", component="further_reading",
                description="Retrieve verified references on pro-drop in Italian.",
                inputs=[_ext("query"), _var("spec", "prodrop_spec")],
                outputs=[_out("references", "references")],
            ),
            PlanStep(
                id="answer", title="Write answer", component="answer_summarization",
                description="Answer with the rate, a small table, example sentences and method.",
                inputs=[
                    _ext("query"), _var("findings", "findings"), _var("spec", "prodrop_spec"),
                    _var("treebanks", "treebanks"), _var("code", "counting_code"),
                    _var("raw_results", "raw_counts"), _var("references", "references"),
                ],
                outputs=[_out("final_answer", "answer")],
            ),
        ],
        expected_deliverable="A short answer giving the Italian subject-omission rate, with evidence.",
    )

    comparison = ExperimentPlan(
        query="Do Spanish and German differ in where adjectives are placed relative to nouns?",
        interpretation=(
            "Compare the proportion of prenominal vs postnominal attributive adjectives "
            "(amod dependents of NOUN) in Spanish and German."
        ),
        assumptions=[
            "Only attributive adjectives (DEPREL amod, head UPOS NOUN) are counted; "
            "predicative adjectives are excluded.",
            "One general-domain treebank per language.",
        ],
        steps=[
            PlanStep(
                id="op", title="Operationalize adjective position", component="operationalize",
                description=(
                    "Define attributive adjectives over UD and the measure (share placed "
                    "before vs after the head noun); the comparison dimension is language."
                ),
                inputs=[_ext("query")],
                outputs=[_out("adj_spec", "spec")],
            ),
            PlanStep(
                id="data", title="Select treebanks", component="dataset_selection",
                description="Pick one comparable general-domain treebank for each language.",
                inputs=[_var("spec", "adj_spec"), _const("languages", ["es", "de"])],
                outputs=[_out("treebanks", "treebank_set", "Language code -> treebank.")],
            ),
            PlanStep(
                id="code", title="Generate position-counting code", component="code_generation",
                description="One script, parameterised by language, counting pre/postnominal amod.",
                inputs=[_var("spec", "adj_spec"), _var("treebanks", "treebanks")],
                outputs=[_out("position_code", "code")],
            ),
            PlanStep(
                id="run_es", title="Run counts: Spanish", component="code_execution",
                description="Execute the script on the Spanish treebank.",
                inputs=[
                    _var("code", "position_code"), _var("treebanks", "treebanks"),
                    _const("language", "es"),
                ],
                outputs=[_out("counts_es", "table")],
            ),
            PlanStep(
                id="run_de", title="Run counts: German", component="code_execution",
                description="Execute the script on the German treebank.",
                inputs=[
                    _var("code", "position_code"), _var("treebanks", "treebanks"),
                    _const("language", "de"),
                ],
                outputs=[_out("counts_de", "table")],
            ),
            PlanStep(
                id="analyse", title="Compare languages", component="result_analysis",
                description=(
                    "Compare proportions (not raw counts) with a significance test; flag "
                    "confounds: corpus size, genre, annotation-scheme differences."
                ),
                inputs=[
                    _var("results_es", "counts_es"), _var("results_de", "counts_de"),
                    _var("spec", "adj_spec"),
                ],
                outputs=[_out("comparison_findings", "findings")],
            ),
            PlanStep(
                id="viz", title="Plot adjective position by language", component=VISUALIZATION,
                description=(
                    "One grouped bar chart of prenominal vs postnominal shares per language, "
                    "annotated with raw counts."
                ),
                inputs=[
                    _ext("query"), _var("results_es", "counts_es"), _var("results_de", "counts_de"),
                    _var("spec", "adj_spec"),
                ],
                outputs=[_out("position_figures", "figures", "Saved figure files with captions.")],
            ),
            PlanStep(
                id="reading", title="Find references", component="further_reading",
                description="Retrieve verified references on adjective placement typology.",
                inputs=[_ext("query"), _var("spec", "adj_spec")],
                outputs=[_out("references", "references")],
            ),
            PlanStep(
                id="answer", title="Write answer", component="answer_summarization",
                description="Answer with a per-language table, the figure, examples, method and caveats.",
                inputs=[
                    _ext("query"), _var("findings", "comparison_findings"),
                    _var("spec", "adj_spec"), _var("treebanks", "treebanks"),
                    _var("code", "position_code"), _var("raw_results_es", "counts_es"),
                    _var("raw_results_de", "counts_de"), _var("figures", "position_figures"),
                    _var("references", "references"),
                ],
                outputs=[_out("final_answer", "answer")],
            ),
        ],
        expected_deliverable="A comparison of adjective placement in Spanish and German, with evidence.",
    )

    return [
        PlanExample(
            plan=single,
            tags=["single-language", "morphosyntax", "frequency"],
            notes=[
                "Single-language query, so no comparison branches are introduced.",
                "Operationalizes first; the spec then feeds every downstream step.",
                "Resolves vagueness through stated assumptions instead of `clarification`.",
                "No `visualization` step: one rate is stated more clearly in a sentence and a small table.",
                "The answer consumes code and raw results (for Method and examples) and "
                "takes references only from further_reading.",
            ],
        ),
        PlanExample(
            plan=comparison,
            tags=["comparison", "word-order", "two-languages"],
            notes=[
                "One shared code_generation step; languages are passed as const inputs.",
                "Per-language code_execution branches share no dependency, so they run in parallel.",
                "The analysis compares proportions and explicitly accounts for confounds.",
                "ONE `visualization` step reading both languages: the point of the figure is the "
                "side-by-side contrast of the same two categories. (Per-language visualization steps "
                "would suit queries where each language's distribution matters on its own.)",
                "The visualization reads the query, so it plots what answers the question; the answer "
                "consumes its figures.",
                "9 coarse steps, no `subplan`: nothing here is a genuinely compound sub-problem.",
            ],
        ),
    ]


# --------------------------------------------------------------------------- #
# 5. The planner: the single LLM touch-point (mirascope v2).
# --------------------------------------------------------------------------- #
# The planner's system prompt lives in SYSTEM_SETTINGS/planner.txt (placeholders
# {{feedback}}, {{registry}}, {{examples}}); it is read fresh for every call.


def _registry_text(registry: dict[str, ComponentSpec]) -> str:
    blocks = []
    for spec in registry.values():
        blocks.append(
            f"- {spec.name}\n"
            f"    purpose:    {spec.purpose}\n"
            f"    inputs:     {spec.inputs}\n"
            f"    produces:   {spec.produces}\n"
            f"    limitations:{spec.limitations or ' none'}"
        )
    return "\n".join(blocks)


def _subquery(parent: ExperimentPlan, step: PlanStep) -> str:
    """Build the task text for recursively expanding one compound step."""
    ctx = "\n".join(f"  - {a}" for a in parent.assumptions) or "  - (none)"
    incoming = step.variable_inputs()
    incoming_txt = ", ".join(incoming) if incoming else "(none)"
    required = step.output_names()
    required_txt = ", ".join(required) if required else "(none declared)"
    return (
        "You are expanding ONE step of a larger plan into its own sub-plan. Produce "
        "a plan whose steps together accomplish exactly this step's goal and yield "
        "its declared output. Do NOT re-solve the parent query.\n\n"
        f"Parent goal: {parent.interpretation}\n"
        f"Inherited assumptions:\n{ctx}\n\n"
        "STEP TO EXPAND:\n"
        f"  title:       {step.title}\n"
        f"  description: {step.description}\n\n"
        "DATA-FLOW CONTRACT (must hold exactly):\n"
        f"  - Variables available to read as inputs (source 'variable'): {incoming_txt}. "
        "The user query is also available as external 'query'.\n"
        f"  - Your sub-plan MUST ultimately produce these output variable(s), with "
        f"these exact names: {required_txt}. The step(s) that produce them are your "
        "terminal step(s); nothing else should depend on them.\n"
        "  - Any other variables you introduce must be produced within this sub-plan "
        "before they are consumed.\n"
    )


class ExperimentPlanner:
    """Generates, expands, and validates an :class:`ExperimentPlan` for a query.

    Parameters
    ----------
    model:
        A mirascope v2 model id, e.g. ``"anthropic/claude-sonnet-4-5"``.
    registry:
        The component menu (defaults to :func:`default_registry`).
    max_repairs:
        Re-prompts with validation feedback before giving up (per scope).
    max_subplan_depth:
        Max nesting of `subplan` decomposition. 0 disables recursion entirely;
        2 allows top-level and one further level.
    max_total_nodes:
        Budget on total steps across the whole tree (breadth guard).
    external_inputs:
        The set of runtime input keys the plan may read via source=='external'.
        Always includes ``"query"``. Add e.g. ``"corpus_root"`` if the executor
        will inject one.
    format_mode:
        mirascope structured-output mode: "tool" (portable), "strict", or "json".
    example_provider:
        Source of in-context examples (see section 4), e.g.
        ``StaticExampleProvider(default_examples())`` for manual examples or
        ``RetrievalExampleProvider(pool, k=2)`` for RAG. None disables ICL.
        Examples are fetched once per plan scope (not per repair attempt); those
        using components outside the current registry view are skipped.
    example_format:
        How example plans are rendered: "json" (the output schema; best format
        adherence) or "text" (the compact :func:`render_plan` view; fewer tokens).
    """

    def __init__(
        self,
        model: str = "openai/gpt-5-nano",
        registry: Optional[dict[str, ComponentSpec]] = None,
        max_repairs: int = 2,
        max_subplan_depth: int = 2,
        max_total_nodes: int = 30,
        external_inputs: Optional[frozenset[str]] = None,
        format_mode: str = "tool",
        example_provider: Optional[ExampleProvider] = None,
        example_format: Literal["json", "text"] = "json",
        **params: Any,
    ) -> None:
        self.model = model
        self.model_provider, self.model_name = self.model.split("/")

        self.registry = registry or default_registry()
        self.max_repairs = max_repairs
        self.max_subplan_depth = max_subplan_depth
        self.max_total_nodes = max_total_nodes
        self.external_inputs = frozenset({QUERY_INPUT}) | frozenset(external_inputs or ())
        self.format_mode = format_mode
        self.params = params
        self.example_provider = example_provider
        self.example_format = example_format
        # Which examples were shown for each generated scope (for logging/eval).
        self.examples_log: list[dict[str, Any]] = []
        self._call = None  # built lazily so importing this module needs no LLM

    def _build_call(self):
        # Imported here so the module + all non-LLM helpers/tests work with
        # mirascope absent or no API key present.
        from mirascope import llm

        # `llm.format` lets us pin the structured-output MODE ("tool"/"strict"/
        # "json"); it exists in mirascope >= 2.5. On versions that don't expose it
        # we pass the bare model to `format=`, which mirascope also accepts and
        # for which it picks a default mode -- we just lose the mode knob.

        @llm.call(provider=self.model_provider, model=self.model_name, response_model=ExperimentPlan, **self.params)
        def planner(task: str, registry: str, feedback: str, examples: str) -> str:
            return (
                load_prompt("planner", registry=registry, feedback=feedback, examples=examples)
                + f"\n\n{task}"
            )

        return planner

    def _examples_text(
        self,
        retrieval_text: str,
        scope: ExampleScope,
        registry_view: dict[str, ComponentSpec],
    ) -> str:
        """Select and render in-context examples for one scope ('' if ICL is off)."""
        if self.example_provider is None:
            return ""
        allowed = set(registry_view)
        hits = self.example_provider.get_examples(
            retrieval_text,
            scope=scope,
            accept=lambda ex: plan_components(ex.plan) <= allowed,
        )
        self.examples_log.append(
            {
                "scope": scope,
                "retrieval_text": retrieval_text,
                "examples": [
                    {"query": h.example.query, "score": h.score, "source": h.example.source}
                    for h in hits
                ],
            }
        )
        return render_examples(hits, fmt=self.example_format)

    def _generate_validated(
        self,
        task: str,
        *,
        require_summarization: bool,
        allow_subplan: bool,
        incoming_vars: frozenset[str] = frozenset(),
        retrieval_text: Optional[str] = None,
        scope: ExampleScope = "plan",
    ) -> tuple[ExperimentPlan, list[str]]:
        """Generate one plan scope with a bounded repair loop (structure + dataflow)."""
        registry_view = self.registry if allow_subplan else _concrete_registry(self.registry)
        registry_text = _registry_text(registry_view)
        examples_text = self._examples_text(retrieval_text or task, scope, registry_view)
        feedback = ""
        plan: Optional[ExperimentPlan] = None
        issues: list[str] = []
        for _ in range(self.max_repairs + 1):
            plan = self._call(task, registry_text, feedback, examples_text)
            issues = validate_plan(
                plan,
                registry_view,
                require_summarization=require_summarization,
                allow_subplan=allow_subplan,
            )
            issues += validate_dataflow(
                plan,
                incoming_vars=incoming_vars,
                allowed_external=self.external_inputs,
            )
            if not issues:
                return plan, []
            feedback = (
                "\nYour previous attempt had these problems; fix ALL of them:\n"
                + "\n".join(f"  - {i}" for i in issues)
                + "\n"
            )
        return plan, issues  # best effort after exhausting repairs

    def _expand(self, plan: ExperimentPlan, depth: int, counter: dict[str, int]) -> None:
        """Recursively expand `subplan` steps at plan time, honouring the budget."""
        for step in plan.steps:
            if step.component != SUBPLAN or step.subplan is not None:
                continue
            if counter["nodes"] >= self.max_total_nodes:
                # Leave unexpanded on purpose; validate_expanded_plan will flag both
                # the budget breach and the unexpanded subplan.
                continue
            child_depth = depth + 1
            allow_further = child_depth < self.max_subplan_depth
            sub, _ = self._generate_validated(
                _subquery(plan, step),
                require_summarization=False,
                allow_subplan=allow_further,
                incoming_vars=frozenset(step.variable_inputs()),
                # Retrieve on the step itself, not the long contract-laden task text.
                retrieval_text=f"{step.title}\n{step.description}",
                scope="subplan",
            )
            sub.query = step.title  # tidy label for rendering
            step.subplan = sub
            counter["nodes"] += count_nodes(sub)
            self._expand(sub, child_depth, counter)

    def plan(self, query: str, *, expand: bool = True) -> tuple[ExperimentPlan, list[str]]:
        """Generate, (optionally) expand, and validate a plan.

        Returns the plan tree and the list of remaining validation issues (empty
        on success). The caller decides whether to proceed on a non-empty list.
        """
        if self._call is None:
            self._call = self._build_call()
        self.examples_log = []

        top, _ = self._generate_validated(
            query,
            require_summarization=True,
            allow_subplan=self.max_subplan_depth > 0,
            incoming_vars=frozenset(),
            retrieval_text=query,
            scope="plan",
        )
        if expand and self.max_subplan_depth > 0:
            self._expand(top, depth=0, counter={"nodes": count_nodes(top)})

        issues = validate_expanded_plan(
            top,
            self.registry,
            max_depth=self.max_subplan_depth,
            max_total_nodes=self.max_total_nodes,
            external_inputs=self.external_inputs,
        )
        return top, issues


# --------------------------------------------------------------------------- #
# 6. Execution: memory blackboard + component runners + the executor.
#
# The planner produces a dataflow graph; this section runs it. Storing and
# loading intermediate results is exactly: a step's outputs are written to a flat
# `Memory` keyed by variable name, and a downstream step's inputs are loaded back
# out by those names. Externals (the user query, any runtime injections) live in a
# separate read-only namespace so "a value that is not a preceding step's output"
# is a first-class case, not a special-case hack.
# --------------------------------------------------------------------------- #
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

    def __init__(
        self,
        memory: Memory,
        registry: dict[str, ComponentSpec],
        trace: Optional[list[str]] = None,
    ) -> None:
        self.memory = memory
        self.registry = registry
        self.trace: list[str] = trace if trace is not None else []

    # @staticmethod
    # def load_from(load_path):
    #     _data = ...
    #
    #     return ExecutionContext()  # TODO

    def save_to(self, save_path):
        with open(save_path, "w") as _f_save:
            json.dump({
                "memory": {
                    "_store": self.memory._store,
                    "_external": self.memory._external
                },
                "registry": self.registry,
                "trace": self.trace
            }, fp=_f_save, indent=4, ensure_ascii=False)





# A runner receives the step, its already-resolved inputs (param -> value), and
# the context, and returns a mapping {output_variable_name: value} covering every
# output the step declared. It never touches memory directly -- the executor does
# the storing and loading, which is what keeps the dataflow contract enforceable.
ComponentRunner = Callable[[PlanStep, dict[str, Any], ExecutionContext], dict[str, Any]]


def resolve_inputs(step: PlanStep, memory: Memory) -> dict[str, Any]:
    """Load every input binding of a step into a plain {param: value} kwargs dict.

    This is the "load intermediate results" half: `variable` inputs come out of
    the blackboard, `external` inputs out of the runtime namespace, `const` inputs
    straight from the plan.
    """
    kwargs: dict[str, Any] = {}
    for b in step.inputs:
        if b.source == "variable":
            kwargs[b.param] = memory.load(b.variable)  # type: ignore[arg-type]
        elif b.source == "external":
            kwargs[b.param] = memory.external(b.key)  # type: ignore[arg-type]
        else:  # const
            kwargs[b.param] = b.value
    return kwargs


class PlanExecutor:
    """Runs a validated, expanded plan by walking its DAG in topological order.

    For each concrete step: resolve inputs from memory -> call the component's
    runner -> store the declared outputs back to memory. Subplan steps run their
    sub-plan in the SAME memory (so inherited variables are simply already there),
    then the executor checks the sub-plan produced the outputs the parent promised.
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

    def run(
        self,
        plan: ExperimentPlan,
        external: dict[str, Any],
        *,
        validate: bool = True,
    ) -> Memory:
        """Execute `plan`. `external` MUST include every runtime key the plan reads
        (at minimum ``"query"``). Returns the populated memory."""
        if QUERY_INPUT not in external:
            raise ValueError(f"`external` must include the '{QUERY_INPUT}' key.")
        if validate:
            issues = validate_expanded_plan(
                plan,
                self.registry,
                external_inputs=frozenset(external),
            )
            if issues:
                raise ValueError("Refusing to run an invalid plan:\n  - " + "\n  - ".join(issues))

        memory = Memory(external=external)
        ctx = ExecutionContext(memory=memory, registry=self.registry)
        self._run_scope(plan, ctx)
        return memory

    def _run_scope(self, plan: ExperimentPlan, ctx: ExecutionContext) -> None:
        order = _topological_order(plan)
        if order is None:
            raise ValueError("Cannot execute a cyclic plan scope.")
        by_id = {s.id: s for s in plan.steps}
        for _idx, sid in enumerate(order):
            if self.stop_after is not None and _idx == self.stop_after:
                print(f"Stopping after {self.stop_after} steps (stop_after).")
                return
            print(f"Running step {sid}: {by_id[sid].title}...", flush=True)
            self._run_step(by_id[sid], ctx)
            # TODO: saving/loading this needs to be aligned with caching (entire state needs to be saved)
            with open(os.path.join(self.experiment_dir, "memory.json"), "w") as _f_memory:
                json.dump(ctx.memory.snapshot(), fp=_f_memory, indent=4, ensure_ascii=False)

        print("[Result of last step]")
        for _var_name in by_id[order[-1]].output_names():
            print(f"\t{_var_name}=\n\t{ctx.memory.load(_var_name)}")

    def _run_step(self, step: PlanStep, ctx: ExecutionContext) -> None:
        ctx.trace.append(step.id)

        if step.component == SUBPLAN:
            if step.subplan is None:
                raise ValueError(f"Subplan step '{step.id}' was never expanded.")
            # The sub-plan reads inherited variables straight from the shared
            # blackboard (they are already stored) and writes its outputs there.
            self._run_scope(step.subplan, ctx)
            for name in step.output_names():
                if not ctx.memory.has(name):
                    raise ValueError(
                        f"Subplan step '{step.id}' promised output '{name}', but its "
                        f"sub-plan did not produce it."
                    )
            return

        runner = self.runners.get(step.component)
        if runner is None:
            raise ValueError(f"No runner registered for component '{step.component}'.")

        _inputs_path = os.path.join(self.experiment_dir, f"input_{step.id}.json")
        if os.path.exists(_inputs_path):
            with open(_inputs_path, "r") as _f_inputs:
                kwargs = json.load(_f_inputs)
        else:
            kwargs = resolve_inputs(step, ctx.memory)
            with open(_inputs_path, "w") as _f_inputs:
                json.dump(kwargs, fp=_f_inputs, indent=4, ensure_ascii=False)
        print("Inputs:")
        print(kwargs)

        _result_path = os.path.join(self.experiment_dir, f"result_{step.id}.json")
        if os.path.exists(_result_path):
            print(f"Found cached result at '{_result_path}'...")
            with open(_result_path, "r") as _f_result:
                result = json.load(_f_result)
            print(f"Loaded result!")
        else:
            result = runner(step, kwargs, ctx)
            if not isinstance(result, dict):
                raise TypeError(
                    f"Runner for '{step.component}' (step '{step.id}') must return a dict "
                    f"of output name -> value; got {type(result).__name__}."
                )
            with open(_result_path, "w") as _f_result:
                json.dump(result, fp=_f_result, indent=4, ensure_ascii=False)
        print("Outputs:")
        print(result)

        # Store exactly the declared outputs; a runner that omits one is a bug.
        for name in step.output_names():
            if name not in result:
                raise ValueError(
                    f"Step '{step.id}' ({step.component}) declared output '{name}' but "
                    f"its runner did not return it."
                )
            ctx.memory.store(name, result[name])


QUERY_FILE = "user_query.txt"
PLAN_FILE = "experiment_plan.json"
PLAN_ISSUES_FILE = "plan_issues.json"


def read_query(experiment_dir: str) -> str:
    with open(os.path.join(experiment_dir, QUERY_FILE), "r", encoding="utf-8") as _f:
        return _f.read().strip()


def load_plan(experiment_dir: str) -> Optional[ExperimentPlan]:
    """The experiment's saved plan, or None if it has none."""
    plan_path = os.path.join(experiment_dir, PLAN_FILE)
    if not os.path.exists(plan_path):
        return None
    with open(plan_path, "r", encoding="utf-8") as _f:
        return ExperimentPlan.model_validate(json.load(_f))


def plan_experiment(
    experiment_dir: str,
    *,
    model: str = "openai/gpt-5-mini",
    icl_mode: str = "manual",
    max_subplan_depth: int = 0,
    runs_root: Optional[str] = None,
) -> tuple[ExperimentPlan, list[str]]:
    """Plan the question in ``<experiment_dir>/user_query.txt`` and save the plan
    (experiment_plan.json), its validation issues (plan_issues.json) and the
    in-context examples the planner saw (icl_examples.json).

    ``icl_mode``: "none" | "manual" | "rag". For "rag", the example pool is the
    hand-written examples plus reviewed runs in ``runs_root`` (default: the parent
    of ``experiment_dir``); mark a run as reviewed by creating an empty
    `icl_approved` file in its directory.
    """
    query = read_query(experiment_dir)
    if icl_mode == "manual":
        example_provider = StaticExampleProvider(default_examples())
    elif icl_mode == "rag":
        pool = default_examples() + load_examples_from_runs(
            runs_root or os.path.dirname(os.path.abspath(experiment_dir)), require_marker="icl_approved"
        )
        example_provider = RetrievalExampleProvider(pool, k=2)  # embed=openai_embedder() for dense
    else:
        example_provider = None

    planner = ExperimentPlanner(model=model, max_subplan_depth=max_subplan_depth, example_provider=example_provider)
    print(f"Planning: {query}", flush=True)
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
    stop_after: Optional[int] = None,
    runner_kwargs: Optional[dict[str, Any]] = None,
) -> Memory:
    """Run the saved plan of an experiment. Steps whose ``result_<step>.json``
    exists are loaded from it instead of being run again."""
    plan = load_plan(experiment_dir)
    if plan is None:
        raise FileNotFoundError(f"No {PLAN_FILE} in '{experiment_dir}'. Plan the experiment first.")
    from component_runners import build_runners

    runners = build_runners(experiment_dir=experiment_dir, **(runner_kwargs or {}))  # MirascopeLLM by default
    executor = PlanExecutor(experiment_dir, runners, registry=default_registry(), stop_after=stop_after)
    return executor.run(plan, external={"query": read_query(experiment_dir)})


if __name__ == "__main__":
    load_dotenv()
    # USER_QUERY = "What is the dominant word order in the Slovenian language?"
    # USER_QUERY = "Which grammatical gender is most frequent on nouns?"
    # USER_QUERY = "Write me a chapter about adjectival modifiers in English"
    USER_QUERY = "Which DEPREL value from {advcl, ccomp, xcomp, csubj, acl} is most frequent in the Slovenian language?"
    # USER_QUERY = "Are there any distributional differences that influence the order between the two objects in the Slovenian language, such as the difference in the lexical choice of the ditransitive verb selecting the two objects?"
    EXPERIMENT_DIR = "EXPERIMENT_RUNS/S1-udsavy-Slovenian-gpt-5"
    STOP_AFTER = None  # TODO: debugging limit; None runs the whole plan, otherwise number of steps to run

    os.makedirs(EXPERIMENT_DIR, exist_ok=True)
    with open(os.path.join(EXPERIMENT_DIR, QUERY_FILE), "w") as _f:
        print(USER_QUERY, file=_f, end="")

    if load_plan(EXPERIMENT_DIR) is not None:
        print(f"Found existing plan in '{EXPERIMENT_DIR}'.")
    else:
        plan_experiment(EXPERIMENT_DIR, model="openai/gpt-5", icl_mode="manual", max_subplan_depth=0)
    run_experiment(EXPERIMENT_DIR, stop_after=STOP_AFTER)
