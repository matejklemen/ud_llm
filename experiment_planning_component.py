from __future__ import annotations

import json
import os
from typing import Any, Callable, Literal, Optional
from dotenv import load_dotenv

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema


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
            name="answer_summarization",
            purpose="Write the final natural-language answer for the user.",
            inputs=(
                "Analysed findings, the original query, and the stated assumptions; "
                "ideally also the operationalized spec, selected treebanks and generated code "
                "(for the Method section) and the raw execution results (for example sentences)."
            ),
            produces=(
                "A grounded, readable Markdown answer with sections: Short answer, Explanation, "
                "Corpus evidence (with a small table where possible), and optionally Method and Further reading."
            ),
            limitations="Must not introduce claims unsupported by prior steps.",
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
# 4. The planner: the single LLM touch-point (mirascope v2).
# --------------------------------------------------------------------------- #
_SYSTEM = """\
You are the experiment-planning component of a grammatical-analysis agent that
answers queries using Universal Dependencies (UD) treebanks. Given a query, you
produce a PLAN: a small directed acyclic graph of COARSE, actionable steps, each
assigned to exactly one available executor component.

Rules for a good plan:
1. Every step's `component` MUST be one of the available components listed below.
   Never invent capabilities.
2. Steps are COARSE: aim for 4-8 steps total. A step is one unit a single
   component can execute end-to-end. Do not emit micro-steps.
3. Almost always begin by OPERATIONALIZING the query -- translating fuzzy
   linguistic notions (e.g. "word order", "agreement", "case syncretism") into
   precise, measurable definitions over UD layers (UPOS, FEATS, DEPREL, HEAD).
4. For comparisons, make the comparison structure explicit: define dimensions,
   compute per item (e.g. per language) -- these branches can be parallel and
   share no dependency -- then analyse and compare. Only perform comparisons when asked in the query.
5. DATA FLOW. Wire steps together with named variables, NOT step ids:
   - Each step lists `outputs`: the named variables it writes to memory (unique,
     snake_case names, each with a coarse `type`).
   - Each step lists `inputs`: for every value it consumes, a binding with a
     `source`:
       * "variable": read an earlier step's output. Set `variable` to that
         output's name. (This is how results flow between steps.)
       * "external": read a value supplied when the plan runs. Set `key`. The
         user's question is ALWAYS available as external key "query" -- the first
         step (operationalize) should read it this way, since there is no earlier
         step to take it from.
       * "const": a literal carried in the plan. Set `value` (e.g. a fixed list
         of target languages).
   - Do NOT emit `depends_on`; ordering is inferred from your variable inputs.
   - Put static knobs (not data) in `parameters`; put anything that flows as data
     in `inputs`.
6. Resolve under-specification by STATING ASSUMPTIONS rather than asking the
   user. Unless specified, assume that the query is not interested in all the details, but rather the general scenario.
   Only use `clarification` when a wrong guess would be costly. List genuine uncertainties in `open_questions`.
7. Finish with an `answer_summarization` step that nothing else depends on
   (unless you are expanding a sub-problem, in which case finish with the step
   that yields the required output). It typically consumes the analysis findings
   (variable) and the original "query" (external), and should also consume the
   generated code and the raw execution results (variables) so it can describe the
   method and quote example sentences.
8. Be data-scheme aware: cross-language comparisons are confounded by annotation
   differences, genre, and corpus size -- ensure the analysis step accounts for it.
9. DECOMPOSITION (`subplan`): use it ONLY when a single step is itself a
   non-trivial, multi-step sub-problem that deserves its own plan. It is a
   POSITIVE choice, never a way to avoid deciding. If you are merely unsure which
   component fits a step, DO NOT use `subplan` -- pick the closest concrete
   component, or, if the agent genuinely lacks the needed capability, say so in
   `open_questions` (or use `clarification`). Most plans need no `subplan` at all.
   A subplan step still declares `inputs` (the outside variables its sub-plan may
   read) and `outputs` (the variables its sub-plan must ultimately produce).
{feedback}
Available components:
{registry}

Return a plan for the task below."""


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
    """

    def __init__(
        self,
        model: str = "anthropic/claude-sonnet-4-5",
        registry: Optional[dict[str, ComponentSpec]] = None,
        max_repairs: int = 2,
        max_subplan_depth: int = 2,
        max_total_nodes: int = 30,
        external_inputs: Optional[frozenset[str]] = None,
        format_mode: str = "tool",
        **params: Any,
    ) -> None:
        self.model = model
        self.registry = registry or default_registry()
        self.max_repairs = max_repairs
        self.max_subplan_depth = max_subplan_depth
        self.max_total_nodes = max_total_nodes
        self.external_inputs = frozenset({QUERY_INPUT}) | frozenset(external_inputs or ())
        self.format_mode = format_mode
        self.params = params
        self._call = None  # built lazily so importing this module needs no LLM

    def _build_call(self):
        # Imported here so the module + all non-LLM helpers/tests work with
        # mirascope absent or no API key present.
        from mirascope import llm

        # `llm.format` lets us pin the structured-output MODE ("tool"/"strict"/
        # "json"); it exists in mirascope >= 2.5. On versions that don't expose it
        # we pass the bare model to `format=`, which mirascope also accepts and
        # for which it picks a default mode -- we just lose the mode knob.

        @llm.call(provider="openai", model="gpt-5-nano", response_model=ExperimentPlan, **self.params)
        def planner(task: str, registry: str, feedback: str) -> str:
            return _SYSTEM.format(registry=registry, feedback=feedback) + f"\n\n{task}"

        return planner

    def _generate_validated(
        self,
        task: str,
        *,
        require_summarization: bool,
        allow_subplan: bool,
        incoming_vars: frozenset[str] = frozenset(),
    ) -> tuple[ExperimentPlan, list[str]]:
        """Generate one plan scope with a bounded repair loop (structure + dataflow)."""
        registry_view = self.registry if allow_subplan else _concrete_registry(self.registry)
        registry_text = _registry_text(registry_view)
        feedback = ""
        plan: Optional[ExperimentPlan] = None
        issues: list[str] = []
        for _ in range(self.max_repairs + 1):
            plan = self._call(task, registry_text, feedback)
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

        top, _ = self._generate_validated(
            query,
            require_summarization=True,
            allow_subplan=self.max_subplan_depth > 0,
            incoming_vars=frozenset(),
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
# 5. Execution: memory blackboard + component runners + the executor.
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
    ) -> None:
        self.experiment_dir = experiment_dir
        self.runners = runners
        self.registry = registry or default_registry()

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
            print(f"Running step {sid}: {by_id[sid].title}...")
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


if __name__ == "__main__":
    # print("\n--- To run the real planner (needs mirascope + an API key) ---")
    # print('    planner = ExperimentPlanner(model="anthropic/claude-sonnet-4-5", max_subplan_depth=2)')
    # print('    plan, issues = planner.plan("Compare the word order in Slovenian and French")')
    # print("    assert not issues")
    # print('    memory = PlanExecutor(default_runners()).run(plan, external={"query": "..."})')
    # print('    print(memory.load("final_answer"))')
    load_dotenv()
    USER_QUERY = "What is the dominant word order in the Slovenian language?"
    EXPERIMENT_DIR = "EXPERIMENT_RUNS/debug_new"

    os.makedirs(EXPERIMENT_DIR, exist_ok=True)
    with open(os.path.join(EXPERIMENT_DIR, "user_query.txt"), "w") as _f:
        print(USER_QUERY, file=_f, end="")

    plan_path = os.path.join(EXPERIMENT_DIR, "experiment_plan.json")
    if os.path.exists(plan_path):
        print(f"Found existing plan at '{plan_path}'...")
        with open(os.path.join(EXPERIMENT_DIR, "experiment_plan.json"), "r") as _f:
            _plan_data = json.load(_f)
            plan = ExperimentPlan.model_validate(_plan_data)
        print("Loaded existing plan!")

    else:
        planner = ExperimentPlanner(model="openai/gpt-5-mini", max_subplan_depth=0)
        plan, issues = planner.plan(USER_QUERY)

        if issues:
            print("ISSUES FOUND WITH THE PRODUCED PLAN:")
            print(issues)
        else:
            print("Successfully built an experiment plan!")

        with open(os.path.join(EXPERIMENT_DIR, "experiment_plan.json"), "w") as f_plan:
            json.dump(json.loads(plan.model_dump_json()), fp=f_plan, indent=4, ensure_ascii=False)
        print(f"Saved experiment plan to '{plan_path}'.")

    from component_runners import build_runners
    runners = build_runners(experiment_dir=EXPERIMENT_DIR)  # MirascopeLLM by default; add data_root=..., code_exec={...}, etc.
    executor = PlanExecutor(EXPERIMENT_DIR, runners, registry=default_registry())
    memory = executor.run(plan, external={"query": USER_QUERY})