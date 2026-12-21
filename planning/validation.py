"""Checking and inspecting plans: graph order, structural and data-flow
validation, and a readable rendering. No LLM involved.

    validate_plan(plan, registry)          one scope's structure (components, cycles, size, ...)
    validate_dataflow(plan)                one scope's bindings (every input resolves)
    validate_expanded_plan(plan, registry) the whole tree, incl. sub-plans and budgets
    render_plan(plan)                      a compact human-readable view
"""
from __future__ import annotations

from typing import Optional

from .plan import QUERY_INPUT, ExperimentPlan, InputBinding
from .registry import SUBPLAN, ComponentSpec


def count_nodes(plan: ExperimentPlan) -> int:
    """Total steps in a plan, counting every step inside every (nested) subplan."""
    n = 0
    for s in plan.steps:
        n += 1
        if s.subplan is not None:
            n += count_nodes(s.subplan)
    return n


def topological_order(plan: ExperimentPlan) -> Optional[list[str]]:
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


def terminal_steps(plan: ExperimentPlan) -> set[str]:
    """Steps within one scope that nothing else in that scope depends on."""
    depended_on = {d for s in plan.steps for d in s.depends_on}
    return {s.id for s in plan.steps if s.id not in depended_on}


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

    if topological_order(plan) is None:
        issues.append("Plan contains a dependency cycle.")

    all_components = {s.component for s in steps}
    if require_summarization:
        terminal_components = {s.component for s in steps if s.id in terminal_steps(plan)}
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
                produced_below = all_produced(s.subplan)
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


def all_produced(plan: ExperimentPlan) -> set[str]:
    """Every variable name produced anywhere in a plan tree (subplans included)."""
    names: set[str] = set()
    for s in plan.steps:
        names.update(s.output_names())
        if s.subplan is not None:
            names.update(all_produced(s.subplan))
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
