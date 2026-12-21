"""The component registry: what the planner may hand work off to.

Each concrete component describes itself in ``components/<name>/spec.py``; the
registry collects those descriptions (plus the planner's own ``subplan``
pseudo-component) into the menu rendered into the planner prompt. The menu is
data, not an enum: the components a plan may use are exactly the registry's keys.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from components.answer_summarization import SPEC as ANSWER_SUMMARIZATION_SPEC
from components.clarification import NAME as CLARIFICATION
from components.clarification import SPEC as CLARIFICATION_SPEC
from components.code_execution import SPEC as CODE_EXECUTION_SPEC
from components.code_generation import SPEC as CODE_GENERATION_SPEC
from components.dataset_selection import SPEC as DATASET_SELECTION_SPEC
from components.further_reading import SPEC as FURTHER_READING_SPEC
from components.operationalize import SPEC as OPERATIONALIZE_SPEC
from components.result_analysis import SPEC as RESULT_ANALYSIS_SPEC
from components.visualization import SPEC as VISUALIZATION_SPEC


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


def default_registry() -> dict[str, ComponentSpec]:
    """The standard component menu for a UD-treebank analysis agent.

    Add/replace entries to teach the planner about new capabilities.
    """
    specs = [
        ComponentSpec(**OPERATIONALIZE_SPEC),  # defined in components/operationalize/spec.py
        ComponentSpec(**DATASET_SELECTION_SPEC),  # defined in components/dataset_selection/spec.py
        ComponentSpec(**CODE_GENERATION_SPEC),  # defined in components/code_generation/spec.py
        ComponentSpec(**CODE_EXECUTION_SPEC),  # defined in components/code_execution/spec.py
        ComponentSpec(**RESULT_ANALYSIS_SPEC),  # defined in components/result_analysis/spec.py
        ComponentSpec(**VISUALIZATION_SPEC),  # defined in components/visualization/spec.py
        ComponentSpec(**ANSWER_SUMMARIZATION_SPEC),  # defined in components/answer_summarization/spec.py
        ComponentSpec(**FURTHER_READING_SPEC),  # defined in components/further_reading/spec.py
        ComponentSpec(**CLARIFICATION_SPEC),  # defined in components/clarification/spec.py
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


def registry_without_clarification(registry: dict[str, ComponentSpec]) -> dict[str, ComponentSpec]:
    """The component menu when clarification is turned off: no `clarification`
    component, and no hint pointing to it in the other descriptions."""
    hint = " (or use `clarification`)"
    return {
        name: spec.model_copy(update={f: getattr(spec, f).replace(hint, "") for f in ("purpose", "limitations")})
        for name, spec in registry.items()
        if name != CLARIFICATION
    }


def concrete_registry(registry: dict[str, ComponentSpec]) -> dict[str, ComponentSpec]:
    """Registry view without the `subplan` component (used at max depth)."""
    return {k: v for k, v in registry.items() if k != SUBPLAN}


def registry_text(registry: dict[str, ComponentSpec]) -> str:
    """The component menu as shown in the planner prompt."""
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
