"""In-context learning (ICL) examples for the planner.

Worked examples ("query -> good plan") are injected into the planner prompt.
All sources sit behind one tiny interface, `ExampleProvider`:
  * StaticExampleProvider    -- a fixed, hand-curated set of good-practice plans;
  * RetrievalExampleProvider -- retrieval-augmented: choose the k examples from a
                                (possibly large) pool most similar to the task;
  * CompositeExampleProvider -- chain providers, e.g. 1 pinned + 2 retrieved.

Every example carries a `scope`: top-level plans ("plan") and sub-plan fragments
("subplan") obey different rules (e.g. only top-level plans end in
answer_summarization), so they are never mixed up in the prompt.

The hand-written examples themselves are in default_examples.py.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Optional, Protocol

from pydantic import BaseModel, Field, model_validator

from components.text_retrieval import DenseIndex, TfidfIndex

from .plan import QUERY_INPUT, ExperimentPlan
from .registry import ComponentSpec, default_registry
from .validation import render_plan, validate_dataflow, validate_expanded_plan, validate_plan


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


# ---- Retrieval ------------------------------------------------------------- #
# `embed` is any embedder (an object with .embed(texts), e.g. OpenAIEmbedder(), or
# a callable texts -> vectors, e.g. SentenceTransformer(...).encode). Without one,
# a dependency-free TF-IDF index is used, which is good enough for small pools.
# Both indexes are shared with the components' ICL (components/text_retrieval.py).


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
        embed: Any = None,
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
        self._index: Optional[TfidfIndex | DenseIndex] = None

    def add(self, examples: Iterable[PlanExample]) -> None:
        self.examples.extend(examples)
        self._index = None  # rebuild lazily

    def _get_index(self) -> TfidfIndex | DenseIndex:
        if self._index is None:
            texts = [self.index_text(ex) for ex in self.examples]
            self._index = DenseIndex(texts, self.embed) if self.embed else TfidfIndex(texts)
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
    # Show `parameters` the way the LLM must emit it (a JSON string, see _PARAMETERS_SCHEMA).
    for step in data.get("steps", []):
        step["parameters"] = json.dumps(step.get("parameters") or {}, ensure_ascii=False)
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
