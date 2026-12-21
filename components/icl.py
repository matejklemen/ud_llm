"""In-context learning (ICL) examples for the LLM-backed components.

Mirrors the planner's ICL design (planning/examples.py),
but is generic over components: an example is "inputs a component was handed
-> the outputs it should produce", tagged with the component it belongs to.
All sources sit behind one interface, :class:`ComponentExampleProvider`:

  * StaticComponentExampleProvider    -- hand-curated good-practice examples;
  * RetrievalComponentExampleProvider -- retrieval-augmented: the k examples from
                                         a pool most similar to the current step;
  * CompositeComponentExampleProvider -- chain providers, e.g. 1 pinned + 2 retrieved.

A component makes its examples available by registering them once, at import
(see components/operationalize/examples.py)::

    register_examples("operationalize", default_operationalize_examples,
                      hint="level of detail, structure, ...", validator=None)

:func:`build_example_provider` then finds them by component name.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence

from .common import as_text as _as_text
from .common import is_code_artifact as _is_code_artifact
from .common import is_dataset_value as _is_dataset_value
from .text_retrieval import DenseIndex as _DenseIndex
from .text_retrieval import TfidfIndex as _TfidfIndex
from .schemas import ExampleUsage

if TYPE_CHECKING:
    from planning import PlanStep

ANY_COMPONENT = "*"  # an example usable by every component


@dataclass
class ComponentExample:
    """One worked example: what a component was handed and what it should return.

    ``inputs`` / ``outputs`` are keyed by the parameter / variable names used in
    the example. Those names are illustrative only: at run time the planner picks
    its own names, and the prompt tells the model to use the step's RETURN_KEYS.
    """

    component: str
    inputs: Dict[str, Any]
    outputs: Dict[str, Any]
    task: str = ""  # the step title/description the example answered (also retrieved on)
    notes: List[str] = field(default_factory=list)  # rendered as "Why this output is good"
    tags: List[str] = field(default_factory=list)  # free-form labels, indexed for retrieval
    source: Optional[str] = None  # provenance, e.g. "<run_dir>#<step_id>"

    def applies_to(self, component: str) -> bool:
        return self.component in (component, ANY_COMPONENT)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ComponentExample":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class ExampleRequest:
    """What a provider retrieves for: the current step, seen through its inputs."""

    component: str
    task: str
    inputs: Dict[str, Any]

    @classmethod
    def from_step(cls, step: "PlanStep", inputs: Dict[str, Any]) -> "ExampleRequest":
        return cls(component=step.component, task=f"{step.title}\n{step.description}", inputs=inputs)


@dataclass(frozen=True)
class RetrievedComponentExample:
    """An example selected for the prompt, plus its similarity (None if not retrieved)."""

    example: ComponentExample
    score: Optional[float] = None


ComponentExampleFilter = Callable[[ComponentExample], bool]


class ComponentExampleProvider(Protocol):
    """Anything that can pick in-context examples for a component step.

    Providers only return examples that apply to ``request.component`` and pass
    ``accept`` (applied BEFORE truncating to k, so filtered-out examples do not
    cost a slot). Results are ordered most-relevant first.
    """

    def get_examples(
        self, request: ExampleRequest, *, accept: Optional[ComponentExampleFilter] = None
    ) -> List[RetrievedComponentExample]: ...


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _inputs_text(inputs: Dict[str, Any], limit: int = 2000) -> str:
    """Retrieval text of a step's inputs (dataset values are left out)."""
    return "\n".join(_as_text(v, limit) for v in inputs.values() if not _is_dataset_value(v))


def _fingerprint(inputs: Dict[str, Any]) -> str:
    """Name-independent identity of a set of input values (param names vary per plan).

    Dataset values are ignored when there is anything else: the same spec run on
    a differently listed treebank set is still the same task (leakage)."""
    values = [v for v in inputs.values() if not _is_dataset_value(v)] or list(inputs.values())
    return _norm(" || ".join(sorted(_as_text(v, 4000) for v in values)))


def _example_key(ex: ComponentExample) -> tuple[str, str]:
    return ex.component, _fingerprint(ex.inputs)


def _eligible_example(
    ex: ComponentExample,
    request: ExampleRequest,
    accept: Optional[ComponentExampleFilter],
    exclude_exact_inputs: bool,
) -> bool:
    if not ex.applies_to(request.component):
        return False
    # Leakage guard: never show the model the "answer" to exactly this task.
    if exclude_exact_inputs and _fingerprint(ex.inputs) == _fingerprint(request.inputs):
        return False
    return accept is None or accept(ex)


class StaticComponentExampleProvider:
    """Manually defined examples, always shown (in order), optionally capped at k."""

    def __init__(
        self,
        examples: Sequence[ComponentExample],
        k: Optional[int] = None,
        *,
        exclude_exact_inputs: bool = True,
    ) -> None:
        self.examples = list(examples)
        self.k = k
        self.exclude_exact_inputs = exclude_exact_inputs

    def get_examples(
        self, request: ExampleRequest, *, accept: Optional[ComponentExampleFilter] = None
    ) -> List[RetrievedComponentExample]:
        hits = [
            RetrievedComponentExample(ex)
            for ex in self.examples
            if _eligible_example(ex, request, accept, self.exclude_exact_inputs)
        ]
        return hits if self.k is None else hits[: self.k]


# ---- Retrieval backends ---------------------------------------------------- #
# Dense retrieval uses any `Embedder` (an object with `.embed(texts)`, e.g.
# OpenAIEmbedder, or a plain callable texts -> vectors such as the planner's
# `OpenAIEmbedder()`). Without one, a dependency-free TF-IDF index is used,
# which is good enough for small, hand-reviewed pools.
def default_example_index_text(ex: ComponentExample) -> str:
    """What a pool example is indexed on: its inputs, its task and its tags."""
    return "\n".join([_inputs_text(ex.inputs), ex.task, " ".join(ex.tags)])


def default_request_text(request: ExampleRequest) -> str:
    """What the current step is matched on: its inputs and its task."""
    return "\n".join([_inputs_text(request.inputs), request.task])


class RetrievalComponentExampleProvider:
    """Retrieval-augmented example selection over a pool of :class:`ComponentExample`.

    Parameters
    ----------
    examples:
        The pool. It may mix components; only examples applying to the requested
        component are returned. Sources: hand-written examples, reviewed past runs
        (:func:`load_component_examples_from_runs`), a JSONL file
        (:func:`load_component_examples`), or any mix.
    k:
        How many examples to return.
    embedder:
        Optional dense embedder; TF-IDF (unigrams + bigrams) is used if omitted.
        The pool is indexed once, lazily, and re-indexed only after :meth:`add`.
    min_score:
        Drop examples below this similarity (an irrelevant example can hurt more
        than no example). None keeps the top-k regardless.
    exclude_exact_inputs:
        Never return an example whose input values equal the current step's.
        Essential when the pool holds past runs and you evaluate on the same queries.
    index_text / request_text:
        Override what is embedded on each side (e.g. for components whose inputs
        are large result tables, embed only the spec or the query).
    """

    def __init__(
        self,
        examples: Sequence[ComponentExample],
        k: int = 2,
        *,
        embedder: Any = None,
        min_score: Optional[float] = None,
        exclude_exact_inputs: bool = True,
        index_text: Callable[[ComponentExample], str] = default_example_index_text,
        request_text: Callable[[ExampleRequest], str] = default_request_text,
    ) -> None:
        self.examples = list(examples)
        self.k = k
        self.embedder = embedder
        self.min_score = min_score
        self.exclude_exact_inputs = exclude_exact_inputs
        self.index_text = index_text
        self.request_text = request_text
        self._index: Any = None

    def add(self, examples: Sequence[ComponentExample]) -> None:
        self.examples.extend(examples)
        self._index = None  # rebuild lazily

    def _get_index(self) -> Any:
        if self._index is None:
            texts = [self.index_text(ex) for ex in self.examples]
            self._index = _DenseIndex(texts, self.embedder) if self.embedder else _TfidfIndex(texts)
        return self._index

    def get_examples(
        self, request: ExampleRequest, *, accept: Optional[ComponentExampleFilter] = None
    ) -> List[RetrievedComponentExample]:
        if self.k <= 0 or not any(ex.applies_to(request.component) for ex in self.examples):
            return []
        scores = self._get_index().scores(self.request_text(request))
        out: List[RetrievedComponentExample] = []
        for i in sorted(range(len(self.examples)), key=lambda j: scores[j], reverse=True):
            if self.min_score is not None and scores[i] < self.min_score:
                break
            ex = self.examples[i]
            if not _eligible_example(ex, request, accept, self.exclude_exact_inputs):
                continue
            out.append(RetrievedComponentExample(ex, round(float(scores[i]), 4)))
            if len(out) >= self.k:
                break
        return out


class CompositeComponentExampleProvider:
    """Chain providers (e.g. pinned manual examples first, then retrieved ones).

    Later providers never return an example an earlier one already chose (same
    component and same input values), so a retriever fills its k slots with
    genuinely new examples.
    """

    def __init__(self, providers: Sequence[ComponentExampleProvider], k: Optional[int] = None) -> None:
        self.providers = list(providers)
        self.k = k

    def get_examples(
        self, request: ExampleRequest, *, accept: Optional[ComponentExampleFilter] = None
    ) -> List[RetrievedComponentExample]:
        seen: set = set()
        out: List[RetrievedComponentExample] = []

        def fresh(ex: ComponentExample) -> bool:
            return _example_key(ex) not in seen and (accept is None or accept(ex))

        for p in self.providers:
            for hit in p.get_examples(request, accept=fresh):
                seen.add(_example_key(hit.example))
                out.append(hit)
        return out if self.k is None else out[: self.k]


# ---- Rendering, persistence, harvesting ------------------------------------ #
# What each component's examples are meant to teach (shown in the examples header).
# Filled by register_examples(..., hint=...).
ICL_PRACTICE_HINTS: Dict[str, str] = {}
_DEFAULT_PRACTICE_HINT = "level of detail, structure, faithfulness to the inputs"


def _render_example_value(value: Any, limit: int) -> str:
    """Render one example input/output; code artifacts get their source fenced
    (a JSON-escaped source string is close to unreadable for the model)."""
    if not _is_code_artifact(value):
        return _as_text(value, limit)
    meta = {k: v for k, v in value.items() if k != "source"}
    source = value["source"].strip("\n")
    if len(source) > 2 * limit:
        source = source[: 2 * limit] + "\n# … [truncated]"
    return f"{_as_text(meta, limit)}\nsource:\n```python\n{source}\n```"


def render_component_examples(
    hits: Sequence[RetrievedComponentExample], *, component: str, value_limit: int = 4000
) -> str:
    """Prompt block for the selected examples ('' when there are none)."""
    if not hits:
        return ""
    hint = ICL_PRACTICE_HINTS.get(component, _DEFAULT_PRACTICE_HINT)
    header = (
        f"WORKED EXAMPLES of good '{component}' outputs for OTHER tasks. They illustrate "
        f"good practice ({hint}). "
        "Reuse their patterns where they fit, but derive all content from YOUR inputs. "
        "Their input/output names are illustrative only: your reply must use exactly the "
        "RETURN_KEYS requested for your step below."
    )
    if any(_is_code_artifact(v) for h in hits for v in h.example.outputs.values()):
        header += (
            " Example code is shown in fenced blocks; reply in exactly the format required below."
        )
    parts = [header]
    # Providers return best-first; show the most relevant example LAST, i.e. nearest
    # to the task, where it has the most influence (same convention as the planner).
    for n, hit in enumerate(reversed(list(hits)), 1):
        ex = hit.example
        block = [f"### Example {n}"]
        if ex.task:
            block.append(f"Task:\n{ex.task}")
        block.append("Inputs:")
        block += [f"- `{name}`:\n{_render_example_value(v, value_limit)}" for name, v in ex.inputs.items()]
        block.append("Output:")
        block += [f"- `{name}`:\n{_render_example_value(v, value_limit)}" for name, v in ex.outputs.items()]
        if ex.notes:
            block.append("Why this output is good:")
            block += [f"  - {note}" for note in ex.notes]
        parts.append("\n".join(block))
    parts.append("(End of examples.)")
    return "\n\n".join(parts) + "\n\n"


def save_component_examples(examples: Sequence[ComponentExample], path: str) -> None:
    """Write examples as JSONL (one example per line)."""
    with open(path, "w", encoding="utf-8") as fh:
        for ex in examples:
            print(json.dumps(ex.to_dict(), ensure_ascii=False, default=str), file=fh)


def load_component_examples(path: str) -> List[ComponentExample]:
    """Read examples from JSONL, or from a JSON file holding a list of examples."""
    with open(path, "r", encoding="utf-8") as fh:
        if path.endswith(".jsonl"):
            return [ComponentExample.from_dict(json.loads(line)) for line in fh if line.strip()]
        return [ComponentExample.from_dict(d) for d in json.load(fh)]


def _iter_plan_steps(plan: Dict[str, Any]):
    """All steps of a serialised plan, including those of expanded sub-plans."""
    for step in plan.get("steps", []) or []:
        yield step
        if isinstance(step.get("subplan"), dict):
            yield from _iter_plan_steps(step["subplan"])


def load_component_examples_from_runs(
    runs_root: str,
    component: str,
    *,
    require_marker: Optional[str] = "icl_approved_{component}",
    notes_file: str = "icl_notes_{component}.txt",
    validate: Optional[Callable[[ComponentExample], List[str]]] = None,
) -> List[ComponentExample]:
    """Harvest a retrieval pool for one component from past experiment directories.

    For every ``<runs_root>/<run>/experiment_plan.json``, each step using
    ``component`` whose ``input_<id>.json`` and ``result_<id>.json`` exist (the
    executor's caches) becomes an example. A run executing without errors does
    not make its outputs GOOD, so by default only runs containing the marker file
    ``icl_approved_<component>`` are used (create that empty file once you have
    reviewed the output; pass ``require_marker=None`` to take everything).
    Optional ``<run>/icl_notes_<component>.txt`` lines become the example's notes.
    ``validate`` (default: DEFAULT_EXAMPLE_VALIDATORS[component], if any) returns
    a list of problems; examples with problems are skipped, with a message.
    """
    validate = validate or DEFAULT_EXAMPLE_VALIDATORS.get(component)
    out: List[ComponentExample] = []
    if not os.path.isdir(runs_root):
        return out
    marker = require_marker.format(component=component) if require_marker else None
    notes_name = notes_file.format(component=component)
    for name in sorted(os.listdir(runs_root)):
        run = os.path.join(runs_root, name)
        plan_path = os.path.join(run, "experiment_plan.json")
        if not os.path.isfile(plan_path):
            continue
        if marker and not os.path.exists(os.path.join(run, marker)):
            continue
        try:
            with open(plan_path, "r", encoding="utf-8") as fh:
                plan = json.load(fh)
        except (OSError, ValueError):
            continue
        notes: List[str] = []
        notes_path = os.path.join(run, notes_name)
        if os.path.isfile(notes_path):
            with open(notes_path, "r", encoding="utf-8") as fh:
                notes = [ln.strip() for ln in fh if ln.strip()]
        for step in _iter_plan_steps(plan):
            if step.get("component") != component or not step.get("id"):
                continue
            in_path = os.path.join(run, f"input_{step['id']}.json")
            res_path = os.path.join(run, f"result_{step['id']}.json")
            if not (os.path.isfile(in_path) and os.path.isfile(res_path)):
                continue
            try:
                with open(in_path, "r", encoding="utf-8") as fh:
                    inputs = json.load(fh)
                with open(res_path, "r", encoding="utf-8") as fh:
                    result = json.load(fh)
            except (OSError, ValueError):
                continue
            declared = [o.get("name") for o in step.get("outputs", []) or []]
            outputs = {n: result[n] for n in declared if n in result} or result
            example = ComponentExample(
                component=component,
                inputs=inputs,
                outputs=outputs,
                task=f"{step.get('title', '')}\n{step.get('description', '')}".strip(),
                notes=notes,
                source=f"{run}#{step['id']}",
            )
            problems = validate(example) if validate else []
            if problems:
                print(f"\tICL: skipping {example.source}: {'; '.join(problems)}")
                continue
            out.append(example)
    return out


def select_examples(
    request: ExampleRequest,
    provider: ComponentExampleProvider,
    *,
    step_id: str = "",
    experiment_dir: Optional[str] = None,
) -> List[RetrievedComponentExample]:
    """Pick examples for one step and log the choice to ``icl_<step_id>.json``.

    A failing provider (e.g. the embedding API is down) degrades to no examples
    with a warning instead of failing the step.
    """
    try:
        hits = provider.get_examples(request)
    except Exception as e:  # noqa: BLE001
        print(f"\tICL: example selection failed for step '{step_id}' ({e!r}); continuing without examples.")
        hits = []
    print(f"\tICL: {len(hits)} example(s) for '{request.component}' step '{step_id}'.")
    if experiment_dir:
        log = [
            {"score": h.score, "source": h.example.source, "task": h.example.task, "inputs": h.example.inputs}
            for h in hits
        ]
        with open(os.path.join(experiment_dir, f"icl_{step_id}.json"), "w", encoding="utf-8") as fh:
            json.dump(log, fh, indent=4, ensure_ascii=False, default=str)
    return hits


def examples_used(hits: Sequence[RetrievedComponentExample]) -> List[ExampleUsage]:
    """What was shown, for results and logs."""
    return [ExampleUsage(source=h.example.source, task=h.example.task, score=h.score) for h in hits]


def icl_prompt_block(
    step: "PlanStep",
    inputs: Dict[str, Any],
    provider: ComponentExampleProvider,
    *,
    experiment_dir: Optional[str] = None,
) -> str:
    """Select examples for a plan step, log the choice, and render the prompt block."""
    hits = select_examples(
        ExampleRequest.from_step(step, inputs), provider, step_id=step.id, experiment_dir=experiment_dir
    )
    return render_component_examples(hits, component=step.component)


# ---- Registry: each component's own examples, hint and validator ----------- #
# Default manual examples per component (used by build_example_provider).
DEFAULT_COMPONENT_EXAMPLES: Dict[str, Callable[[], List[ComponentExample]]] = {}
# Checks applied to harvested examples (load_component_examples_from_runs).
DEFAULT_EXAMPLE_VALIDATORS: Dict[str, Callable[[ComponentExample], List[str]]] = {}


def register_examples(
    component: str,
    examples: Callable[[], List[ComponentExample]],
    *,
    hint: Optional[str] = None,
    validator: Optional[Callable[[ComponentExample], List[str]]] = None,
) -> None:
    """Make a component's hand-written examples (and optionally the practice hint
    shown above them and a validator for harvested examples) known to ICL."""
    DEFAULT_COMPONENT_EXAMPLES[component] = examples
    if hint:
        ICL_PRACTICE_HINTS[component] = hint
    if validator:
        DEFAULT_EXAMPLE_VALIDATORS[component] = validator


ICLMode = Literal["none", "manual", "rag", "manual+rag"]


def build_example_provider(
    component: str,
    mode: ICLMode = "manual",
    *,
    manual: Optional[Sequence[ComponentExample]] = None,
    pool: Sequence[ComponentExample] = (),
    runs_root: Optional[str] = None,
    require_marker: Optional[str] = "icl_approved_{component}",
    k: int = 2,
    manual_k: Optional[int] = None,
    embedder: Any = None,
    min_score: Optional[float] = None,
) -> Optional[ComponentExampleProvider]:
    """One-call construction of a provider for ``component``.

    mode:
      * "none"       -> None (no examples);
      * "manual"     -> all manual examples (capped at ``manual_k``);
      * "rag"        -> retrieve ``k`` examples from manual + pool + harvested runs;
      * "manual+rag" -> manual examples pinned first, then ``k`` retrieved from
                        pool + harvested runs (never duplicating a manual one).
    ``manual`` defaults to DEFAULT_COMPONENT_EXAMPLES[component]; ``runs_root``
    adds reviewed past runs via :func:`load_component_examples_from_runs`.
    """
    if mode == "none":
        return None
    if manual is None:
        manual = DEFAULT_COMPONENT_EXAMPLES.get(component, lambda: [])()
    manual = list(manual)
    retrieved_pool = list(pool)
    if runs_root:
        retrieved_pool += load_component_examples_from_runs(runs_root, component, require_marker=require_marker)

    if mode == "manual":
        return StaticComponentExampleProvider(manual, k=manual_k)
    if mode == "rag":
        return RetrievalComponentExampleProvider(manual + retrieved_pool, k=k, embedder=embedder, min_score=min_score)
    if mode == "manual+rag":
        return CompositeComponentExampleProvider(
            [
                StaticComponentExampleProvider(manual, k=manual_k),
                RetrievalComponentExampleProvider(retrieved_pool, k=k, embedder=embedder, min_score=min_score),
            ]
        )
    raise ValueError(f"Unknown ICL mode {mode!r}; expected one of 'none', 'manual', 'rag', 'manual+rag'.")
