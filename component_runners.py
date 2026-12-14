from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence

from tqdm import tqdm

from system_settings import load_prompt

if TYPE_CHECKING:  # keep this module importable without the planner present
    from experiment_planning_component import ExecutionContext, PlanStep

# A runner takes (step, resolved_inputs, ctx) and returns {output_name: value}.
ComponentRunner = Callable[["PlanStep", Dict[str, Any], "ExecutionContext"], Dict[str, Any]]

DEFAULT_MODEL = "openai/gpt-5"

__all__ = [
    "ComponentRunner",
    "LLMClient",
    "MirascopeLLM",
    "ClarificationRequested",
    "RunnerError",
    "CodeExecutionError",
    "make_operationalize_runner",
    "make_code_generation_runner",
    "make_result_analysis_runner",
    "make_answer_summarization_runner",
    "make_visualization_runner",
    "make_clarification_runner",
    "make_dataset_selection_runner",
    "make_code_execution_runner",
    "Embedder",
    "OpenAIEmbedder",
    "make_further_reading_runner",
    "build_runners",
    "load_treebanks",
    # in-context learning
    "ComponentExample",
    "ExampleRequest",
    "RetrievedComponentExample",
    "ComponentExampleProvider",
    "StaticComponentExampleProvider",
    "RetrievalComponentExampleProvider",
    "CompositeComponentExampleProvider",
    "render_component_examples",
    "save_component_examples",
    "load_component_examples",
    "load_component_examples_from_runs",
    "default_operationalize_examples",
    "default_code_generation_examples",
    "validate_code_generation_example",
    "DEFAULT_EXAMPLE_VALIDATORS",
    "ICL_PRACTICE_HINTS",
    "DEFAULT_COMPONENT_EXAMPLES",
    "ICL_SUPPORTED_COMPONENTS",
    "build_example_provider",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class RunnerError(RuntimeError):
    """A runner could not fulfil its contract (e.g. malformed model output)."""


class CodeExecutionError(RunnerError):
    """Running generated code failed at the harness level (not just a non-zero exit)."""


class ClarificationRequested(Exception):
    """Raised by the clarification runner to pause execution for user input.

    Carries the generated ``question`` and the ``step_id`` so the caller can ask
    the user, then re-run supplying the answer (typically as an external input).
    Suppress the pause by passing a ``handler`` to :func:`make_clarification_runner`.
    """

    def __init__(self, question: str, step_id: str, candidates: Optional[List[str]] = None) -> None:
        super().__init__(question)
        self.question = question
        self.step_id = step_id
        self.candidates = candidates or []


# --------------------------------------------------------------------------- #
# LLM backend (injectable). Default mirrors the planner's mirascope v2 usage.
# --------------------------------------------------------------------------- #
class LLMClient(Protocol):
    """Minimal text-in/text-out interface the LLM runners depend on."""

    def complete(self, system: str, user: str) -> str: ...


class MirascopeLLM:
    """Default backend: one mirascope v2 ``llm.call`` returning plain text.

    Lazily imports mirascope on first use, so importing this module needs neither
    mirascope nor an API key. Swap in your own object with a ``complete`` method
    to use a different backend.
    """

    def __init__(self, model: str = DEFAULT_MODEL, **params: Any) -> None:
        self.model = model
        self.params = params
        self._call = None

    def _build(self):
        from mirascope import llm  # lazy

        provider, _, name = self.model.partition("/")
        if not name:  # bare model name -> assume OpenAI
            provider, name = "openai", provider

        @llm.call(provider=provider, model=name, **self.params)
        def _run(system: str, user: str) -> str:
            return f"{system}\n\n{user}"

        return _run

    def complete(self, system: str, user: str) -> str:
        if self._call is None:
            self._call = self._build()
        resp = self._call(system, user)
        # mirascope response: prefer .content, fall back to str().
        text = getattr(resp, "content", None)
        return text if isinstance(text, str) else str(resp)

# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _spec_for(step: "PlanStep", ctx: "ExecutionContext") -> Any:
    reg = getattr(ctx, "registry", {}) or {}
    return reg.get(step.component)


def _role_prompt(step: "PlanStep", ctx: "ExecutionContext") -> str:
    """The opening of every component's system prompt (SYSTEM_SETTINGS/component_role.txt)."""
    purpose, limits = _purpose_and_limits(step, ctx)
    return load_prompt("component_role", component=step.component, purpose=purpose, limitations=limits)


def _purpose_and_limits(step: "PlanStep", ctx: "ExecutionContext") -> tuple[str, str]:
    spec = _spec_for(step, ctx)
    purpose = getattr(spec, "purpose", "") or f"the '{step.component}' component"
    limits = getattr(spec, "limitations", "") or "none stated"
    return purpose, limits


def _as_text(value: Any, limit: int = 20000) -> str:
    """Render an input value for a prompt: JSON where possible, truncated if huge."""
    if isinstance(value, str):
        s = value
    else:
        try:
            s = json.dumps(value, ensure_ascii=False, default=str, indent=2)
        except Exception:
            s = repr(value)
    if len(s) > limit:
        s = s[:limit] + f"\n… [truncated, {len(s)} chars total]"
    return s


def _format_inputs(step: "PlanStep", inputs: Dict[str, Any]) -> str:
    if not inputs:
        return "(this step takes no inputs)"
    src_of = {b.param: b for b in step.inputs}
    lines = []
    for name, value in inputs.items():
        b = src_of.get(name)
        if b is None:
            origin = ""
        elif b.source == "variable":
            origin = f" [from variable '{b.variable}']"
        elif b.source == "external":
            origin = f" [from runtime input '{b.key}']"
        else:
            origin = " [constant]"
        lines.append(f"### input `{name}`{origin}\n{_as_text(value)}")
    return "\n\n".join(lines)


def _format_outputs(step: "PlanStep") -> str:
    lines = []
    for o in step.outputs:
        desc = f" — {o.description}" if getattr(o, "description", "") else ""
        lines.append(f'- "{o.name}" (type: {o.type}){desc}')
    return "\n".join(lines) if lines else "- (no outputs declared)"


def _output_names(step: "PlanStep") -> List[str]:
    return [o.name for o in step.outputs]


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from a model reply, tolerating code fences / prose."""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t).strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fall back to the outermost {...} span.
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = json.loads(t[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise RunnerError("Model reply did not contain a JSON object.")


def _looks_reportish(o: Any) -> bool:
    blob = f"{getattr(o, 'type', '')} {getattr(o, 'name', '')}".lower()
    return any(k in blob for k in ("report", "log", "error", "exec", "trace", "diagnostic"))


def _route_outputs(step: "PlanStep", *, result: Any, report: Any = None) -> Dict[str, Any]:
    """Assign a computed ``result`` (and optional ``report``) onto declared outputs.

    Report-typed outputs (type/name mentioning report/log/error/exec) get
    ``report``; everything else gets ``result``. Every declared output is filled.
    """
    assigned: Dict[str, Any] = {}
    for o in step.outputs:
        if report is not None and _looks_reportish(o):
            assigned[o.name] = report
        else:
            assigned[o.name] = result
    for o in step.outputs:  # safety net: never leave one unset
        assigned.setdefault(o.name, result if result is not None else report)
    return assigned


def _find_input(
    inputs: Dict[str, Any],
    *,
    prefer_params: Sequence[str] = (),
    predicate: Optional[Callable[[Any], bool]] = None,
) -> Any:
    """Locate one input by preferred param name, else by a value predicate."""
    for name in prefer_params:
        if name in inputs:
            return inputs[name]
    if predicate is not None:
        for value in inputs.values():
            if predicate(value):
                return value
    return None


# --------------------------------------------------------------------------- #
# In-context learning (ICL) examples for the LLM-backed components.
#
# Mirrors the planner's ICL design (section 4 of experiment_planning_component),
# but is generic over components: an example is "inputs a component was handed
# -> the outputs it should produce", tagged with the component it belongs to.
# All sources sit behind one interface, `ComponentExampleProvider`:
#   * StaticComponentExampleProvider    -- hand-curated good-practice examples;
#   * RetrievalComponentExampleProvider -- retrieval-augmented: the k examples from
#                                          a pool most similar to the current step;
#   * CompositeComponentExampleProvider -- chain providers, e.g. 1 pinned + 2 retrieved.
# `_llm_component` accepts any provider, so enabling ICL for another component is:
#   1. write `default_<component>_examples()` and register it in
#      DEFAULT_COMPONENT_EXAMPLES,
#   2. give `make_<component>_runner` an `example_provider` argument and forward it
#      to `_llm_component`,
#   3. add the component name to ICL_SUPPORTED_COMPONENTS,
#   4. optionally: a prompt hint (ICL_PRACTICE_HINTS) and a validator for
#      harvested examples (DEFAULT_EXAMPLE_VALIDATORS).
# --------------------------------------------------------------------------- #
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


def _is_dataset_value(value: Any) -> bool:
    """A treebank-selection / corpus value: data the step operates on, not
    what it is about, so it is noise for retrieval."""
    if isinstance(value, dict):
        return "treebanks" in value or "treebank_data" in value
    if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
        return all("treebank_data" in x or "path" in x for x in value)
    return False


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
# `openai_embedder()`). Without one, a dependency-free TF-IDF index is used,
# which is good enough for small, hand-reviewed pools.
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    "a an the of in on at to for and or is are be been what which how does do did "
    "with by from as that this it its than vs versus there their language languages".split()
)


def _tokens(text: str) -> List[str]:
    toks = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]  # unigrams + bigrams


class _TfidfIndex:
    def __init__(self, texts: List[str]) -> None:
        docs = [Counter(_tokens(t)) for t in texts]
        n = len(docs)
        df = Counter(tok for d in docs for tok in d)
        self.idf = {tok: math.log((1 + n) / (1 + c)) + 1.0 for tok, c in df.items()}
        self.vecs = [self._weigh(d) for d in docs]

    def _weigh(self, counts: Counter) -> Dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def scores(self, text: str) -> List[float]:
        q = self._weigh(Counter(_tokens(text)))
        return [sum(w * d.get(t, 0.0) for t, w in q.items()) for d in self.vecs]


def _embed_fn(embedder: Any) -> Callable[[List[str]], Sequence[Sequence[float]]]:
    if hasattr(embedder, "embed"):
        return embedder.embed
    if callable(embedder):
        return embedder
    raise TypeError("embedder must have an .embed(texts) method or be callable on a list of texts")


class _DenseIndex:
    def __init__(self, texts: List[str], embedder: Any) -> None:
        self.embed = _embed_fn(embedder)
        self.vecs = [_unit([float(x) for x in v]) for v in self.embed(texts)]

    def scores(self, text: str) -> List[float]:
        q = _unit([float(x) for x in self.embed([text])[0]])
        return [sum(a * b for a, b in zip(q, v)) for v in self.vecs]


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
ICL_PRACTICE_HINTS: Dict[str, str] = {
    "operationalize": "level of detail, structure, use of UD fields, explicitness",
    "code_generation": (
        "implementing exactly what the spec says, robust handling of CoNLL-U tokens "
        "(multiword-token ranges and empty nodes have non-integer ids, FEATS may be "
        "missing, DEPREL may carry subtypes), and compliance with the code-artifact "
        "contract. Write the logic YOUR spec asks for; do not carry over example logic "
        "your spec does not require"
    ),
}
_DEFAULT_PRACTICE_HINT = "level of detail, structure, faithfulness to the inputs"


def _is_code_artifact(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("source"), str)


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


def _icl_prompt_block(
    step: "PlanStep",
    inputs: Dict[str, Any],
    provider: ComponentExampleProvider,
    *,
    experiment_dir: Optional[str] = None,
) -> str:
    """Select examples for ``step``, log the choice, and render the prompt block.

    A failing provider (e.g. the embedding API is down) degrades to no examples
    with a warning instead of failing the step.
    """
    request = ExampleRequest.from_step(step, inputs)
    try:
        hits = provider.get_examples(request)
    except Exception as e:  # noqa: BLE001
        print(f"\tICL: example selection failed for step '{step.id}' ({e!r}); continuing without examples.")
        hits = []
    print(f"\tICL: {len(hits)} example(s) for '{step.component}' step '{step.id}'.")
    if experiment_dir:
        log = [
            {"score": h.score, "source": h.example.source, "task": h.example.task, "inputs": h.example.inputs}
            for h in hits
        ]
        with open(os.path.join(experiment_dir, f"icl_{step.id}.json"), "w", encoding="utf-8") as fh:
            json.dump(log, fh, indent=4, ensure_ascii=False, default=str)
    return render_component_examples(hits, component=step.component)


# ---- Hand-written good-practice examples ----------------------------------- #
def default_operationalize_examples() -> List[ComponentExample]:
    """Manually curated examples of good operationalizations.

    The first two match the planner's default example plans (same queries and
    step descriptions), so a manual-ICL planner and runner teach consistent
    habits. Extend/replace for your setting.
    """
    return [
        ComponentExample(
            component="operationalize",
            task=(
                "Operationalize subject omission\n"
                "Define the unit (finite clauses headed by VERB/AUX with VerbForm=Fin) "
                "and the measure (share without an overt subject dependent)."
            ),
            inputs={"query": "How often are subject pronouns omitted in Italian?"},
            outputs={
                "prodrop_spec": (
                    "Phenomenon: subject omission (pro-drop), i.e. a finite clause whose predicate has no overt subject. "
                    "1. Clause unit: a predicate token P that is either a VERB with VerbForm=Fin in FEATS, or any token "
                    "with a dependent whose DEPREL (universal part, before ':') is aux or cop and which carries "
                    "VerbForm=Fin (periphrastic and copular clauses are counted once, at their predicate). "
                    "2. P has an overt subject if it has a dependent whose DEPREL universal part is nsubj or csubj "
                    "(so nsubj:pass etc. are included); otherwise the subject is omitted. "
                    "3. If P has DEPREL conj and no own subject, label it 'shared_subject' rather than 'omitted', "
                    "because basic UD attaches a shared subject only to the first conjunct. "
                    "4. Measure: omission_rate = omitted / (omitted + overt), per treebank; shared_subject is "
                    "reported but excluded from the denominator. "
                    'Output schema: {"<treebank_id>": {"overt": int, "omitted": int, "shared_subject": int, '
                    '"omission_rate": float}}.'
                )
            },
            tags=["single-language", "morphosyntax", "frequency", "subject", "pro-drop"],
            notes=[
                "Separates the unit of analysis from the measure, each defined over concrete UD fields.",
                "Handles a known annotation pitfall (shared subjects in coordination) instead of ignoring it.",
                "States an exact denominator, so the rate is reproducible.",
                "Ends with an explicit output schema that code generation can implement directly.",
            ],
        ),
        ComponentExample(
            component="operationalize",
            task=(
                "Operationalize adjective position\n"
                "Define attributive adjectives over UD and the measure (share placed before vs after "
                "the head noun); the comparison dimension is language."
            ),
            inputs={"query": "Do Spanish and German differ in where adjectives are placed relative to nouns?"},
            outputs={
                "adj_spec": (
                    "Phenomenon: position of attributive adjectives relative to their head noun. "
                    "1. Target tokens: every token A with UPOS ADJ and DEPREL amod (including subtypes) whose HEAD "
                    "token H has UPOS NOUN; predicative adjectives are excluded by construction. "
                    "2. Skip multiword-token ranges and empty nodes (non-integer ids). "
                    "3. A is 'prenominal' if its id is smaller than H's id, otherwise 'postnominal'. "
                    "4. Comparison dimension: language; compute everything separately per language. "
                    "5. Measure: counts and shares of prenominal and postnominal tokens; additionally keep the "
                    "10 most frequent LEMMAs per position to expose lexically restricted exceptions. "
                    'Output schema: {"<language>": {"prenominal": int, "postnominal": int, '
                    '"prenominal_share": float, "postnominal_share": float, '
                    '"top_lemmas": {"prenominal": [[lemma, count], ...], "postnominal": [[lemma, count], ...]}}}.'
                )
            },
            tags=["comparison", "word-order", "two-languages", "adjective", "noun phrase"],
            notes=[
                "The comparison dimension is named explicitly and the same measure is applied to each language.",
                "Uses token order (id) rather than linear distance, which is all the question needs.",
                "Keeps raw counts next to shares, so result_analysis can test the difference.",
                "Adds one cheap, informative extra (top lemmas) without over-specifying the phenomenon.",
            ],
        ),
        ComponentExample(
            component="operationalize",
            task=(
                "Operationalize the genitive of negation\n"
                "Define the contexts (negated vs affirmative verbs with a nominal direct object) and the "
                "measure (share of genitive vs accusative objects in each)."
            ),
            inputs={"query": "Is the genitive of negation still obligatory in Polish?"},
            outputs={
                "gen_neg_spec": (
                    "Phenomenon: genitive marking of direct objects under verbal negation. "
                    "1. Target tokens: every token O with DEPREL obj and UPOS NOUN, PROPN or PRON whose FEATS contain "
                    "Case=Gen or Case=Acc, and whose HEAD V has UPOS VERB. "
                    "2. V is 'negated' if it has a dependent with LEMMA 'nie' (typically PART, DEPREL advmod:neg) or "
                    "carries Polarity=Neg itself; otherwise 'affirmative'. "
                    "3. Cross-tabulate polarity (negated, affirmative) by object case (Gen, Acc). "
                    "4. Measure: gen_share = Gen / (Gen + Acc) in each polarity; the affirmative gen_share is the "
                    "baseline for verbs that govern the genitive lexically, so 'obligatory' means a negated gen_share "
                    "close to 1 that is clearly above that baseline. "
                    'Output schema: {"negated": {"Gen": int, "Acc": int, "gen_share": float}, '
                    '"affirmative": {"Gen": int, "Acc": int, "gen_share": float}}.'
                )
            },
            tags=["single-language", "morphology", "case", "negation", "feature"],
            notes=[
                "Turns a vague normative word ('obligatory') into a testable criterion with a baseline.",
                "Lists the concrete FEATS values, DEPREL and LEMMA that identify negation in this language.",
                "Restricts the unit to what the question is about (direct objects), avoiding obl and predicatives.",
            ],
        ),
    ]



# ---- Hand-written code-generation examples --------------------------------- #
# Each example's spec input is the output of the matching operationalize example,
# so the two components' examples form one consistent chain. The sources follow
# the code_generation contract (SYSTEM_SETTINGS/code_generation.txt) and were run on hand-checked CoNLL-U (via `conllu`).
_PRODROP_SOURCE = r'''
SUBJECT_RELS = {"nsubj", "csubj"}
FINITE_MARKER_RELS = {"aux", "cop"}
MAX_EXAMPLES = 3


def _is_word(tok):
    # Multiword-token ranges (1, '-', 2) and empty nodes (1, '.', 1) are not words.
    return isinstance(tok["id"], int)


def _feats(tok):
    return tok.get("feats") or {}


def _rel(tok):
    # Universal part of the relation: 'nsubj:pass' -> 'nsubj'.
    return (tok.get("deprel") or "").split(":")[0]


def _text(sent):
    meta = getattr(sent, "metadata", None) or {}
    return meta.get("text") or " ".join(t["form"] for t in sent if _is_word(t))


def solve(treebanks):
    stats, examples = {}, []
    for tb in treebanks:
        counts = {"overt": 0, "omitted": 0, "shared_subject": 0}
        shown = dict.fromkeys(counts, 0)
        for sent in tb["treebank_data"]:
            words = [t for t in sent if _is_word(t)]
            children = {}
            for t in words:
                children.setdefault(t["head"], []).append(t)
            for pred in words:
                if _rel(pred) in FINITE_MARKER_RELS:
                    continue  # counted at the predicate it attaches to
                deps = children.get(pred["id"], [])
                finite = (pred["upos"] == "VERB" and _feats(pred).get("VerbForm") == "Fin") or any(
                    _rel(d) in FINITE_MARKER_RELS and _feats(d).get("VerbForm") == "Fin" for d in deps
                )
                if not finite:
                    continue
                if any(_rel(d) in SUBJECT_RELS for d in deps):
                    label = "overt"
                elif _rel(pred) == "conj":
                    label = "shared_subject"
                else:
                    label = "omitted"
                counts[label] += 1
                if shown[label] < MAX_EXAMPLES:
                    shown[label] += 1
                    examples.append({
                        "answer": label,
                        "treebank": tb["id"],
                        "sent_id": (getattr(sent, "metadata", None) or {}).get("sent_id"),
                        "text": _text(sent),
                        "target": pred["form"],
                    })
        denom = counts["overt"] + counts["omitted"]
        stats[tb["id"]] = {**counts, "omission_rate": round(counts["omitted"] / denom, 4) if denom else None}
    return {**stats, "examples": examples}
'''

_ADJ_POSITION_SOURCE = r'''
from collections import Counter

POSITIONS = ("prenominal", "postnominal")
MAX_EXAMPLES = 3
TOP_LEMMAS = 10


def _is_word(tok):
    # Multiword-token ranges (1, '-', 2) and empty nodes (1, '.', 1) are not words.
    return isinstance(tok["id"], int)


def _rel(tok):
    return (tok.get("deprel") or "").split(":")[0]


def _text(sent):
    meta = getattr(sent, "metadata", None) or {}
    return meta.get("text") or " ".join(t["form"] for t in sent if _is_word(t))


def solve(treebanks):
    stats, examples = {}, []
    for tb in treebanks:
        counts = Counter()
        lemmas = {p: Counter() for p in POSITIONS}
        shown = Counter()
        for sent in tb["treebank_data"]:
            by_id = {t["id"]: t for t in sent if _is_word(t)}
            for adj in by_id.values():
                if adj["upos"] != "ADJ" or _rel(adj) != "amod":
                    continue
                head = by_id.get(adj["head"])
                if head is None or head["upos"] != "NOUN":
                    continue
                pos = "prenominal" if adj["id"] < head["id"] else "postnominal"
                counts[pos] += 1
                lemmas[pos][adj["lemma"]] += 1
                if shown[pos] < MAX_EXAMPLES:
                    shown[pos] += 1
                    examples.append({
                        "answer": pos,
                        "treebank": tb["id"],
                        "sent_id": (getattr(sent, "metadata", None) or {}).get("sent_id"),
                        "text": _text(sent),
                        "target": f"{adj['form']} {head['form']}" if pos == "prenominal" else f"{head['form']} {adj['form']}",
                    })
        total = sum(counts[p] for p in POSITIONS)
        entry = {p: counts[p] for p in POSITIONS}
        for p in POSITIONS:
            entry[f"{p}_share"] = round(counts[p] / total, 4) if total else None
        entry["top_lemmas"] = {p: [[l, c] for l, c in lemmas[p].most_common(TOP_LEMMAS)] for p in POSITIONS}
        stats[tb["language"]] = entry
    return {**stats, "examples": examples}
'''

_GEN_NEG_SOURCE = r'''
NOMINAL_UPOS = {"NOUN", "PROPN", "PRON"}
CASES = ("Gen", "Acc")
POLARITIES = ("negated", "affirmative")
MAX_EXAMPLES = 3


def _is_word(tok):
    # Multiword-token ranges (1, '-', 2) and empty nodes (1, '.', 1) are not words.
    return isinstance(tok["id"], int)


def _feats(tok):
    return tok.get("feats") or {}


def _rel(tok):
    return (tok.get("deprel") or "").split(":")[0]


def _text(sent):
    meta = getattr(sent, "metadata", None) or {}
    return meta.get("text") or " ".join(t["form"] for t in sent if _is_word(t))


def _is_negated(verb, deps):
    if _feats(verb).get("Polarity") == "Neg":
        return True
    return any((d.get("lemma") or "").lower() == "nie" for d in deps)


def solve(treebanks):
    table = {p: dict.fromkeys(CASES, 0) for p in POLARITIES}
    shown, examples = {}, []
    for tb in treebanks:
        for sent in tb["treebank_data"]:
            words = [t for t in sent if _is_word(t)]
            by_id = {t["id"]: t for t in words}
            children = {}
            for t in words:
                children.setdefault(t["head"], []).append(t)
            for obj in words:
                if _rel(obj) != "obj" or obj["upos"] not in NOMINAL_UPOS:
                    continue
                case = _feats(obj).get("Case")
                verb = by_id.get(obj["head"])
                if case not in CASES or verb is None or verb["upos"] != "VERB":
                    continue
                polarity = "negated" if _is_negated(verb, children.get(verb["id"], [])) else "affirmative"
                table[polarity][case] += 1
                label = f"{polarity}/{case}"
                if shown.get(label, 0) < MAX_EXAMPLES:
                    shown[label] = shown.get(label, 0) + 1
                    examples.append({
                        "answer": label,
                        "treebank": tb["id"],
                        "sent_id": (getattr(sent, "metadata", None) or {}).get("sent_id"),
                        "text": _text(sent),
                        "target": f"{verb['form']} ... {obj['form']}",
                    })
    for row in table.values():
        total = row["Gen"] + row["Acc"]
        row["gen_share"] = round(row["Gen"] / total, 4) if total else None
    return {**table, "examples": examples}
'''


def _code_artifact(source: str, output_schema: Dict[str, Any]) -> Dict[str, Any]:
    return {"language": "python", "source": source.strip("\n") + "\n", "entrypoint": "solve",
            "output_schema": output_schema}


def default_code_generation_examples() -> List[ComponentExample]:
    """Manually curated examples of good analysis code.

    The first two match the planner's default example plans (same step
    descriptions and output names); all three take the spec produced by the
    corresponding :func:`default_operationalize_examples` entry as input.
    """
    specs = {next(iter(ex.outputs)): next(iter(ex.outputs.values())) for ex in default_operationalize_examples()}

    def treebanks(ids: List[str], langs: List[str]) -> Dict[str, Any]:
        return {"treebanks": ids, "requested_languages": langs, "notes": []}

    return [
        ComponentExample(
            component="code_generation",
            task=(
                "Generate counting code\n"
                "Count finite clauses with and without an overt subject; keep a few "
                "example sentence ids for each case."
            ),
            inputs={"spec": specs["prodrop_spec"], "treebanks": treebanks(["UD_Italian-ISDT"], ["it"])},
            outputs={
                "counting_code": _code_artifact(
                    _PRODROP_SOURCE,
                    {"<treebank_id>": {"overt": "int", "omitted": "int", "shared_subject": "int",
                                        "omission_rate": "float | null"},
                     "examples": "[{answer, treebank, sent_id, text, target}]"},
                )
            },
            tags=["single-language", "clause", "subject", "pro-drop", "children index"],
            notes=[
                "Implements each numbered sentence of the spec as one visible step, nothing more.",
                "Skips multiword-token ranges and empty nodes (non-integer ids) before any lookup.",
                "Compares the universal part of DEPREL, so subtypes like nsubj:pass are covered.",
                "Builds a head -> children index once per sentence instead of rescanning tokens.",
                "Guards divisions (None when the denominator is 0) and reads FEATS defensively (may be None).",
                "Stats first, then a flat `examples` list capped per answer label, as the contract requires.",
            ],
        ),
        ComponentExample(
            component="code_generation",
            task=(
                "Generate position-counting code\n"
                "One script, parameterised by language, counting pre/postnominal amod."
            ),
            inputs={
                "spec": specs["adj_spec"],
                "treebanks": treebanks(["UD_Spanish-AnCora", "UD_German-GSD"], ["es", "de"]),
            },
            outputs={
                "position_code": _code_artifact(
                    _ADJ_POSITION_SOURCE,
                    {"<language>": {"prenominal": "int", "postnominal": "int", "prenominal_share": "float | null",
                                     "postnominal_share": "float | null",
                                     "top_lemmas": {"prenominal": "[[lemma, count]]", "postnominal": "[[lemma, count]]"}},
                     "examples": "[{answer, treebank, sent_id, text, target}]"},
                )
            },
            tags=["comparison", "word-order", "two-languages", "adjective", "head lookup"],
            notes=[
                "One function handles every language; nothing is hard-coded per treebank.",
                "Keys results by language, matching the comparison dimension named in the spec.",
                "Resolves HEAD through an id -> token map and skips heads that are missing or not NOUN.",
                "Returns raw counts next to shares, so result_analysis can test the difference.",
                "Example `target` shows adjective and noun in surface order, so the reader sees the position.",
            ],
        ),
        ComponentExample(
            component="code_generation",
            task=(
                "Generate case-by-polarity counting code\n"
                "Cross-tabulate direct-object case (Gen vs Acc) by verbal polarity and keep examples per cell."
            ),
            inputs={"spec": specs["gen_neg_spec"], "treebanks": treebanks(["UD_Polish-PDB"], ["pl"])},
            outputs={
                "gen_neg_code": _code_artifact(
                    _GEN_NEG_SOURCE,
                    {"negated": {"Gen": "int", "Acc": "int", "gen_share": "float | null"},
                     "affirmative": {"Gen": "int", "Acc": "int", "gen_share": "float | null"},
                     "examples": "[{answer, treebank, sent_id, text, target}]"},
                )
            },
            tags=["single-language", "morphology", "case", "negation", "feature", "cross-tabulation"],
            notes=[
                "Puts the language-specific criterion (negation via Polarity=Neg or the lemma 'nie') "
                "in one small, named helper.",
                "Filters on FEATS values exactly as listed in the spec and ignores other cases.",
                "Example labels name the table cell ('negated/Gen'), one label per cell of the cross-tabulation.",
            ],
        ),
    ]


def validate_code_generation_example(ex: ComponentExample) -> List[str]:
    """Static checks for a code_generation example (nothing is executed):
    every output must be a Python code artifact that parses and defines its
    entrypoint (default 'solve') with one parameter. Empty list == usable."""
    import ast

    problems: List[str] = []
    for name, value in ex.outputs.items():
        art = _normalise_code_artifact(value)
        if (art.get("language") or "python").lower() != "python" or not art.get("source"):
            problems.append(f"output '{name}' is not a Python code artifact")
            continue
        try:
            tree = ast.parse(art["source"])
        except SyntaxError as e:
            problems.append(f"output '{name}' has a syntax error: {e}")
            continue
        entry = art.get("entrypoint") or "solve"
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        if entry not in fns:
            problems.append(f"output '{name}' defines no function '{entry}'")
        elif len(fns[entry].args.args) != 1:
            problems.append(f"output '{name}': '{entry}' must take exactly one argument (treebanks)")
    return problems


# Default manual examples per component (used by build_example_provider).
DEFAULT_COMPONENT_EXAMPLES: Dict[str, Callable[[], List[ComponentExample]]] = {
    "operationalize": default_operationalize_examples,
    "code_generation": default_code_generation_examples,
}

# Checks applied to harvested examples (load_component_examples_from_runs).
DEFAULT_EXAMPLE_VALIDATORS: Dict[str, Callable[[ComponentExample], List[str]]] = {
    "code_generation": validate_code_generation_example,
}

# Components whose runners accept an `example_provider` (checked by build_runners).
ICL_SUPPORTED_COMPONENTS = frozenset({"operationalize", "code_generation"})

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


# --------------------------------------------------------------------------- #
# The LLM engine shared by the reasoning components.
# --------------------------------------------------------------------------- #
def _llm_component(
    step: "PlanStep",
    inputs: Dict[str, Any],
    ctx: "ExecutionContext",
    *,
    llm: LLMClient,
    extra_instructions: str = "",
    max_attempts: int = 2,
    example_provider: Optional[ComponentExampleProvider] = None,
    **kwargs
) -> Dict[str, Any]:
    """Drive one LLM-backed step: prompt with all inputs + the component's own
    spec, and require a JSON object keyed by the declared output names.

    If ``example_provider`` is given, the in-context examples it selects for this
    step are placed at the start of the user prompt (before the step itself), and
    the selection is logged to ``<experiment_dir>/icl_<step.id>.json``."""
    names = _output_names(step)

    system = _role_prompt(step, ctx)
    if extra_instructions:
        system += "\n" + extra_instructions

    examples_block = ""
    if example_provider is not None:
        examples_block = _icl_prompt_block(
            step, inputs, example_provider, experiment_dir=kwargs.get("experiment_dir")
        )

    base_user = examples_block + (
        f"STEP: {step.title}\n"
        f"WHAT THIS STEP MUST DO:\n{step.description}\n\n"
        f"INPUTS (already loaded for you):\n{_format_inputs(step, inputs)}\n\n"
        "PRODUCE EXACTLY THESE OUTPUT VARIABLES, as a single JSON object whose keys "
        "are the variable names below and whose values are the content for each "
        "(objects/arrays/strings as appropriate to the stated type):\n"
        f"{_format_outputs(step)}\n\n"
        "Return ONLY that JSON object — no prose, no markdown fences.\n"
        f"RETURN_KEYS: {', '.join(names)}"
    )

    _experiment_dir = kwargs["experiment_dir"] if "experiment_dir" in kwargs else "."

    feedback = ""
    last_err: Optional[str] = None
    for _idx_attempt in range(max_attempts):
        print(f"\tAttempt {_idx_attempt}...")
        reply = llm.complete(system, base_user + feedback)
        try:
            obj = _extract_json_object(reply)
        except RunnerError as e:
            last_err = str(e)
            feedback = f"\n\nYour previous reply was invalid: {last_err}. Return ONLY a JSON object."
            continue
        missing = [n for n in names if n not in obj]
        if missing:
            last_err = f"missing keys {missing}"
            feedback = (
                f"\n\nYour previous reply was missing required keys {missing}. "
                f"Return a JSON object with EXACTLY these keys: {names}."
            )
            continue

        # Keep only declared outputs (drop any extras the model added)
        _extracted_results = {n: obj[n] for n in names}

        return _extracted_results

    raise RunnerError(
        f"{step.component} step '{step.id}' did not produce valid output "
        f"after {max_attempts} attempts ({last_err})."
    )


# --------------------------------------------------------------------------- #
# Reasoning components
# --------------------------------------------------------------------------- #
def make_operationalize_runner(
    llm: Optional[LLMClient] = None,
    *,
    example_provider: Optional[ComponentExampleProvider] = None,
    **kwargs,
) -> ComponentRunner:
    """operationalize: turn a fuzzy notion into a measurable spec over UD layers.

    ``example_provider`` (optional) supplies in-context examples, e.g.
    ``build_example_provider("operationalize", "manual")`` for the hand-written
    good-practice examples, or ``build_example_provider("operationalize", "rag",
    runs_root="EXPERIMENT_RUNS")`` for retrieval over reviewed past runs.
    """
    client = llm or MirascopeLLM()

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        return _llm_component(
            step, inputs, ctx, llm=client, extra_instructions=load_prompt("operationalize"),
            example_provider=example_provider, **kwargs
        )

    return run


# Fields that, if present on every example dict, identify its answer option.
# "answer" is what the code-generation contract asks for; the rest are fallbacks.
_EXAMPLE_GROUP_KEYS = ("answer", "category", "label", "option", "value", "class", "group", "type")


def _cap_examples(value: Any, k: int, _in_examples: bool = False) -> Any:
    """Return a copy of ``value`` keeping at most ``k`` examples per answer option.

    Only data under a key containing "example" is trimmed; statistics are left
    untouched. Handles dict-of-lists (one list per option, possibly nested per
    treebank) and flat lists of example dicts grouped by a category-like field.
    The original object (stored in memory) is not modified.
    """
    if isinstance(value, dict):
        return {
            key: _cap_examples(v, k, _in_examples or (isinstance(key, str) and "example" in key.lower()))
            for key, v in value.items()
        }
    if isinstance(value, list):
        if not _in_examples:
            return [_cap_examples(v, k) for v in value]
        if value and all(isinstance(x, dict) for x in value):
            group_key = next((g for g in _EXAMPLE_GROUP_KEYS if all(g in x for x in value)), None)
            if group_key is None:
                return value[:k]
            kept: List[Any] = []
            seen: Dict[str, int] = {}
            for x in value:
                g = str(x[group_key])
                if seen.get(g, 0) < k:
                    seen[g] = seen.get(g, 0) + 1
                    kept.append(x)
            return kept
        if value and all(isinstance(x, (list, tuple)) for x in value):
            return [_cap_examples(list(x), k, True) for x in value]
        return value[:k]
    return value


# TODO: this should be no-op or code generation
def make_result_analysis_runner(llm: Optional[LLMClient] = None, **kwargs) -> ComponentRunner:
    """result_analysis: interpret raw results — compare, test, flag confounds."""
    client = llm or MirascopeLLM()

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        trimmed = _cap_examples(inputs, k=3)  # max 3 examples per answer option
        return _llm_component(step, trimmed, ctx, llm=client, extra_instructions=load_prompt("result_analysis"), **kwargs)

    return run



_MD_IMAGE_RE = re.compile(r'!\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)')


def _collect_figures(inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """All figures of every figure set among the inputs (in input order)."""
    out: List[Dict[str, Any]] = []
    for value in inputs.values():
        if _is_figure_set(value):
            out += [f for f in value["figures"] if isinstance(f, dict) and f.get("path")]
    return out


def _compact_figure_sets(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Figure sets as the answer writer needs them: figures only, no plotting code."""
    compact: Dict[str, Any] = {}
    for name, value in inputs.items():
        if _is_figure_set(value):
            value = {
                "figures": [
                    {k: f.get(k) for k in ("path", "title", "caption", "takeaway")} for f in value["figures"]
                ],
                **({"excluded": value["excluded"]} if value.get("excluded") else {}),
                **({"note": f"No figures: {value.get('skip_reason')}"} if value.get("skipped") else {}),
            }
        compact[name] = value
    return compact


def _ground_figure_links(text: str, allowed: set[str]) -> tuple[str, List[str], set[str]]:
    """Drop Markdown images whose path is not a produced figure.
    Returns (text, removed paths, paths that were used)."""
    removed: List[str] = []
    used: set[str] = set()

    def keep_or_drop(m: "re.Match[str]") -> str:
        path = m.group(2).replace("\\", "/")
        if path.startswith("./"):
            path = path[2:]
        if path in allowed:
            used.add(path)
            return f"![{m.group(1)}]({path})"
        removed.append(m.group(2))
        return ""

    return _MD_IMAGE_RE.sub(keep_or_drop, text), removed, used


def make_answer_summarization_runner(
    llm: Optional[LLMClient] = None, *, answer_filename: str = "answer_{step_id}.md", **kwargs
) -> ComponentRunner:
    """answer_summarization: write the grounded final answer for the user.

    If the inputs contain figure sets (from a visualization step), the model is
    told to embed them, and any image link in the answer that does not point to a
    produced figure is removed. The Markdown answer is also written to
    ``<experiment_dir>/<answer_filename>``; figure paths are relative to the
    experiment directory, so the images render when that file is opened.
    """
    client = llm or MirascopeLLM()

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        figures = _collect_figures(inputs)
        trimmed = _cap_examples(_compact_figure_sets(inputs), k=3)  # max 3 examples per answer option
        extra = load_prompt("answer_summarization") + (
            "\n\n" + load_prompt("answer_summarization_figures") if figures else ""
        )
        result = _llm_component(step, trimmed, ctx, llm=client, extra_instructions=extra, **kwargs)

        allowed = {f["path"] for f in figures}
        answer_name: Optional[str] = None
        for name, value in result.items():
            if not isinstance(value, str):
                continue
            value, removed, used = _ground_figure_links(value, allowed)
            if removed:
                print(f"\tanswer_summarization: removed image link(s) to unknown figures: {removed}")
            if figures and not used and answer_name is None:
                print("\tanswer_summarization: figures were available but none was embedded.")
            result[name] = re.sub(r"\n{3,}", "\n\n", value)
            answer_name = answer_name or name

        experiment_dir = kwargs.get("experiment_dir")
        if experiment_dir and answer_name is not None:
            path = os.path.join(experiment_dir, answer_filename.format(step_id=step.id))
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(result[answer_name].rstrip() + "\n")
            print(f"\tanswer_summarization: wrote the answer to '{path}'.")
        return result

    return run


# --------------------------------------------------------------------------- #
# further_reading (deterministic semantic retrieval over verified references)
# --------------------------------------------------------------------------- #
class Embedder(Protocol):
    """Minimal text -> vector interface used by further_reading."""

    def embed(self, texts: List[str]) -> List[List[float]]: ...


class OpenAIEmbedder:
    """Default embedder: OpenAI embeddings API (lazy import; needs OPENAI_API_KEY)."""

    def __init__(self, model: str = "text-embedding-3-small", batch_size: int = 256) -> None:
        self.model = model
        self.batch_size = batch_size
        self._client = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        if self._client is None:
            from openai import OpenAI  # lazy

            self._client = OpenAI()
        vectors: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self._client.embeddings.create(model=self.model, input=texts[i : i + self.batch_size])
            vectors.extend(d.embedding for d in resp.data)
        return vectors


def _unit(vec: Sequence[float]) -> List[float]:
    norm = sum(x * x for x in vec) ** 0.5 or 1.0
    return [x / norm for x in vec]


def _load_references(path: str) -> List[Dict[str, Any]]:
    """Read the reference DB: a JSON list of {"author", "title", "summary"} objects
    (or a dict holding such a list)."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return [r for r in data if isinstance(r, dict) and r.get("title")]


def _reference_text(ref: Dict[str, Any]) -> str:
    return f"{ref.get('title', '')}\n{ref.get('author', '')}\n{ref.get('summary', '')}"


def make_further_reading_runner(
    *,
    references_path: Optional[str] = "references.json",
    embedder: Optional[Embedder] = None,
    top_k: int = 5,
    min_score: Optional[float] = None,
    max_query_chars: int = 8000,
    **kwargs,
) -> ComponentRunner:
    """further_reading: retrieve verified references relevant to the analysis.

    Embeds every reference (title + author + summary) once, on first use, and
    ranks them by cosine similarity to the step's inputs (typically the query
    and the operationalized spec). Returns only database entries, each with its
    similarity ``score`` -- it never generates or edits references. ``top_k`` /
    ``min_score`` can be overridden per step via ``step.parameters``.
    """
    emb = embedder or OpenAIEmbedder()
    index: Dict[str, Any] = {}

    def _index() -> tuple[List[Dict[str, Any]], List[List[float]]]:
        if "refs" not in index:
            refs: List[Dict[str, Any]] = []
            if references_path and os.path.exists(references_path):
                refs = _load_references(references_path)
            else:
                print(f"\tfurther_reading: no reference DB at '{references_path}'; returning no references.")
            index["refs"] = refs
            index["vecs"] = [_unit(v) for v in emb.embed([_reference_text(r) for r in refs])] if refs else []
        return index["refs"], index["vecs"]

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        refs, vecs = _index()
        params = getattr(step, "parameters", None) or {}
        k = int(params.get("top_k", top_k))
        threshold = params.get("min_score", min_score)
        query_text = "\n\n".join(_as_text(v, 4000) for v in inputs.values()).strip()[:max_query_chars]

        results: List[Dict[str, Any]] = []
        if refs and query_text:
            q = _unit(emb.embed([query_text])[0])
            scored = sorted(
                ((sum(a * b for a, b in zip(q, v)), r) for r, v in zip(refs, vecs)),
                key=lambda t: t[0],
                reverse=True,
            )
            results = [
                {**r, "score": round(score, 4)}
                for score, r in scored[:k]
                if threshold is None or score >= float(threshold)
            ]

        report = {"references_in_db": len(refs), "returned": len(results), "query_chars": len(query_text)}
        return _route_outputs(step, result=results, report=report)

    return run


# --------------------------------------------------------------------------- #
# Treebank loading (shared by code_generation's test runs and code_execution)
# --------------------------------------------------------------------------- #
# Both steps hand the generated `solve(treebanks)` exactly the same structure:
#   [{"id": <treebank id>, "language": <code>, "path": <.conllu>, "treebank_data": [TokenList, ...]}]
DEFAULT_UD_ROOT = "UD_data"
_TREEBANK_CACHE: Dict[tuple, List[Any]] = {}


def _selection_from_value(val: Any) -> List[tuple[str, str]]:
    if isinstance(val, dict) and "treebanks" in val:  # dataset_selection output
        return list(zip(val.get("requested_languages", []), val["treebanks"]))
    if isinstance(val, list):  # [{lang: treebank_id}, ...]
        return [next(iter(d.items())) for d in val if isinstance(d, dict) and len(d) == 1]
    return []


def _treebank_selection(inputs: Dict[str, Any]) -> List[tuple[str, str]]:
    """(language, treebank_id) pairs from ALL dataset_selection values among the
    inputs (several when e.g. each language was selected in its own step)."""
    pairs: List[tuple[str, str]] = []
    for val in inputs.values():
        if _is_dataset_value(val) or isinstance(val, list):
            pairs += [p for p in _selection_from_value(val) if p not in pairs]
    return pairs


def _resolve_treebank_selection(
    inputs: Dict[str, Any], ctx: "ExecutionContext"
) -> tuple[List[tuple[str, str]], Optional[str]]:
    """The treebanks a step should work on, and where they were found.

    1. the step's own inputs (the normal case);
    2. otherwise every dataset_selection result already in memory -- a safety net
       for plans in which the planner forgot the binding (plans are normally
       auto-wired, see experiment_planning_component._wire_code_generation_data).
    """
    pairs = _treebank_selection(inputs)
    if pairs:
        return pairs, "inputs"
    memory = getattr(ctx, "memory", None)
    stored = memory.snapshot() if memory is not None and hasattr(memory, "snapshot") else {}
    pairs = _treebank_selection({k: v for k, v in stored.items() if _is_dataset_value(v)})
    return pairs, ("memory" if pairs else None)


def _treebank_file(data_root: str, treebank_id: str) -> Optional[str]:
    """The treebank's train split, else its test split, else any .conllu file."""
    data_dir = os.path.join(data_root, treebank_id)
    if not os.path.isdir(data_dir):
        return None
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".conllu"))
    for suffix in ("train.conllu", "test.conllu"):
        hit = next((f for f in files if f.endswith(suffix)), None)
        if hit:
            return os.path.join(data_dir, hit)
    return os.path.join(data_dir, files[0]) if files else None


def load_treebanks(
    selection: Sequence[tuple[str, str]],
    data_root: str = DEFAULT_UD_ROOT,
    *,
    max_sentences: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Parse the selected treebanks (optionally only the first ``max_sentences``
    sentences of each). Parsed data is cached, so per-language code_execution
    steps do not re-read the same files. Missing treebanks are skipped."""
    import conllu
    from itertools import islice

    out: List[Dict[str, Any]] = []
    for lang, tb_id in selection:
        path = _treebank_file(data_root, tb_id)
        if path is None:
            print(f"\tNo CoNLL-U file found for treebank '{tb_id}' under '{data_root}'; skipping it.")
            continue
        key = (path, max_sentences)
        if key not in _TREEBANK_CACHE:
            with open(path, "r", encoding="utf-8") as fh:
                sents = conllu.parse_incr(fh)
                if max_sentences is not None:
                    sents = islice(sents, max_sentences)
                _TREEBANK_CACHE[key] = list(tqdm(sents, desc=f"Reading {tb_id}"))
        out.append({"id": tb_id, "language": lang, "path": path, "treebank_data": _TREEBANK_CACHE[key]})
    return out


# --------------------------------------------------------------------------- #
# Running generated code (in-process, as before; NOT a security sandbox)
# --------------------------------------------------------------------------- #
class _Timeout(Exception):
    pass


_RESULT_CACHE: Dict[tuple, str] = {}


def _result_key(source: str, treebanks: List[Dict[str, Any]]) -> tuple:
    import hashlib

    data = tuple((tb["path"], len(tb["treebank_data"])) for tb in treebanks)
    return hashlib.sha256(source.encode("utf-8")).hexdigest(), data


def _remember_result(source: str, treebanks: List[Dict[str, Any]], result: Any) -> None:
    try:
        _RESULT_CACHE[_result_key(source, treebanks)] = json.dumps(result)
    except (TypeError, ValueError):
        pass


def _call_solve(source: str, treebanks: List[Dict[str, Any]], timeout_seconds: Optional[int] = None) -> Any:
    """exec ``source`` and return ``solve(treebanks)``. The time limit uses
    SIGALRM, so it is only enforced on POSIX in the main thread."""
    import signal
    import threading

    use_alarm = bool(timeout_seconds) and hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread()
    if use_alarm:
        def _on_alarm(signum, frame):
            raise _Timeout(f"solve() did not finish within {timeout_seconds} s")
        previous = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(int(timeout_seconds))
    try:
        namespace: Dict[str, Any] = {"__name__": "generated_analysis"}
        exec(compile(source, "<generated>", "exec"), namespace)
        if not callable(namespace.get("solve")):
            raise CodeExecutionError("the code defines no function `solve`")
        return namespace["solve"](treebanks)
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)


# --------------------------------------------------------------------------- #
# code_generation: write code, test it locally on the real data, repair it
# --------------------------------------------------------------------------- #
# A "code artifact" is the interchange format between code_generation and
# code_execution: {"language": "python", "source": "...", "entrypoint": "solve",
# "output_schema": {...}, "validation": {...}}. code_execution calls
# solve(treebanks) and stores the returned JSON-serialisable value.

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_code(reply: str) -> str:
    """The Python source in a model reply: the longest fenced block that defines
    solve(); else a JSON code artifact (older prompt format); else the raw text."""
    blocks = [b.strip("\n") for b in _CODE_BLOCK_RE.findall(reply)]
    with_solve = [b for b in blocks if re.search(r"^def solve\(", b, re.M)]
    if with_solve or blocks:
        return max(with_solve or blocks, key=len)
    try:
        obj = _extract_json_object(reply)
        art = next((v for v in obj.values() if _is_code_artifact(v)), obj)
        if _is_code_artifact(art):
            return art["source"]
    except (RunnerError, ValueError):
        pass
    return reply.strip()


def _static_problems(source: str) -> List[str]:
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve"), None)
    if fn is None:
        return ["The module defines no top-level function `solve(treebanks)`."]
    if len(fn.args.args) != 1:
        return ["`solve` must take exactly one argument (treebanks)."]
    return []


def _numeric_leaves(value: Any) -> List[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [value]
    if isinstance(value, dict):
        return [x for v in value.values() for x in _numeric_leaves(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _numeric_leaves(v)]
    return []


def _result_problems(result: Any, n_sentences: int) -> tuple[List[str], List[str]]:
    """(hard, soft) problems with a solve() result. Hard problems make the code
    unusable; soft ones (all-zero statistics, no examples) are very likely bugs but
    can be legitimate, so they trigger a repair attempt yet do not block the code."""
    if not isinstance(result, dict):
        return [f"solve() returned {type(result).__name__}, expected a dict."], []
    try:
        json.dumps(result)
    except (TypeError, ValueError) as e:
        return [f"The result is not JSON-serialisable ({e}); use string keys and lists, not sets/tuples."], []
    stats = {k: v for k, v in result.items() if k != "examples"}
    if not stats:
        return ["The result contains no statistics (only 'examples' or nothing)."], []
    soft: List[str] = []
    numbers = _numeric_leaves(stats)
    if not numbers:
        soft.append("The statistics contain no numbers.")
    elif not any(numbers):
        soft.append(
            f"Every number in the statistics is 0 on {n_sentences} sentences. That almost "
            "always means a condition never matches the data. Re-check each condition against the DATA "
            "PROFILE (exact UPOS/DEPREL/FEATS values, feats as a dict, deprel subtypes, integer ids/heads)."
        )
    examples = result.get("examples")
    if not isinstance(examples, list) or (any(numbers) and not examples):
        soft.append('The result needs a non-empty flat list under "examples" (last key).')
    elif examples and not all(isinstance(e, dict) and "answer" in e for e in examples):
        soft.append('Every item in "examples" must be a dict with an "answer" key.')
    return [], soft


def _value_shape(value: Any, depth: int = 0) -> Any:
    """A compact type sketch of a result (used as the artifact's output_schema)."""
    if depth > 3:
        return "..."
    if isinstance(value, dict):
        items = list(value.items())
        shown = {str(k): _value_shape(v, depth + 1) for k, v in items[:8]}
        if len(items) > 8:
            shown["..."] = f"{len(items) - 8} more keys"
        return shown
    if isinstance(value, list):
        return [_value_shape(value[0], depth + 1)] if value else []
    return type(value).__name__


def _data_profile(treebanks: List[Dict[str, Any]], top: int = 25) -> str:
    """What the data actually contains: value inventories (with counts) and one
    token-level sentence, so the model writes conditions against real values.
    This summary is all of the data that is sent to the model."""
    lines: List[str] = []
    for tb in treebanks:
        sents = tb["treebank_data"]
        upos, deprel, feats = Counter(), Counter(), Counter()
        n_words = n_mwt = 0
        for sent in sents:
            for tok in sent:
                if not isinstance(tok["id"], int):
                    n_mwt += 1
                    continue
                n_words += 1
                upos[tok.get("upos")] += 1
                deprel[tok.get("deprel")] += 1
                for k, v in (tok.get("feats") or {}).items():
                    feats[f"{k}={v}"] += 1

        def fmt(c: Counter) -> str:
            return ", ".join(f"{k} ({n})" for k, n in c.most_common(top))

        lines.append(
            f"## Treebank {tb['id']} (language '{tb['language']}'): {len(sents)} sentences, "
            f"{n_words} words, {n_mwt} multiword-token/empty-node rows"
        )
        lines.append(f"UPOS: {fmt(upos)}")
        lines.append(f"DEPREL: {fmt(deprel)}")
        lines.append(f"FEATS (top {top} of {len(feats)}): {fmt(feats)}")
        demo = next((s for s in sents if 6 <= len(s) <= 14 and any(not isinstance(t["id"], int) for t in s)), None)
        demo = demo or next((s for s in sents if 6 <= len(s) <= 14), sents[0] if sents else None)
        if demo is not None:
            meta = getattr(demo, "metadata", {}) or {}
            lines.append(f"Example sentence, exactly as solve() receives it (metadata={dict(meta)!r}):")
            lines += [f"  {dict(tok)!r}" for tok in demo]
    return "\n".join(lines)


def _generated_traceback(exc: BaseException, source: str) -> str:
    """Traceback restricted to the generated code's own frames, with its lines."""
    import traceback

    src_lines = source.splitlines()
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<generated>"]
    out = []
    for f in frames[-4:]:
        line = src_lines[f.lineno - 1].strip() if f.lineno and 0 < f.lineno <= len(src_lines) else ""
        out.append(f"  line {f.lineno}, in {f.name}: {line}")
    out.append(f"{type(exc).__name__}: {exc}")
    return "\n".join(out)


def make_code_generation_runner(
    llm: Optional[LLMClient] = None,
    *,
    example_provider: Optional[ComponentExampleProvider] = None,
    data_root: str = DEFAULT_UD_ROOT,
    max_test_sentences: Optional[int] = None,
    max_attempts: int = 4,
    test_timeout_seconds: Optional[int] = 600,
    **kwargs,
) -> ComponentRunner:
    """code_generation: write CoNLL-U-processing code and make sure it runs.

    1. Loads the selected treebanks (from the step's inputs, else from memory; see
       :func:`_resolve_treebank_selection`) and builds a DATA PROFILE: real
       UPOS/DEPREL/FEATS inventories plus one sentence exactly as ``solve`` will
       receive it. Only this profile (a few KB) is sent to the model; the data
       itself never leaves the machine.
    2. Asks the model for a fenced Python module defining ``solve(treebanks)``
       (no Python-inside-JSON escaping).
    3. Runs the code locally on the full treebanks (``max_test_sentences`` caps
       this for very large corpora); on an exception, a malformed result or
       all-zero statistics it feeds the traceback/result back and asks for a fix,
       up to ``max_attempts`` times. The accepted code's result is cached, so a
       code_execution step on the same treebanks does not compute it again.
    Code with a hard problem after the last attempt raises :class:`RunnerError`;
    code that only has soft problems (e.g. counts that stay zero) is returned with
    the warnings in ``artifact["validation"]``. Without data under ``data_root``
    the test run is skipped (static checks only) and a warning is recorded.
    Each attempt is logged to ``<experiment_dir>/codegen_attempts_<step.id>.json``.
    """
    client = llm or MirascopeLLM()

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        experiment_dir = kwargs.get("experiment_dir")

        selection, found_in = _resolve_treebank_selection(inputs, ctx)
        if found_in == "memory":
            print(f"\tcode_generation: no treebanks among the inputs; using {selection} from memory.")
        data = load_treebanks(selection, data_root, max_sentences=max_test_sentences)
        n_sentences = sum(len(tb["treebank_data"]) for tb in data)
        profile = _data_profile(data) if data else "(no treebank data available for a test run)"

        system = _role_prompt(step, ctx) + "\n" + load_prompt("code_generation")
        task_inputs = {k: v for k, v in inputs.items() if not _is_dataset_value(v)}
        examples_block = (
            _icl_prompt_block(step, inputs, example_provider, experiment_dir=experiment_dir)
            if example_provider is not None else ""
        )
        base_user = (
            examples_block
            + f"STEP: {step.title}\nWHAT THIS STEP MUST DO:\n{step.description}\n\n"
            + f"INPUTS:\n{_format_inputs(step, task_inputs)}\n\n"
            + f"DATA PROFILE (from the treebanks your code will run on):\n{profile}\n\n"
            + "Reply with exactly one ```python block containing the complete module."
        )

        attempts: List[Dict[str, Any]] = []
        best: Optional[Dict[str, Any]] = None
        feedback = ""
        for attempt in range(1, max_attempts + 1):
            print(f"\tAttempt {attempt}...")
            source = _extract_code(client.complete(system, base_user + feedback))
            hard, soft, result = _static_problems(source), [], None
            if not hard and data:
                try:
                    result = _call_solve(source, data, test_timeout_seconds)
                    hard, soft = _result_problems(result, n_sentences)
                except Exception as e:  # noqa: BLE001 -- any failure of generated code is feedback
                    hard = ["solve() raised an exception on the data:\n" + _generated_traceback(e, source)]
            record = {"attempt": attempt, "source": source, "hard_problems": hard, "soft_problems": soft,
                      "test_result": _as_text(result, 3000) if result is not None else None}
            attempts.append(record)
            if best is None or (len(hard), len(soft)) < (len(best["hard_problems"]), len(best["soft_problems"])):
                best = {**record, "result": result}
            if not hard and not soft:
                break
            feedback = (
                "\n\nYOUR PREVIOUS CODE:\n```python\n" + source + "\n```\n"
                + (f"ITS RESULT ON THE DATA:\n{_as_text(result, 3000)}\n" if result is not None else "")
                + "PROBLEMS:\n" + "\n".join(f"- {p}" for p in hard + soft)
                + "\nFix these problems and reply with the complete corrected module in one ```python block."
            )

        if experiment_dir:
            with open(os.path.join(experiment_dir, f"codegen_attempts_{step.id}.json"), "w", encoding="utf-8") as fh:
                json.dump(attempts, fh, indent=4, ensure_ascii=False, default=str)
        assert best is not None
        if best["hard_problems"]:
            raise RunnerError(
                f"code_generation step '{step.id}' produced no working code after {max_attempts} attempts: "
                + "; ".join(best["hard_problems"])
            )

        warnings = list(best["soft_problems"])
        if not data:
            warnings.append(
                "No selected treebanks were available (neither among the inputs nor in memory), so the "
                "code was not test-run; code_execution will still check its result."
            )
        elif max_test_sentences is None and best["result"] is not None:
            _remember_result(best["source"], data, best["result"])
        artifact = {
            "language": "python",
            "source": best["source"],
            "entrypoint": "solve",
            "output_schema": _value_shape(best["result"]) if best["result"] is not None else None,
            "validation": {
                "test_treebanks": [tb["id"] for tb in data],
                "test_sentences": n_sentences,
                "treebanks_found_in": found_in,
                "attempts": len(attempts),
                "warnings": warnings,
            },
        }
        if warnings:
            print(f"\tcode_generation warnings: {warnings}")
        if experiment_dir:
            with open(os.path.join(experiment_dir, f"intermediate_{step.id}.py"), "w", encoding="utf-8") as fh:
                print(artifact["source"], file=fh)
        return {name: artifact for name in _output_names(step)}

    return run


def _normalise_code_artifact(val: Any) -> Dict[str, Any]:
    if isinstance(val, dict) and "source" in val:
        val.setdefault("language", "python")
        val.setdefault("entrypoint", None)
        return val
    if isinstance(val, str):
        return {"language": "python", "source": val, "entrypoint": None, "output_schema": None}
    # Unknown shape: wrap it so nothing downstream crashes on attribute access.
    return {"language": "python", "source": "", "entrypoint": None, "output_schema": None, "raw": val}


# --------------------------------------------------------------------------- #
# visualization: design figures for the question, write plotting code, run it
# --------------------------------------------------------------------------- #
# A "figure set" is the interchange format between visualization and
# answer_summarization:
#   {"figures": [{"id", "path", "title", "caption", "takeaway", "kind"}, ...],
#    "excluded": [{"what", "reason"}, ...],   # left out of the plots on purpose
#    "figure_dir": <dir relative to the experiment dir>,
#    "skipped": bool, "skip_reason": str | None,
#    "design": {...} | None, "code": <plotting source> | None, "validation": {...}}
# Every "path" is relative to the experiment directory, which is also where the
# final answer is written as Markdown, so `![title](path)` renders as-is.
#
# A plan may contain several visualization steps (e.g. one per language branch).
# They share one colour assignment (<experiment_dir>/<figures_subdir>/palette.json),
# so the same category has the same colour in every figure of a run.

# Stage 1: decide WHAT to show, from the user's point of view (no code yet).

# Stage 2: implement the design.

_FIGURE_EXTS = (".png", ".svg", ".jpg", ".jpeg")
_NO_VIZ_RE = re.compile(r"^\s*NO_VISUALIZATION\b\s*:?\s*(.*)$", re.IGNORECASE | re.DOTALL)
# Labels that usually denote bookkeeping, not an answer to a grammatical question.
_BOOKKEEPING_RE = re.compile(
    r"\b(invalid|skipped|unparsed|unparsable|unclassified|unresolved|errors?|failed|"
    r"missing|n/?a|null|none|total|discarded|excluded)\b",
    re.IGNORECASE,
)
_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#CCB974", "#64B5CD", "#8C8C8C",
]
_OTHER_COLOR = "#B8B8B8"

# Harness run in a child process (keeps matplotlib's global state and any crash
# out of the agent). argv: [harness.py, payload.json, code.py]
# payload.json = {"data": {...}, "output_dir": "...", "palette_path": "...",
#                 "palette": [...], "other_color": "..."}
_VIZ_HARNESS = r'''
import json, os, sys, traceback
os.environ["MPLBACKEND"] = "Agg"
payload_path, code_path = sys.argv[1], sys.argv[2]
with open(payload_path, "r", encoding="utf-8") as fh:
    payload = json.load(fh)
with open(code_path, "r", encoding="utf-8") as fh:
    source = fh.read()

palette_path = payload.get("palette_path")
palette = payload.get("palette") or ["#4C72B0"]
assigned = {}
if palette_path and os.path.isfile(palette_path):
    try:
        with open(palette_path, "r", encoding="utf-8") as fh:
            assigned = json.load(fh)
    except Exception:
        assigned = {}

def color_for(label):
    key = " ".join(str(label).strip().lower().split())
    if key in ("other", "others", "rest"):
        return payload.get("other_color", "#B8B8B8")
    if key not in assigned:
        used = set(assigned.values())
        free = [c for c in palette if c not in used]
        assigned[key] = free[0] if free else palette[len(assigned) % len(palette)]
    return assigned[key]

out = {"figures": None, "error": None}
try:
    import matplotlib
    matplotlib.use("Agg")
    ns = {"__name__": "generated_visualization", "color_for": color_for}
    exec(compile(source, "<generated>", "exec"), ns)
    fn = ns.get("make_figures")
    if not callable(fn):
        raise RuntimeError("the code defines no function `make_figures(data, output_dir)`")
    out["figures"] = fn(payload["data"], payload["output_dir"])
    if palette_path:
        with open(palette_path, "w", encoding="utf-8") as fh:
            json.dump(assigned, fh, indent=2, ensure_ascii=False)
except Exception:
    out["error"] = traceback.format_exc()
finally:
    try:
        import matplotlib.pyplot as plt
        plt.close("all")
    except Exception:
        pass
sys.stdout.write("\n<<<VIZ_HARNESS_JSON>>>")
sys.stdout.write(json.dumps(out, default=str))
'''
_VIZ_MARKER = "<<<VIZ_HARNESS_JSON>>>"


def _trim_generated_traceback(tb: str, source: str, limit: int = 3000) -> str:
    """Keep only the generated code's frames of a formatted traceback, and add the
    offending source lines (exec'd code has no source for the traceback module)."""
    lines = tb.rstrip().splitlines()
    start = next((i for i, ln in enumerate(lines) if '"<generated>"' in ln), None)
    kept = lines[start:] if start is not None else lines[-12:]
    src = source.splitlines()
    out: List[str] = []
    for ln in kept:
        out.append(ln)
        m = re.search(r'File "<generated>", line (\d+)', ln)
        if m and 0 < int(m.group(1)) <= len(src):
            out.append("    " + src[int(m.group(1)) - 1].strip())
    text = "\n".join(out)
    return text[-limit:]


def _run_visualization_code(
    source: str,
    data: Dict[str, Any],
    output_dir: str,
    *,
    timeout_seconds: int,
    python_executable: Optional[str] = None,
    palette_path: Optional[str] = None,
) -> tuple[Any, Optional[str]]:
    """Run ``make_figures(data, output_dir)`` in a child process.
    Returns (returned value, error text or None)."""
    import subprocess

    with tempfile.TemporaryDirectory() as tmp:
        payload_path = os.path.join(tmp, "payload.json")
        code_path = os.path.join(tmp, "plot.py")
        harness_path = os.path.join(tmp, "harness.py")
        payload = {
            "data": data,
            "output_dir": os.path.abspath(output_dir),
            "palette_path": os.path.abspath(palette_path) if palette_path else None,
            "palette": _PALETTE,
            "other_color": _OTHER_COLOR,
        }
        with open(payload_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=str)
        with open(code_path, "w", encoding="utf-8") as fh:
            fh.write(source)
        with open(harness_path, "w", encoding="utf-8") as fh:
            fh.write(_VIZ_HARNESS)
        env = {**os.environ, "MPLBACKEND": "Agg"}
        try:
            proc = subprocess.run(
                [python_executable or sys.executable, harness_path, payload_path, code_path],
                capture_output=True, text=True, timeout=timeout_seconds, cwd=output_dir, env=env,
            )
        except subprocess.TimeoutExpired:
            return None, f"make_figures() did not finish within {timeout_seconds} s."
    if _VIZ_MARKER not in proc.stdout:
        return None, (
            f"The plotting process crashed (exit code {proc.returncode}).\n" + proc.stderr[-2000:]
        )
    out = json.loads(proc.stdout.rsplit(_VIZ_MARKER, 1)[1])
    err = out.get("error")
    return out.get("figures"), (_trim_generated_traceback(err, source) if err else None)


def _clear_figure_dir(output_dir: str) -> None:
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if os.path.isfile(path):
            os.remove(path)


def _read_palette(path: str) -> Dict[str, str]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_palette(path: str, palette: Dict[str, str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(palette, fh, indent=2, ensure_ascii=False)


def _norm_label(label: Any) -> str:
    return " ".join(str(label).strip().lower().split())


def _normalise_design(obj: Dict[str, Any], max_figures: int) -> Dict[str, Any]:
    """Coerce a design reply into {"no_visualization": str|None, "figures": [...]}."""
    figures = obj.get("figures") if isinstance(obj.get("figures"), list) else []
    clean: List[Dict[str, Any]] = []
    for f in figures:
        if not isinstance(f, dict) or not f.get("takeaway"):
            continue
        excluded = [
            {"what": str(e.get("what", "")), "reason": str(e.get("reason", ""))}
            if isinstance(e, dict) else {"what": str(e), "reason": ""}
            for e in (f.get("excluded") or [])
        ]
        clean.append({
            "takeaway": str(f["takeaway"]),
            "chart": str(f.get("chart") or ""),
            "data": str(f.get("data") or ""),
            "categories": [str(c) for c in (f.get("categories") or [])],
            "base": str(f.get("base") or ""),
            "excluded": [e for e in excluded if e["what"]],
        })
    no_viz = obj.get("no_visualization")
    no_viz = str(no_viz).strip() if no_viz else None
    return {"no_visualization": no_viz if not clean else None, "figures": clean[:max_figures]}


def _check_figures(
    returned: Any,
    output_dir: str,
    max_figures: int,
    design: Optional[Dict[str, Any]] = None,
) -> tuple[List[Dict[str, Any]], List[str], List[str]]:
    """(figures, hard problems, soft problems) for what make_figures() returned.

    Besides file checks, compares the drawn categories (`shown`) with the design:
    a category the design excluded, or a bookkeeping-looking label (invalid,
    skipped, total, ...) the design did not explicitly ask for, is a soft problem.
    """
    if returned is None:
        return [], ["make_figures() returned None; it must return a list of figure dicts."], []
    if not isinstance(returned, list):
        return [], [f"make_figures() returned {type(returned).__name__}, expected a list."], []
    design_figs = (design or {}).get("figures") or []
    excluded = {_norm_label(e["what"]) for f in design_figs for e in f["excluded"]}
    wanted = {_norm_label(c) for f in design_figs for c in f["categories"]}

    figures: List[Dict[str, Any]] = []
    hard: List[str] = []
    soft: List[str] = []
    for i, item in enumerate(returned):
        if isinstance(item, str):
            item = {"file": item}
        if not isinstance(item, dict) or not item.get("file"):
            hard.append(f"Item {i} of the returned list is not a dict with a 'file' key.")
            continue
        name = os.path.basename(str(item["file"]))
        path = os.path.join(output_dir, name)
        if not name.lower().endswith(_FIGURE_EXTS):
            hard.append(f"'{name}' is not an image file ({', '.join(_FIGURE_EXTS)}).")
            continue
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            hard.append(f"'{name}' was returned but not saved (or is empty) in output_dir.")
            continue
        if not item.get("title") or not item.get("caption"):
            soft.append(f"'{name}' needs both a 'title' and a 'caption'.")
        shown = item.get("shown")
        if not isinstance(shown, list):
            soft.append(f"'{name}': return the drawn category labels under 'shown'.")
            shown = []
        leaked = sorted({str(s) for s in shown if _norm_label(s) in excluded})
        if leaked:
            soft.append(f"'{name}' draws categories the design excludes: {leaked}. Leave them out.")
        bookkeeping = sorted({
            str(s) for s in shown
            if _BOOKKEEPING_RE.search(str(s)) and _norm_label(s) not in wanted and _norm_label(s) not in excluded
        })
        if bookkeeping:
            soft.append(
                f"'{name}' draws {bookkeeping}, which look like bookkeeping rather than answers to the "
                "question. Leave them out (they are reported separately), unless the question is about them."
            )
        takeaway = item.get("takeaway") or (design_figs[i]["takeaway"] if i < len(design_figs) else "")
        figures.append({
            "file": name,
            "title": str(item.get("title") or ""),
            "caption": str(item.get("caption") or ""),
            "takeaway": str(takeaway or ""),
            "kind": str(item.get("kind") or ""),
        })
    returned_names = {f["file"] for f in figures}
    orphans = sorted(
        n for n in os.listdir(output_dir)
        if n.lower().endswith(_FIGURE_EXTS) and n not in returned_names
    )
    if orphans:
        soft.append(f"Saved but not returned (add them to the list or do not save them): {orphans}.")
    if len(figures) > max_figures:
        soft.append(f"{len(figures)} figures; keep at most {max_figures}, the most informative ones.")
    return figures, hard, soft


def _plot_data(inputs: Dict[str, Any], max_examples: int = 3) -> Dict[str, Any]:
    """The inputs as handed to make_figures(): no treebank data, no code artifacts,
    no other figure sets, example lists capped (they are never plotted)."""
    kept = {
        k: v for k, v in inputs.items()
        if not _is_dataset_value(v) and not _is_code_artifact(v) and not _is_figure_set(v)
    }
    return _cap_examples(kept, k=max_examples)


def _user_query(inputs: Dict[str, Any], ctx: "ExecutionContext") -> Optional[str]:
    """The user's question: from the inputs if bound, else the runtime 'query'."""
    for key in ("query", "user_query", "question"):
        if isinstance(inputs.get(key), str):
            return inputs[key]
    memory = getattr(ctx, "memory", None)
    try:
        q = memory.external("query") if memory is not None else None
    except KeyError:
        q = None
    return q if isinstance(q, str) else None


def make_visualization_runner(
    llm: Optional[LLMClient] = None,
    *,
    max_attempts: int = 3,
    max_design_attempts: int = 2,
    max_figures: int = 3,
    timeout_seconds: int = 120,
    python_executable: Optional[str] = None,
    figures_subdir: str = "figures",
    fail_on_error: bool = False,
    **kwargs,
) -> ComponentRunner:
    """visualization: design figures for the user's question, then plot them.

    1. DESIGN (one LLM call, no code): given the user's question, the step's
       description and the data, decide per figure the takeaway, the categories
       to show (bookkeeping such as invalid/skipped counts is excluded, with a
       reason), the base of any shares and the chart type -- or that no figure
       would help (SYSTEM_SETTINGS/visualization_design.txt).
    2. CODE: the model implements that design as ``make_figures(data,
       output_dir)`` (SYSTEM_SETTINGS/visualization_code.txt), colouring every category
       with the predefined ``color_for(label)``; colours are shared by all
       visualization steps of a run via ``<figures_subdir>/palette.json``.
    3. RUN + CHECK in a child process (no safety sandbox!), output going to
       ``<experiment_dir>/<figures_subdir>/<step.id>/``. Exceptions, missing or
       unreturned files, missing captions, too many figures, and drawn categories
       that the design excluded or that look like bookkeeping are fed back for
       repair, up to ``max_attempts`` times; the best attempt is kept.
    Visualization is an optional extra, so by default a step that never produces a
    working figure returns a *skipped* figure set (with the reason) instead of
    failing the plan; pass ``fail_on_error=True`` to raise instead.
    Logged to ``<experiment_dir>/viz_attempts_<step.id>.json`` (design included);
    the accepted code goes to ``<experiment_dir>/intermediate_<step.id>.py``.
    ``max_figures`` can be overridden per step via ``step.parameters``.
    """
    client = llm or MirascopeLLM()

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        experiment_dir = kwargs.get("experiment_dir") or "."
        params = getattr(step, "parameters", None) or {}
        n_max = int(params.get("max_figures", max_figures))
        rel_dir = os.path.join(figures_subdir, step.id)
        out_dir = os.path.join(experiment_dir, rel_dir)
        os.makedirs(out_dir, exist_ok=True)
        palette_path = os.path.join(experiment_dir, figures_subdir, "palette.json")

        query = _user_query(inputs, ctx)
        data = _plot_data(inputs)
        shapes = "\n".join(f"- `{k}`: {_as_text(_value_shape(v), 1500)}" for k, v in data.items())
        role = _role_prompt(step, ctx) + "\n"
        context = (
            f"USER QUESTION: {query or '(not available)'}\n\n"
            f"STEP: {step.title}\nWHAT THIS STEP MUST DO:\n{step.description}\n\n"
            f"INPUTS (these are the keys of `data`):\n{_format_inputs(step, data)}\n\n"
            f"DATA STRUCTURE (type sketch of each input):\n{shapes or '(no inputs)'}\n\n"
        )
        attempts: List[Dict[str, Any]] = []

        def figure_set(figures, source, design, *, skip_reason=None, warnings=()):
            listed = [
                {"id": f"{step.id}_fig{i}", "path": os.path.join(rel_dir, f["file"]).replace(os.sep, "/"),
                 "title": f["title"], "caption": f["caption"], "takeaway": f["takeaway"], "kind": f["kind"]}
                for i, f in enumerate(figures, 1)
            ]
            excluded: List[Dict[str, str]] = []
            for f in (design or {}).get("figures") or []:
                excluded += [e for e in f["excluded"] if e not in excluded]
            result = {
                "figures": listed,
                "excluded": excluded if listed else [],
                "figure_dir": rel_dir.replace(os.sep, "/"),
                "skipped": not listed,
                "skip_reason": skip_reason if not listed else None,
                "design": design,
                "code": source,
                "validation": {"attempts": len(attempts), "warnings": list(warnings)},
            }
            if kwargs.get("experiment_dir"):
                with open(os.path.join(experiment_dir, f"viz_attempts_{step.id}.json"), "w", encoding="utf-8") as fh:
                    json.dump(attempts, fh, indent=4, ensure_ascii=False, default=str)
            return {name: result for name in _output_names(step)}

        # ---- Stage 1: design -------------------------------------------------
        design: Optional[Dict[str, Any]] = None
        design_feedback = ""
        for d_attempt in range(1, max_design_attempts + 1):
            print(f"\tDesign attempt {d_attempt}...")
            reply = client.complete(
                role + load_prompt("visualization_design"),
                context + f"Design at most {n_max} figure(s). Reply with ONLY the JSON object." + design_feedback,
            )
            try:
                design = _normalise_design(_extract_json_object(reply), n_max)
            except (RunnerError, ValueError) as e:
                design_feedback = f"\n\nYour previous reply was invalid ({e}). Reply with ONLY the JSON object."
                continue
            if design["figures"] or design["no_visualization"]:
                break
            design_feedback = "\n\nYour previous design had no usable figures and no no_visualization reason."
            design = None
        attempts.append({"stage": "design", "design": design})
        if design is not None and design["no_visualization"]:
            print(f"\tvisualization: no figures by design ({design['no_visualization'][:200]})")
            _clear_figure_dir(out_dir)
            return figure_set([], None, design, skip_reason=design["no_visualization"])
        if design is None:
            print("\tvisualization: no valid design; writing code from the data alone.")
        design_text = (
            json.dumps(design["figures"], indent=2, ensure_ascii=False) if design
            else f"(no design available: design at most {n_max} figure(s) yourself, following the same "
                 "principles: show what answers the USER QUESTION, leave out bookkeeping)"
        )

        # ---- Stage 2: code, run, check, repair -------------------------------
        system = role + load_prompt("visualization_code")
        base_user = (
            context
            + f"FIGURE DESIGN (implement exactly):\n{design_text}\n\n"
            + "Reply with one ```python block containing the complete module."
        )
        best: Optional[Dict[str, Any]] = None
        feedback = ""
        skip_reason: Optional[str] = None
        # Colours assigned before this step; every attempt starts from them, and only
        # the accepted attempt's assignments are kept (a rejected attempt that drew,
        # say, "invalid" must not reserve a colour for it).
        base_palette = _read_palette(palette_path)
        for attempt in range(1, max_attempts + 1):
            print(f"\tAttempt {attempt}...")
            reply = client.complete(system, base_user + feedback)
            blocks = _CODE_BLOCK_RE.findall(reply)
            no_viz = _NO_VIZ_RE.match(reply)
            if not blocks and no_viz:
                skip_reason = no_viz.group(1).strip() or "the model judged that no figure would help"
                attempts.append({"attempt": attempt, "skipped": skip_reason})
                break
            source = max((b.strip("\n") for b in blocks), key=len) if blocks else reply.strip()
            _clear_figure_dir(out_dir)
            _write_palette(palette_path, base_palette)
            returned, error = _run_visualization_code(
                source, data, out_dir, timeout_seconds=timeout_seconds,
                python_executable=python_executable, palette_path=palette_path,
            )
            attempt_palette = _read_palette(palette_path)
            if error:
                figures, hard, soft = [], ["make_figures() failed:\n" + error], []
            elif returned == []:
                skip_reason = "the plotting code returned no figures"
                figures, hard, soft = [], [], []
            else:
                figures, hard, soft = _check_figures(returned, out_dir, n_max, design)
            record = {"attempt": attempt, "source": source, "returned": returned,
                      "hard_problems": hard, "soft_problems": soft}
            attempts.append(record)
            if figures and (best is None or (len(hard), len(soft)) < (len(best["hard_problems"]), len(best["soft_problems"]))):
                # Snapshot the files of this attempt: the next attempt clears the directory.
                snapshot = {}
                for f in figures:
                    with open(os.path.join(out_dir, f["file"]), "rb") as fh:
                        snapshot[f["file"]] = fh.read()
                best = {**record, "figures": figures, "files": snapshot, "palette": attempt_palette}
            if returned == [] and not error:
                break
            if figures and not hard and not soft:
                break
            feedback = (
                "\n\nYOUR PREVIOUS CODE:\n```python\n" + source + "\n```\n"
                + (f"IT RETURNED:\n{_as_text(returned, 2000)}\n" if returned is not None else "")
                + "PROBLEMS:\n" + "\n".join(f"- {p}" for p in hard + soft)
                + "\nFix these problems and reply with the complete corrected module in one ```python block."
            )

        _write_palette(palette_path, best["palette"] if best is not None else base_palette)
        if best is None:
            last = attempts[-1] if attempts else {}
            reason = skip_reason or "; ".join(last.get("hard_problems") or []) or "no working plotting code"
            if fail_on_error and not skip_reason:
                raise RunnerError(f"visualization step '{step.id}' produced no figure: {reason}")
            _clear_figure_dir(out_dir)
            print(f"\tvisualization: no figures ({reason[:200]})")
            return figure_set([], None, design, skip_reason=reason)

        # Restore the best attempt's files (a later, worse attempt may have replaced them).
        _clear_figure_dir(out_dir)
        for name, blob in best["files"].items():
            with open(os.path.join(out_dir, name), "wb") as fh:
                fh.write(blob)
        if kwargs.get("experiment_dir"):
            with open(os.path.join(experiment_dir, f"intermediate_{step.id}.py"), "w", encoding="utf-8") as fh:
                print(best["source"], file=fh)
        warnings = best["hard_problems"] + best["soft_problems"]
        if warnings:
            print(f"\tvisualization warnings: {warnings}")
        print(f"\tvisualization: saved {len(best['figures'])} figure(s) to '{out_dir}'.")
        return figure_set(best["figures"], best["source"], design, warnings=warnings)

    return run


def _is_figure_set(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("figures"), list) and "figure_dir" in value


# --------------------------------------------------------------------------- #
# clarification
# --------------------------------------------------------------------------- #
def make_clarification_runner(
    llm: Optional[LLMClient] = None,
    *,
    handler: Optional[Callable[[str, "PlanStep"], str]] = None,
    pause: bool = True, **kwargs
) -> ComponentRunner:
    """clarification: ask the user a targeted question.

    Behaviour when the question is generated:
      * if ``handler`` is given, it is called as ``handler(question, step)`` and
        its return value (the user's answer) is stored under the step's outputs —
        execution continues;
      * else if ``pause`` (default), raise :class:`ClarificationRequested` so the
        caller can obtain an answer and re-run;
      * else, store the question itself as the output and continue.
    """
    client = llm or MirascopeLLM()

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        produced = _llm_component(step, inputs, ctx, llm=client, extra_instructions=load_prompt("clarification"), **kwargs)
        # The generated question is whatever the model put in the (usually single)
        # declared output; fall back to the first value.
        question = next(iter(produced.values()), "Could you clarify your request?")
        if not isinstance(question, str):
            question = _as_text(question)

        if handler is not None:
            answer = handler(question, step)
            return {name: answer for name in _output_names(step)} or {}
        if pause:
            raise ClarificationRequested(question, step_id=step.id)
        return produced

    return run


# --------------------------------------------------------------------------- #
# dataset_selection (deterministic; filesystem-aware with a manifest fallback)
# --------------------------------------------------------------------------- #
# Minimal UD language-code -> language-name map (extend as needed).
_UD_LANG_NAMES = {
    "sl": "Slovenian", "fr": "French", "en": "English", "de": "German",
    "es": "Spanish", "it": "Italian", "ru": "Russian", "cs": "Czech",
    "pl": "Polish", "pt": "Portuguese", "nl": "Dutch", "fi": "Finnish",
    "ar": "Arabic", "hi": "Hindi", "ja": "Japanese", "ko": "Korean",
    "zh": "Chinese", "tr": "Turkish", "uk": "Ukrainian", "hr": "Croatian",
}

# Curated fallback when no local UD data is available. Not filesystem-verified.
_UD_MANIFEST = {
    "sl": {"id": "UD_Slovenian-SSJ", "version": "2.x", "layers": ["UPOS", "FEATS", "DEPREL", "HEAD"]},
    "fr": {"id": "UD_French-GSD", "version": "2.x", "layers": ["UPOS", "FEATS", "DEPREL", "HEAD"]},
    "en": {"id": "UD_English-EWT", "version": "2.x", "layers": ["UPOS", "FEATS", "DEPREL", "HEAD"]},
    "de": {"id": "UD_German-GSD", "version": "2.x", "layers": ["UPOS", "FEATS", "DEPREL", "HEAD"]},
    "es": {"id": "UD_Spanish-AnCora", "version": "2.x", "layers": ["UPOS", "FEATS", "DEPREL", "HEAD"]},
    "it": {"id": "UD_Italian-ISDT", "version": "2.x", "layers": ["UPOS", "FEATS", "DEPREL", "HEAD"]},
    "ru": {"id": "UD_Russian-SynTagRus", "version": "2.x", "layers": ["UPOS", "FEATS", "DEPREL", "HEAD"]},
    "cs": {"id": "UD_Czech-PDT", "version": "2.x", "layers": ["UPOS", "FEATS", "DEPREL", "HEAD"]},
}


def _coerce_languages(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in re.split(r"[,\s]+", value) if p.strip()]
    if isinstance(value, dict):
        return _coerce_languages(value.get("languages") or value.get("langs"))
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for v in value:
            out.extend(_coerce_languages(v))
        return out
    return []


def _scan_ud_root(root: Path, lang_code: str) -> Optional[Dict[str, Any]]:
    """Find the largest UD treebank for a language under a UD data root."""
    name = _UD_LANG_NAMES.get(lang_code.lower())
    if not name:
        return None
    candidates = sorted(root.glob(f"UD_{name}-*"))
    best: Optional[Dict[str, Any]] = None
    best_size = -1
    for d in candidates:
        conllu = list(d.glob("*.conllu"))
        if not conllu:
            continue
        size = sum(f.stat().st_size for f in conllu)
        if size > best_size:
            train = next((f for f in conllu if "train" in f.name), conllu[0])
            best = {
                "id": d.name,
                "language": lang_code,
                "path": str(train),
                "dir": str(d),
                "format": "conllu",
                "bytes": size,
                "layers_present": _peek_layers(train),
                "source": "filesystem",
            }
            best_size = size
    return best


def _peek_layers(conllu: Path) -> List[str]:
    """Cheap check that HEAD/DEPREL columns are populated in the first token rows."""
    present = set()
    try:
        with conllu.open(encoding="utf-8", errors="replace") as fh:
            seen = 0
            for line in fh:
                if not line.strip() or line.startswith("#"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) >= 10:
                    if cols[3] and cols[3] != "_":
                        present.add("UPOS")
                    if cols[5] and cols[5] != "_":
                        present.add("FEATS")
                    if cols[6] and cols[6] != "_":
                        present.add("HEAD")
                    if cols[7] and cols[7] != "_":
                        present.add("DEPREL")
                seen += 1
                if seen >= 50:
                    break
    except OSError:
        pass
    return sorted(present)


def make_dataset_selection_runner(
    *,
    data_root: Optional[str] = None,
    default_manifest: Optional[Dict[str, Dict[str, Any]]] = None,
    **kwargs
) -> ComponentRunner:
    """dataset_selection: choose concrete UD treebanks for the target languages.

    Resolution order per language:
      1. If a UD data root is available (``data_root`` here, or a ``data_root`` /
         ``corpus_root`` / ``ud_root`` input), scan it and pick the largest
         matching treebank, recording the real path, byte size, and which
         annotation layers are actually populated.
      2. Otherwise fall back to a curated manifest (ids/versions only, flagged as
         not filesystem-verified).
    Selects data only; it does not read or compute over the corpus contents.
    """
    from dataset_selection_component import run_dataset_selection
    manifest = default_manifest or _UD_MANIFEST

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        _experiment_dir = kwargs["experiment_dir"] if "experiment_dir" in kwargs else "."
        root_str = data_root if data_root is not None else "UD_data"
        # TODO: unhack this
        with open(os.path.join(_experiment_dir, "user_query.txt"), "r") as _f:
            _user_query = _f.read().strip()

        _res = run_dataset_selection(_user_query)

        with open(os.path.join(_experiment_dir, f"intermediate_{step.id}.py"), "w") as _f_int:
            print(_res["code"].strip(), file=_f_int)

        # TODO: currently simplifying -> taking 1 treebank per language (sufficient for most cases)
        _pairs = _res["output"].items()
        selected = list(map(lambda _tup: _tup[1][0], _pairs))
        langs = list(map(lambda _tup: _tup[0], _pairs))
        notes = []

        result = {"treebanks": selected, "requested_languages": langs, "notes": notes}
        report = {"selected": len(selected), "requested": len(langs), "notes": notes}

        return _route_outputs(step, result=result, report=report)

    return run


# --------------------------------------------------------------------------- #
# code_execution (deterministic; sandboxed-ish subprocess)
# --------------------------------------------------------------------------- #
# Harness run in the child process. argv: [harness.py, payload.json, usercode.py]
# payload.json = {"treebanks": [...], "entrypoint": <name or null>}
_HARNESS = r'''
import json, sys, io, contextlib, traceback

payload_path, code_path = sys.argv[1], sys.argv[2]
with open(payload_path, "r", encoding="utf-8") as fh:
    payload = json.load(fh)
treebanks = payload.get("treebanks", [])
entry = payload.get("entrypoint")

with open(code_path, "r", encoding="utf-8") as fh:
    source = fh.read()

ns = {"__name__": "__main__", "treebanks": treebanks}
result = None
err = None
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(source, "<generated>", "exec"), ns)
        candidates = [entry] if entry else ["run", "main", "analyze", "extract", "compute"]
        fn = None
        for c in candidates:
            if c and callable(ns.get(c)):
                fn = ns[c]; break
        if fn is not None:
            result = fn(treebanks)
        elif "RESULT" in ns:
            result = ns["RESULT"]
        else:
            err = "no entrypoint (run/main/analyze/extract/compute) or RESULT found"
except Exception:
    err = traceback.format_exc()

out = {"result": result, "stdout": buf.getvalue(), "error": err}
sys.stdout.write("<<<HARNESS_JSON>>>")
sys.stdout.write(json.dumps(out, default=str))
'''


def _posix_limits(cpu_seconds: int, mem_bytes: int):
    def _apply():
        import resource

        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        except (ValueError, OSError):
            pass
        if mem_bytes:
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass

    return _apply


def make_code_execution_runner(
    *,
    timeout_seconds: int = 60,
    cpu_seconds: int = 30,
    mem_bytes: int = 1024 * 1024 * 1024,
    sandbox_command: Optional[Sequence[str]] = None,
    python_executable: Optional[str] = None,
    data_root: str = DEFAULT_UD_ROOT,
    **kwargs
) -> ComponentRunner:
    """code_execution: run a code artifact against selected treebanks.

    Loads the full selected treebanks with :func:`load_treebanks` (the same
    structure code_generation test-ran the code on) and stores ``solve(treebanks)``
    in the step's first output. The code currently runs in-process; the
    subprocess/sandbox parameters below are kept for a future sandboxed harness.

    Consumes a code artifact (from code_generation) and a treebank set (from
    dataset_selection), runs the artifact's entrypoint on the treebanks in a
    fresh subprocess, and captures the returned value, stdout, errors, and exit
    status. It interprets nothing — that is result_analysis's job.

    Safety: the child runs with ``-I`` (isolated), a wall-clock ``timeout``, and,
    on POSIX, CPU/address-space rlimits. THIS IS NOT A SECURITY SANDBOX. For
    untrusted/model-written code, pass ``sandbox_command`` to prefix the child
    (e.g. ``["docker","run","--rm","--network=none", ...]`` or a firejail/gVisor
    wrapper) and mount data read-only.
    """
    import subprocess  # local import keeps module import lightweight

    py = python_executable or sys.executable

    def _code_artifact(inputs: Dict[str, Any]) -> Dict[str, Any]:
        val = _find_input(
            inputs,
            prefer_params=("code", "script", "program", "artifact", "extraction_code"),
            predicate=lambda v: (isinstance(v, dict) and "source" in v)
            or (isinstance(v, str) and ("def " in v or "\n" in v)),
        )
        if val is None:
            raise CodeExecutionError("code_execution: no code artifact among the inputs.")
        return _normalise_code_artifact(val)

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        artifact = _code_artifact(inputs)
        if (artifact.get("language") or "python").lower() != "python":
            raise CodeExecutionError(
                f"code_execution only runs Python here; got language {artifact.get('language')!r}."
            )
        selection, found_in = _resolve_treebank_selection(inputs, ctx)
        if found_in == "memory":
            print(f"\tcode_execution: no treebanks among the inputs; using {selection} from memory.")
        treebanks = load_treebanks(selection, data_root)
        if not treebanks:
            raise CodeExecutionError(f"code_execution: none of the selected treebanks was found under '{data_root}'.")
        cached = _RESULT_CACHE.get(_result_key(artifact["source"], treebanks))
        if cached is not None:
            print("\tcode_execution: reusing the result of code_generation's test run on the same data.")
            func_output = json.loads(cached)
        else:
            func_output = _call_solve(artifact["source"], treebanks)
            _remember_result(artifact["source"], treebanks, func_output)
        hard, soft = _result_problems(func_output, sum(len(tb["treebank_data"]) for tb in treebanks))
        if hard or soft:
            print(f"\tcode_execution WARNING for step '{step.id}': {hard + soft}")

        returned_res = {o.name: None for o in step.outputs}
        returned_res[step.outputs[0].name] = func_output  # TODO: hack -> assume the right variable is the one that is "first" in the dict
        return returned_res

    return run


# --------------------------------------------------------------------------- #
# Assemble the {component_name: runner} map for PlanExecutor.
# --------------------------------------------------------------------------- #
def build_runners(
    llm: Optional[LLMClient] = None,
    *,
    clarification_handler: Optional[Callable[[str, "PlanStep"], str]] = None,
    clarification_pause: bool = True,
    data_root: Optional[str] = None,
    dataset_manifest: Optional[Dict[str, Dict[str, Any]]] = None,
    code_exec: Optional[Dict[str, Any]] = None,
    references_path: Optional[str] = "references.json",
    embedder: Optional[Embedder] = None,
    example_providers: Optional[Dict[str, ComponentExampleProvider]] = None,
    code_llm: Optional[LLMClient] = None,
    code_generation: Optional[Dict[str, Any]] = None,
    visualization: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, ComponentRunner]:
    """Build a runner for every concrete component (``subplan`` is executor-handled).

    Parameters
    ----------
    llm:
        Shared :class:`LLMClient` for the reasoning components. Defaults to
        :class:`MirascopeLLM`. Pass :class:`EchoLLM` (or your own) to avoid the
        network — the deterministic runners don't use it.
    clarification_handler / clarification_pause:
        How the clarification component behaves (see make_clarification_runner).
    data_root:
        UD data root (default "UD_data") for dataset_selection, the test runs of
        code_generation, and code_execution.
    dataset_manifest:
        Override the fallback treebank manifest.
    code_exec:
        kwargs forwarded to make_code_execution_runner
        (timeout_seconds, cpu_seconds, mem_bytes, sandbox_command, python_executable).
    example_providers:
        In-context example providers keyed by component name, e.g.
        ``{"operationalize": build_example_provider("operationalize", "manual"),
        "code_generation": build_example_provider("code_generation", "rag", runs_root=...)}``.
        Components without an entry run without examples. Only components in
        ICL_SUPPORTED_COMPONENTS are accepted.
    code_llm:
        Optional separate (stronger) client for code_generation, e.g.
        ``MirascopeLLM("openai/gpt-5-mini")``. Defaults to ``llm``.
    code_generation:
        kwargs forwarded to make_code_generation_runner
        (max_test_sentences, max_attempts, test_timeout_seconds).
    visualization:
        kwargs forwarded to make_visualization_runner
        (max_attempts, max_figures, timeout_seconds, python_executable,
        figures_subdir, fail_on_error). It uses ``code_llm`` like code_generation.
    """
    client = llm or MirascopeLLM()
    ud_root = data_root or DEFAULT_UD_ROOT
    code_exec = {"data_root": ud_root, **(code_exec or {})}
    code_generation = code_generation or {}
    example_providers = {k: v for k, v in (example_providers or {}).items() if v is not None}
    if "operationalize" not in example_providers:
        example_providers["operationalize"] = build_example_provider("operationalize", mode="manual",
                                                                     manual_k=2)
    if "code_generation" not in example_providers:
        example_providers["code_generation"] = build_example_provider(
            "code_generation", "manual", runs_root="EXPERIMENT_RUNS", manual_k=2
        )

    unsupported = sorted(set(example_providers) - ICL_SUPPORTED_COMPONENTS)
    if unsupported:
        raise ValueError(
            f"In-context examples are not supported yet for {unsupported}; "
            f"supported: {sorted(ICL_SUPPORTED_COMPONENTS)}."
        )
    return {
        "operationalize": make_operationalize_runner(
            client,
            example_provider=example_providers.get("operationalize"),
            experiment_dir=kwargs.get("experiment_dir", None),
        ),
        "dataset_selection": make_dataset_selection_runner(
            data_root=data_root, default_manifest=dataset_manifest, experiment_dir=kwargs.get("experiment_dir", None)
        ),
        "code_generation": make_code_generation_runner(
            code_llm or client,
            example_provider=example_providers.get("code_generation"),
            data_root=ud_root,
            experiment_dir=kwargs.get("experiment_dir", None),
            **code_generation,
        ),
        "code_execution": make_code_execution_runner(**code_exec, experiment_dir=kwargs.get("experiment_dir", None)),
        "result_analysis": make_result_analysis_runner(client, experiment_dir=kwargs.get("experiment_dir", None)),
        "visualization": make_visualization_runner(
            code_llm or client, experiment_dir=kwargs.get("experiment_dir", None), **(visualization or {})
        ),
        "answer_summarization": make_answer_summarization_runner(client, experiment_dir=kwargs.get("experiment_dir", None)),
        "further_reading": make_further_reading_runner(
            references_path=references_path, embedder=embedder, experiment_dir=kwargs.get("experiment_dir", None)
        ),
        "clarification": make_clarification_runner(
            client, handler=clarification_handler, pause=clarification_pause, experiment_dir=kwargs.get("experiment_dir", None)
        ),
    }


if __name__ == "__main__":
    pass