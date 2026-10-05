from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Protocol, Sequence

from tqdm import tqdm

if TYPE_CHECKING:  # keep this module importable without the planner present
    from experiment_planning_component import ExecutionContext, PlanStep

# A runner takes (step, resolved_inputs, ctx) and returns {output_name: value}.
ComponentRunner = Callable[["PlanStep", Dict[str, Any], "ExecutionContext"], Dict[str, Any]]

DEFAULT_MODEL = "openai/gpt-5-mini"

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
    "make_clarification_runner",
    "make_dataset_selection_runner",
    "make_code_execution_runner",
    "build_runners",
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

        @llm.call(provider="openai", model="gpt-5-nano", **self.params)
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
    **kwargs
) -> Dict[str, Any]:
    """Drive one LLM-backed step: prompt with all inputs + the component's own
    spec, and require a JSON object keyed by the declared output names."""
    purpose, limits = _purpose_and_limits(step, ctx)
    names = _output_names(step)

    system = (
        f"You are the '{step.component}' component of a Universal Dependencies "
        f"grammatical-analysis agent.\n"
        f"Purpose: {purpose}\n"
        f"You MUST NOT do the following (component limitations): {limits}\n"
        "Work only from the inputs you are given; do not invent data you were not "
        "handed. Be precise and faithful to the step's description."
    )
    if extra_instructions:
        system += "\n" + extra_instructions

    base_user = (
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
def make_operationalize_runner(llm: Optional[LLMClient] = None, **kwargs) -> ComponentRunner:
    """operationalize: turn a fuzzy notion into a measurable spec over UD layers."""
    client = llm or MirascopeLLM()
    extra = (
        "The spec must be concise and written as a sequence of sentences. "
        "If helpful, disambiguate complex terms using concrete UD fields (UPOS, FEATS, DEPREL, HEAD, "
        "DEPS, LEMMA). Prefer an algorithmic description as the spec will be passed to code generation. "
        "Make the output schema explicit."
    )

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        return _llm_component(step, inputs, ctx, llm=client, extra_instructions=extra, **kwargs)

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
    extra = (
        "Interpret only the numbers you are given; do not recompute or fabricate. "
        "Report comparisons and magnitudes; where applicable note effect sizes / "
        "significance. Always flag confounds explicitly: corpus size, annotation-"
        "scheme differences, and genre/register. Do not write the final user answer."
    )

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        trimmed = _cap_examples(inputs, k=3)  # max 3 examples per answer option
        return _llm_component(step, trimmed, ctx, llm=client, extra_instructions=extra, **kwargs)

    return run


ANSWER_SUMMARIZATION_STRUCTURE = textwrap.dedent(
    """\
    Write a clear, grounded answer for the end user, formatted as a single Markdown
    string with the sections below. Each section is introduced by a level-3
    heading (e.g. "### 1. Short answer"). Put this whole Markdown answer into the
    output variable that holds the user-facing answer; if several outputs are
    declared, fill the others as their descriptions require. Be careful about including 
    the appropriate amount of empty lines between sections so that the Markdown renders correctly.

    1. Short answer -- one or two sentences directly answering the question.
    2. Explanation -- explain the phenomenon in clear terms. Mention relevant
       linguistic factors (e.g. variation, information structure, register) where
       appropriate. General linguistic background is allowed here, but keep it
       clearly separate from what the corpus results show.
    3. Corpus evidence -- summarize the statistical results from the analysis.
       Every number must match the inputs exactly; do not round differently,
       recompute, or add figures that are not given. If possible, present the
       distribution as a small Markdown table, otherwise as a concise description.
       State the limits/caveats of the evidence (corpus size, annotation scheme,
       genre/register). If the inputs contain example sentences, add a few
       representative ones (1-3 per answer option, using each example's "answer"
       field), quoted verbatim with their treebank and sent_id, with the relevant 
       word(s) in bold. Only use sentences, IDs and links that appear in the inputs -- 
       never invent them.
    4. Method (optional) -- briefly say how the result was obtained (treebanks
       used, dependency relations / features queried, counting method). If the
       generated analysis code is among the inputs, base this on what the code
       actually does (filters, relations, features, how counts are formed),
       described in plain language -- do not paste the code. Include only details
       present in the inputs; omit the section if there are none.
    5. Further reading (optional) -- point to relevant grammars, papers, or
       documentation (e.g. the Universal Dependencies guidelines for the relations
       involved). Only cite sources you are certain exist; omit the section
       rather than guess.

    Introduce NO empirical claim that is not supported by the inputs.
    Omitted optional sections should not appear at all (no empty headings)."""
)

def make_answer_summarization_runner(llm: Optional[LLMClient] = None, **kwargs) -> ComponentRunner:
    """answer_summarization: write the grounded final answer for the user."""
    client = llm or MirascopeLLM()
    extra = ANSWER_SUMMARIZATION_STRUCTURE

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        trimmed = _cap_examples(inputs, k=3)  # max 3 examples per answer option
        return _llm_component(step, trimmed, ctx, llm=client, extra_instructions=extra, **kwargs)

    return run


# --------------------------------------------------------------------------- #
# code_generation (LLM-backed, but shaped so code_execution can run the result)
# --------------------------------------------------------------------------- #
# A "code artifact" is the interchange format between code_generation and
# code_execution. Either a bare Python source string, or:
#   {"language": "python", "source": "...", "entrypoint": "run",
#    "output_schema": {...}}
# The harness (see code_execution) calls `entrypoint(treebanks)` — or, if no
# entrypoint, the first of run/main/analyze/extract/compute it finds, or a
# module-level RESULT — and captures the returned JSON-serialisable value.
CODE_ARTIFACT_CONTRACT = textwrap.dedent(
    """\
    Emit runnable Python. Structure it as a code artifact object with keys:
      - "language": "python"
      - "source": the full Python source as a string. The entrypoint function should be called "solve"
      - "entrypoint": the name of a function taking one argument `treebanks`
        (a list of dicts, each with at least "id", "language", "path", "treebank_data")
        and returning a JSON-serialisable result (prefer a dict/table of the
        proportions defined in the spec). Should be "solve".
      - "output_schema": a short JSON object describing the shape of the result.
    The source must be self-contained (standard libraries; do not assume other third-party packages). 
    The treebanks will be read in advance and passed as arguments. Each treebank is a list of lists of tokens. 
    Each token is a dictionary with the following properties (keys):
    'id': Word index, integer starting at 1 for each new sentence.
    'form': Word form or punctuation symbol.
    'lemma': Lemma or stem of word form.
    'upos': Universal part-of-speech tag. The possible values are 'ADJ' (adjective), 'ADP' (adposition), 'ADV' (adverb), 'AUX' (auxiliary), 'CCONJ' (coordinating conjunction), 'DET' (determiner), 'INTJ' (interjection), 'NOUN' (noun), 'NUM' (numeral), 'PART' (particle), 'PRON' (pronoun), 'PROPN' (proper noun), 'PUNCT' (punctuation), 'SCONJ' (subordinating conjunction), 'SYM' (symbol), 'VERB' (verb), 'X' (other).
    'xpos': Optional language-specific (or treebank-specific) part-of-speech / morphological tag; underscore (_) if not available.
    'feats': List of morphological features from the universal feature inventory or from a defined language-specific extension; underscore (_) if not available.
    'head': Head of the current word, which is either a value of ID or zero (0).
    'deprel': Universal dependency relation to the HEAD (root if HEAD = 0) or a defined language-specific subtype of one. The possible values are 'acl' (clausal modifier of noun), 'advcl' (adverbial clause modifier), 'advmod' (adverbial modifier), 'amod' (adjectival modifier), 'appos' (appositional modifier), 'aux' (auxiliary), 'case' (case marking), 'cc' (coordinating conjunction), 'ccomp' (clausal complement), 'clf' (classifier), 'compound' (compound), 'conj' (conjunct), 'cop' (copula), 'csubj' (clausal subject), 'dep' (unspecified dependency), 'det' (determiner), 'discourse' (discourse element), 'dislocated' (dislocated element), 'expl' (expletive), 'fixed' (fixed multiword expression), 'flat' (flat expression), 'goeswith' (goes with), 'iobj' (indirect object), 'list' (list), 'mark' (marker), 'nmod' (nominal modifier), 'nsubj' (nominal subject), 'nummod' (numeric modifier), 'obj' (object), 'obl' (oblique nominal), 'orphan' (orphan), 'parataxis' (parataxis), 'punct' (punctuation), 'reparandum' (overriden disfluency), 'root' (root), 'vocative' (vocative), 'xcomp' (open clausal complement).
    'deps': Enhanced dependency graph in the form of a list of head-deprel pairs.
    'misc': Any other annotation.
    Each sentence (inner list) is a conllu TokenList and also has a `.metadata` dict, usually with
    'sent_id' and 'text' (if 'text' is missing, join the token forms).
    Alongside the statistics, the returned dict should contain a key "examples": a FLAT list of
    up to 3 short, representative sentences per answer option, each exactly of the form
    {"answer": <the answer option/category this sentence illustrates, using the same label as in
    the statistics>, "treebank": <id>, "sent_id": ..., "text": ..., "target": <form(s) of the
    relevant token(s)>}. Do not nest examples by category or treebank; use the "answer" key.
    Keep the statistics first and the "examples" key last in the returned dict.
    Do NOT print; return the result from the entrypoint function."""
)


def make_code_generation_runner(llm: Optional[LLMClient] = None, **kwargs) -> ComponentRunner:
    """code_generation: write CoNLL-U-processing code (does not run it)."""
    client = llm or MirascopeLLM()
    _experiment_dir = kwargs.get("experiment_dir", ".")

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        out = _llm_component(step, inputs, ctx, llm=client, extra_instructions=CODE_ARTIFACT_CONTRACT, **kwargs)
        # Normalise each produced value into a code-artifact dict so downstream
        # code_execution has a stable shape regardless of how the model replied.
        for name, val in list(out.items()):
            out[name] = _normalise_code_artifact(val)

        if "analysis_code" in out:
            with open(os.path.join(_experiment_dir, f"intermediate_{step.id}.py"), "w") as _f:
                print(out["analysis_code"]["source"], file=_f)

        return out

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
    extra = (
        "Ask ONE precise, minimal question that resolves the ambiguity with the "
        "least burden on the user. If helpful, list the candidate interpretations. "
        "Do not answer the question yourself."
    )

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        produced = _llm_component(step, inputs, ctx, llm=client, extra_instructions=extra, **kwargs)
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
    **kwargs
) -> ComponentRunner:
    """code_execution: run a code artifact against selected treebanks.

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

    def _extract_code(inputs: Dict[str, Any]) -> Dict[str, Any]:
        val = _find_input(
            inputs,
            prefer_params=("code", "script", "program", "artifact", "extraction_code"),
            predicate=lambda v: (isinstance(v, dict) and "source" in v)
            or (isinstance(v, str) and ("def " in v or "\n" in v)),
        )
        if val is None:
            raise CodeExecutionError("code_execution: no code artifact among the inputs.")
        return _normalise_code_artifact(val)

    def _extract_treebanks(inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
        val = _find_input(
            inputs,
            prefer_params=("treebanks", "datasets", "data", "corpus", "selected_treebanks"),
            predicate=lambda v: isinstance(v, dict) and "treebanks" in v,
        )
        if isinstance(val, dict) and "treebanks" in val:
            return [{_lang: _tbs} for _lang, _tbs in zip(val["requested_languages"], val["treebanks"])]

        if isinstance(val, list):
            return val
        return []

    def run(step: "PlanStep", inputs: Dict[str, Any], ctx: "ExecutionContext") -> Dict[str, Any]:
        artifact = _extract_code(inputs)
        treebanks = _extract_treebanks(inputs)
        treebanks_fmt = []
        # "id", "language", "path", "treebank_data"
        for _treebank_meta in treebanks:
            _tb_lang, _tb_id = tuple(_treebank_meta.items())[0]
            _fmt_tb = {"id": _tb_id, "language": _tb_lang}

            _data_dir = os.path.join("UD_data", _tb_id)
            for _fname in os.listdir(_data_dir):
                if _fname.endswith("train.conllu"):
                    _fmt_tb["path"] = os.path.join(_data_dir, _fname)
                    break

                if _fname.endswith("test.conllu"):
                    _fmt_tb["path"] = os.path.join(_data_dir, _fname)

            import conllu
            _treebank_data = []
            with open(_fmt_tb["path"]) as f_ud:
                for tokenlist in tqdm(conllu.parse_incr(f_ud), desc="Reading data"):
                    _treebank_data.append(tokenlist)
            _fmt_tb["treebank_data"] = _treebank_data
            treebanks_fmt.append(_fmt_tb)

        _extracted_inputs = {"code": artifact}
        _experiment_dir = kwargs["experiment_dir"] if "experiment_dir" in kwargs else "."

        if (artifact.get("language") or "python").lower() != "python":
            raise CodeExecutionError(
                f"code_execution only runs Python here; got language "
                f"{artifact.get('language')!r}."
            )

        _namespace = {"treebanks": treebanks_fmt}
        code_to_exec = f"{artifact['source']}\n\nfunc_output = solve(treebanks)"
        exec(code_to_exec, _namespace)
        func_output = _namespace["func_output"]

        returned_res = {o.name: None for o in step.outputs}
        returned_res[step.outputs[0].name] = func_output  # TODO: hack -> assume the right variable is the one that is "first" in the dict
        return returned_res

        # with tempfile.TemporaryDirectory() as tmp:
        #     tmp_path = Path(tmp)
        #     code_file = tmp_path / "usercode.py"
        #     code_file.write_text(artifact.get("source", ""), encoding="utf-8")
        #     harness_file = tmp_path / "harness.py"
        #     harness_file.write_text(_HARNESS, encoding="utf-8")
        #     payload_file = tmp_path / "payload.json"
        #     payload_file.write_text(
        #         json.dumps({"treebanks": treebanks, "entrypoint": artifact.get("entrypoint")}),
        #         encoding="utf-8",
        #     )
        #
        #     cmd = list(sandbox_command or []) + [
        #         py, "-I", str(harness_file), str(payload_file), str(code_file)
        #     ]
        #     preexec = _posix_limits(cpu_seconds, mem_bytes) if os.name == "posix" else None
        #
        #     timed_out = False
        #     try:
        #         proc = subprocess.run(
        #             cmd,
        #             capture_output=True,
        #             text=True,
        #             timeout=timeout_seconds,
        #             cwd=tmp,
        #             env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
        #             preexec_fn=preexec,  # type: ignore[arg-type]
        #         )
        #         stdout, stderr, returncode = proc.stdout, proc.stderr, proc.returncode
        #     except subprocess.TimeoutExpired as e:
        #         stdout = e.stdout or ""
        #         if isinstance(stdout, bytes):
        #             stdout = stdout.decode("utf-8", "replace")
        #         stderr = (e.stderr.decode("utf-8", "replace") if isinstance(e.stderr, bytes) else e.stderr) or ""
        #         returncode = -1
        #         timed_out = True
        #
        #     payload_result: Any = None
        #     harness_error: Optional[str] = None
        #     marker = "<<<HARNESS_JSON>>>"
        #     if marker in stdout:
        #         head, _, tail = stdout.partition(marker)
        #         stdout = head
        #         try:
        #             parsed = json.loads(tail)
        #             payload_result = parsed.get("result")
        #             harness_error = parsed.get("error")
        #             if parsed.get("stdout"):
        #                 stdout += parsed["stdout"]
        #         except Exception as e:  # noqa: BLE001
        #             harness_error = f"could not parse harness output: {e}"
        #
        #     report = {
        #         "returncode": returncode,
        #         "timed_out": timed_out,
        #         "stdout": stdout,
        #         "stderr": stderr,
        #         "error": harness_error,
        #         "n_treebanks": len(treebanks),
        #     }
        #
        #     return _route_outputs(step, result=payload_result, report=report)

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
        UD data root for dataset_selection's filesystem scan.
    dataset_manifest:
        Override the fallback treebank manifest.
    code_exec:
        kwargs forwarded to make_code_execution_runner
        (timeout_seconds, cpu_seconds, mem_bytes, sandbox_command, python_executable).
    """
    client = llm or MirascopeLLM()
    code_exec = code_exec or {}
    return {
        "operationalize": make_operationalize_runner(client, experiment_dir=kwargs.get("experiment_dir", None)),
        "dataset_selection": make_dataset_selection_runner(
            data_root=data_root, default_manifest=dataset_manifest, experiment_dir=kwargs.get("experiment_dir", None)
        ),
        "code_generation": make_code_generation_runner(client, experiment_dir=kwargs.get("experiment_dir", None)),
        "code_execution": make_code_execution_runner(**code_exec, experiment_dir=kwargs.get("experiment_dir", None)),
        "result_analysis": make_result_analysis_runner(client, experiment_dir=kwargs.get("experiment_dir", None)),
        "answer_summarization": make_answer_summarization_runner(client, experiment_dir=kwargs.get("experiment_dir", None)),
        "clarification": make_clarification_runner(
            client, handler=clarification_handler, pause=clarification_pause, experiment_dir=kwargs.get("experiment_dir", None)
        ),
    }


if __name__ == "__main__":
    pass