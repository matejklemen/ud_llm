"""Hand-written in-context examples of good analysis code.

Each example's spec input is the output of the matching operationalize example
(components/operationalize/examples.py), so the two components' examples form
one consistent chain. The sources follow the code_generation contract (see the
component's prompt) and were run on hand-checked CoNLL-U (via `conllu`).
Edit or extend them to teach different habits.
"""
from __future__ import annotations

import ast
from typing import Any, Dict, List

from ..code_artifact import normalise_code_artifact
from ..icl import ComponentExample, register_examples
from ..operationalize import default_operationalize_examples
from .spec import NAME

# Shown above the examples: what they are meant to teach.
PRACTICE_HINT = (
    "implementing exactly what the spec says, robust handling of CoNLL-U tokens "
    "(multiword-token ranges and empty nodes have non-integer ids, FEATS may be "
    "missing, DEPREL may carry subtypes), and compliance with the code-artifact "
    "contract. Write the logic YOUR spec asks for; do not carry over example logic "
    "your spec does not require"
)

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
    problems: List[str] = []
    for name, value in ex.outputs.items():
        art = normalise_code_artifact(value)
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


register_examples(NAME, default_code_generation_examples, hint=PRACTICE_HINT, validator=validate_code_generation_example)
