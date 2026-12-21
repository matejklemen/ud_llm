"""Hand-written in-context examples of good operationalizations.

Shown to the model before the step (see components/icl.py); edit or extend them
to teach different habits. The code_generation examples take the specs below as
their inputs, so the two components' examples form one consistent chain.
"""
from __future__ import annotations

from typing import List

from ..icl import ComponentExample, register_examples
from .spec import NAME

# Shown above the examples: what they are meant to teach.
PRACTICE_HINT = "level of detail, structure, use of UD fields, explicitness"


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


register_examples(NAME, default_operationalize_examples, hint=PRACTICE_HINT)
