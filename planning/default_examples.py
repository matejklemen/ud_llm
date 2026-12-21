"""Hand-written examples of good planning practice, shown to the planner.

One single-language query and one two-language comparison, chosen to cover the
patterns the planner prompt asks for. The operationalize and code_generation
components' own examples (components/*/examples.py) use the same queries, so
the planner and the components teach consistent habits. Extend or replace these
for your setting.
"""
from __future__ import annotations

from typing import Any

from components.visualization import NAME as VISUALIZATION

from .examples import PlanExample
from .plan import QUERY_INPUT, ExperimentPlan, InputBinding, OutputVar, PlanStep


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
