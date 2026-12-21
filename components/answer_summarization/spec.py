"""How the planner sees the answer_summarization component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it, and the
component's system prompt opens with ``purpose`` and ``limitations``.
"""

NAME = "answer_summarization"

SPEC = {
    "name": NAME,
    "purpose": "Write the final natural-language answer for the user.",
    "inputs": (
        "Analysed findings, the original query, and the stated assumptions; "
        "ideally also the operationalized spec, selected treebanks and generated code "
        "(for the Method section), the raw execution results (for example sentences) "
        "and the figures of a visualization step, if any."
    ),
    "produces": (
        "A grounded, readable Markdown answer with sections: Short answer, Explanation, "
        "Corpus evidence (with a small table and/or embedded figures where possible), and optionally "
        "Method and Further reading."
    ),
    "limitations": "Must not introduce claims unsupported by prior steps.",
}
