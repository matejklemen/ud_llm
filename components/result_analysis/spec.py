"""How the planner sees the result_analysis component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it, and the
component's system prompt opens with ``purpose`` and ``limitations``.
"""

NAME = "result_analysis"

SPEC = {
    "name": NAME,
    "purpose": "Interpret raw results: compare, test, and flag confounds.",
    "inputs": "Raw results from one or more computation steps.",
    "produces": (
        "Structured findings: comparisons, effect sizes / significance where "
        "applicable, and caveats (corpus size, scheme differences, genre)."
    ),
    "limitations": "Analyses numbers; does not compute them or write prose answers.",
}
