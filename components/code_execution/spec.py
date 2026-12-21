"""How the planner sees the code_execution component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it.
code_execution calls no model, so this is the only text about it that an LLM sees.
"""

NAME = "code_execution"

SPEC = {
    "name": NAME,
    "purpose": "Run generated code against the selected treebanks and capture results.",
    "inputs": "Generated code + resolved dataset paths.",
    "produces": "Raw numeric/tabular results (often counts), logs, and any errors.",
    "limitations": "Executes only; does not interpret results.",
}
