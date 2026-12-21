"""How the planner sees the further_reading component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it.
further_reading calls no model to write text, so this is the only text about it
that an LLM sees.
"""

NAME = "further_reading"

SPEC = {
    "name": NAME,
    "purpose": (
        "Retrieve references relevant to the studied phenomenon from a database of verified "
        "references (semantic search)."
    ),
    "inputs": "The original query and, ideally, the operationalized spec.",
    "produces": "A ranked list of verified references (author, title, summary, similarity score).",
    "limitations": "Only returns database entries; does not write prose or invent references.",
}
