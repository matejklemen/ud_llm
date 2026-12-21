"""How the planner sees the operationalize component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it, and the
component's system prompt opens with ``purpose`` and ``limitations``.
"""

NAME = "operationalize"

SPEC = {
    "name": NAME,
    "purpose": (
        "Turn a potentially vague linguistic notion in the user query into a more precise and measurable "
        "specification over UD annotation layers. Assume an interpretation. Avoid over-explaining and "
        "over-specifying the phenomenon."
    ),
    "inputs": "The raw query and any clarified intent.",
    "produces": (
        "A formal spec: a concise detailed definition of the studied phenomenon, how it relates to the "
        "Universal Dependencies fields (UPOS, FEATS, DEPREL, HEAD, ...), and any comparison dimensions present."
    ),
    "limitations": "Does not touch data or write code; pure reasoning.",
}
