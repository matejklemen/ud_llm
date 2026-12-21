"""How the planner sees the code_generation component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it, and the
component's system prompt opens with ``purpose`` and ``limitations``.
"""

NAME = "code_generation"

SPEC = {
    "name": NAME,
    "purpose": (
        "Generate CoNLL-U-processing code for the studied phenomenon. Handles examples where the "
        "phenomenon cannot be studied separately."
    ),
    "inputs": "The operationalized spec and selected treebanks.",
    "produces": "Executable code (e.g. a script/function) plus its intended output schema.",
    "limitations": "Writes code; does not run it (see code_execution).",
}
