"""How the planner sees the dataset_selection component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it, and every
runner's system prompt opens with ``purpose`` and ``limitations``.
"""

NAME = "dataset_selection"

SPEC = {
    "name": NAME,
    "purpose": (
        "Choose concrete UD treebanks for the languages the user query is about. "
        "Unless specifically asked, select one treebank per language."
    ),
    "inputs": (
        "The user query (always available). Optionally, as hints: the target languages "
        "and the operationalized spec."
    ),
    "produces": (
        "A treebank set: {'treebanks': [treebank ids], 'requested_languages': [UD language "
        "names, parallel to 'treebanks'], 'selections': [per-treebank details incl. language "
        "code and size], 'notes': [...]}."
    ),
    "limitations": (
        "Selects data only; does not read or compute over corpus contents. Can only choose "
        "treebanks listed in the UD metadata."
    ),
}
