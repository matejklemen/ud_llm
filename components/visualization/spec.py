"""How the planner sees the visualization component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it, and the
component's system prompts open with ``purpose`` and ``limitations``.
"""

NAME = "visualization"

SPEC = {
    "name": NAME,
    "purpose": (
        "Design figures that make the answer to the user's question easy to see (leaving out "
        "bookkeeping such as invalid/skipped counts), then generate and run Python (matplotlib) "
        "code for them, e.g. a bar chart of a distribution or the same measure compared across "
        "languages. Use only when a figure adds clarity beyond a small table. A plan may have "
        "several visualization steps (e.g. one per language branch)."
    ),
    "inputs": (
        "The user query plus the raw execution results to plot (and optionally the analysed "
        "findings and the operationalized spec, for labels)."
    ),
    "produces": (
        "A figure set: image files saved in the experiment directory, each with a path, "
        "title and caption, for answer_summarization to embed."
    ),
    "limitations": (
        "Plots only numbers present in its inputs; does not read treebanks, compute new "
        "statistics, or interpret results. Not for single-number answers."
    ),
}
