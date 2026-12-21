"""How the planner sees the clarification component.

Edit this when the component's behaviour changes: the planner's component menu
(planning/registry.py) is built from it, and the
component's system prompt opens with ``purpose`` and ``limitations``. The
wording keeps clarification a last resort: the planner should prefer stating
an assumption. When clarification is turned off for an experiment, the planner
is not offered this component at all.
"""

NAME = "clarification"

SPEC = {
    "name": NAME,
    "purpose": (
        "Ask the user a targeted question when an ambiguity is too costly "
        "to resolve by assumption. Use sparingly."
    ),
    "inputs": "The specific ambiguity and the candidate interpretations.",
    "produces": (
        "The user's answer to a targeted question, as {question, answer, answered_by}; "
        "execution pauses until answered."
    ),
    "limitations": "Prefer stating an assumption over asking, unless the guess is high-risk.",
}
