"""Settings of the web interface. This is the only file to edit."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

HOST = "127.0.0.1"  # this computer only: there is no login yet, so do not open it to a network
PORT = int(os.environ.get("PORT", "5000"))

# One folder per user: users/<user>/experiments and users/<user>/settings.
USERS_DIR = PROJECT_DIR / "users"
DEFAULT_USER = "local"

# Runs made from the command line; shown next to the user's own experiments.
COMMAND_LINE_RUNS = PROJECT_DIR / "EXPERIMENT_RUNS"

# ---- new experiments ----
# The models offered on the page (mirascope ids, "<provider>/<name>"); the first is preselected.
# A model with a "warning" has to be confirmed by the user before it is selected.
MODELS = [
    {"name": "openai/gpt-6-luna"},
    {
        "name": "openai/gpt-6-sol",
        "warning": "This model is much more expensive than openai/gpt-6-luna, and one experiment "
                   "calls it many times: for the plan and for most of its steps.",
    },
]
# Shown under the question box; clicking one fills it in. An empty list shows none.
EXAMPLE_QUESTIONS = [
    "What is the dominant word order in Slovenian?",
    "Kateri skloni so v slovenščini najpogostejši?",
    "Write a chapter about adjectival modifiers in English, and compare them with Slovenian",
]
# The preselected user profile: a profile's name, or "auto" to detect it from the question.
DEFAULT_PROFILE = "general"
# How "auto" detects it: "decisions" (OpenAI's Decisions API, else the chosen model) or "llm" (the chosen model).
PROFILE_DETECTION = "decisions"
# Whether "Ask me if unclear" is switched on at first: the planner may then add a step that
# asks the user something, and the experiment waits for the answer.
DEFAULT_CLARIFICATION = False

# ---- the back room ----
# Every prompt can be read there; these can also be changed ("*" stands for anything).
# E.g. add "result_analysis/main". Some prompts describe a reply format that the agent
# relies on: their descriptions say so, and changing that part makes the step fail.
EDITABLE_PROMPTS = ["answer_summarization/*"]
