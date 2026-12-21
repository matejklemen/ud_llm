"""System settings: where they are stored, and the catalogue of every editable prompt.

Settings are plain files in one directory: ``$SYSTEM_SETTINGS_DIR`` if set,
else ``SYSTEM_SETTINGS`` next to this module.

Every prompt -- the planner's, the shared component role, and each component's
own -- is an editable template registered in components/prompting.py, with one
API for viewing, checking, saving and resetting it (what a settings page needs)::

    import system_settings

    for spec in system_settings.prompt_specs():   # every prompt of the system
        spec.describe()        # key, description, variables, default and current
                               # text, where the current text comes from, warnings
    spec = system_settings.get_prompt("planner/main")
    spec.check(text)           # problems that would prevent saving / using it
    spec.save_override(text)   # -> SYSTEM_SETTINGS/planner/main.txt
    spec.reset_override()      # back to the shipped default (or the old location)

Prompts are read from disk whenever they are used, so a saved edit takes effect
at the next planner call or component step, without a restart.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from components.prompting import PromptSpec

SETTINGS_DIR_ENV = "SYSTEM_SETTINGS_DIR"
_DEFAULT_DIR = Path(__file__).resolve().parent / "SYSTEM_SETTINGS"

# The modules that register prompts. Importing them fills the prompt registry.
PROMPT_MODULES = (
    "planning.prompts",
    "components.common",
    "components.operationalize",
    "components.dataset_selection",
    "components.code_generation",
    "components.code_execution",
    "components.result_analysis",
    "components.visualization",
    "components.answer_summarization",
    "components.further_reading",
    "components.clarification",
    "user_profiles",
)

# Names the prompts had in the old catalogue of this module -> their keys now.
OLD_NAMES = {
    "planner": "planner/main",
    "component_role": "shared/component_role",
    "operationalize": "operationalize/main",
    "code_generation": "code_generation/main",
    "result_analysis": "result_analysis/main",
    "answer_summarization": "answer_summarization/main",
    "answer_summarization_figures": "answer_summarization/figures",
    "visualization_design": "visualization/design",
    "visualization_code": "visualization/code",
    "clarification": "clarification/main",
}


def settings_dir() -> Path:
    return Path(os.environ.get(SETTINGS_DIR_ENV) or _DEFAULT_DIR)


def prompt_specs() -> List["PromptSpec"]:
    """Every editable prompt of the system, sorted by key."""
    from components.prompting import list_prompt_specs

    for module in PROMPT_MODULES:
        importlib.import_module(module)
    return sorted(list_prompt_specs(), key=lambda s: s.key)


def get_prompt(key: str) -> "PromptSpec":
    """One prompt by key ('planner/main', 'operationalize/main', ...); old names
    such as 'planner' or 'component_role' are accepted too."""
    from components.prompting import get_prompt_spec

    prompt_specs()
    return get_prompt_spec(OLD_NAMES.get(key, key))


def load_prompt(name: str, **variables: object) -> str:
    """The current text of a prompt, with its ``{{variables}}`` filled in.
    Kept for old callers; new code uses the prompt specs directly."""
    spec = get_prompt(name)
    return spec.render(spec.load().text, **variables)


if __name__ == "__main__":
    print(f"Directory of system settings: {settings_dir()}")
    for _spec in prompt_specs():
        _info = _spec.describe()
        _where = ", ".join(_info["files"]) or _info["error"]
        print(f"  {_info['key']:32} {_info['origin']:16} {_where}")
