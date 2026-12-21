"""dataset_selection: choose UD treebanks for the languages a query is about.

Where to change what:
    spec.py        how the planner describes the component
    default_prompts/   the shipped prompt templates (main.txt, repair.txt)
    prompts.py     the prompts' variables, and how code is read from the reply
                   (custom prompts: SYSTEM_SETTINGS/dataset_selection/<name>.txt,
                   or prompt=... in code; see prompts.py)
    selection.py   the generate -> run -> validate -> repair loop and its rules
    metadata.py    reading the UD metadata, locating treebank files on disk
    sandbox.py     how generated code is executed
    schemas.py     result models (API / UI shape)
    runner.py      wiring into the plan executor
    evaluate.py    offline evaluation (python -m components.dataset_selection.evaluate)

Typical use outside the executor::

    from llm_backends import MirascopeLLM
    from components.dataset_selection import TreebankCatalog, select_treebanks

    result = select_treebanks("Word order in Slovenian?", MirascopeLLM("openai/gpt-5-mini"),
                              TreebankCatalog.from_file())
    result.selections   # [TreebankChoice(language='Slovenian', treebank='UD_Slovenian-SSJ', ...)]
"""
from .metadata import (
    DEFAULT_METADATA_PATH,
    DEFAULT_UD_ROOT,
    TreebankCatalog,
    TreebankInfo,
    load_metadata,
    treebank_file,
)
from .prompts import MAIN_PROMPT, REPAIR_PROMPT
from .runner import make_dataset_selection_runner
from .schemas import (
    DatasetSelectionRequest,
    DatasetSelectionResult,
    PromptUsage,
    SelectionAttempt,
    TreebankChoice,
)
from .selection import DatasetSelectionError, select_treebanks, validate_selection
from .spec import NAME, SPEC

__all__ = [
    "NAME",
    "SPEC",
    "DEFAULT_METADATA_PATH",
    "DEFAULT_UD_ROOT",
    "TreebankCatalog",
    "TreebankInfo",
    "load_metadata",
    "treebank_file",
    "DatasetSelectionRequest",
    "DatasetSelectionResult",
    "SelectionAttempt",
    "PromptUsage",
    "TreebankChoice",
    "DatasetSelectionError",
    "select_treebanks",
    "validate_selection",
    "make_dataset_selection_runner",
    "MAIN_PROMPT",
    "REPAIR_PROMPT",
]
