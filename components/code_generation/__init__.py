"""code_generation: write CoNLL-U-processing code, test it on the data, repair it.

Where to change what:
    spec.py                 how the planner describes the component
    default_prompts/        main.txt: the code contract (custom prompts:
                            SYSTEM_SETTINGS/code_generation/main.txt or prompt=...);
                            repair.txt: the message after a failed attempt
    prompts.py              the prompts' variables and where they are read from
    examples.py             hand-written in-context examples (code + why it is good)
    profile.py              the DATA PROFILE: what the model sees of the treebanks
    generation.py           the generate -> test-run -> repair loop and its checks
    schemas.py              result models, incl. the code artifact (API / UI shape)
    runner.py               wiring into the plan executor

Shared with code_execution: components/code_artifact.py (running solve, result
checks and cache) and components/treebanks.py (loading treebanks).

Typical use outside the executor::

    from llm_backends import MirascopeLLM
    from components.code_generation import generate_from_spec

    result = generate_from_spec("Count ...", MirascopeLLM("openai/gpt-5-mini"),
                                [("Slovenian", "UD_Slovenian-SSJ")])
    result.artifact.source
"""
from .examples import PRACTICE_HINT, default_code_generation_examples, validate_code_generation_example
from .generation import (
    CodeGenerationError,
    extract_code,
    generate_code,
    generate_from_spec,
    static_problems,
)
from .profile import data_profile
from .prompts import MAIN_PROMPT, REPAIR_PROMPT
from .runner import make_code_generation_runner
from .schemas import CodeArtifact, CodeAttempt, CodeGenerationRequest, CodeGenerationResult, CodeValidation
from .spec import NAME, SPEC

__all__ = [
    "NAME",
    "SPEC",
    "MAIN_PROMPT",
    "REPAIR_PROMPT",
    "PRACTICE_HINT",
    "default_code_generation_examples",
    "validate_code_generation_example",
    "data_profile",
    "extract_code",
    "static_problems",
    "generate_code",
    "generate_from_spec",
    "CodeGenerationError",
    "CodeArtifact",
    "CodeAttempt",
    "CodeGenerationRequest",
    "CodeGenerationResult",
    "CodeValidation",
    "make_code_generation_runner",
]
