from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from components.common import ComponentRunner, RunnerError
from components.common import looks_reportish as _looks_reportish  # noqa: F401  (kept for old imports)
from components.icl import (  # in-context learning, re-exported for old imports
    DEFAULT_COMPONENT_EXAMPLES,
    DEFAULT_EXAMPLE_VALIDATORS,
    ICL_PRACTICE_HINTS,
    ComponentExample,
    ComponentExampleProvider,
    CompositeComponentExampleProvider,
    ExampleRequest,
    RetrievalComponentExampleProvider,
    RetrievedComponentExample,
    StaticComponentExampleProvider,
    build_example_provider,
    load_component_examples,
    load_component_examples_from_runs,
    render_component_examples,
    save_component_examples,
)
from components.operationalize import default_operationalize_examples, make_operationalize_runner
from components.result_analysis import make_result_analysis_runner
from components.visualization import make_visualization_runner
from components.code_artifact import CodeExecutionError
from components.answer_summarization import make_answer_summarization_runner
from components.clarification import ClarificationRequested, make_clarification_runner
from components.code_execution import make_code_execution_runner
from components.embeddings import Embedder, OpenAIEmbedder
from components.further_reading import make_further_reading_runner
from components.code_generation import (
    default_code_generation_examples,
    make_code_generation_runner,
    validate_code_generation_example,
)
from components.dataset_selection import make_dataset_selection_runner
from components.treebanks import DEFAULT_UD_ROOT, load_treebanks
from llm_backends import LLMClient, MirascopeLLM


__all__ = [
    "ComponentRunner",
    "LLMClient",
    "MirascopeLLM",
    "ClarificationRequested",
    "RunnerError",
    "CodeExecutionError",
    "make_operationalize_runner",
    "make_code_generation_runner",
    "make_result_analysis_runner",
    "make_answer_summarization_runner",
    "make_visualization_runner",
    "make_clarification_runner",
    "make_dataset_selection_runner",
    "make_code_execution_runner",
    "Embedder",
    "OpenAIEmbedder",
    "make_further_reading_runner",
    "build_runners",
    "load_treebanks",
    # in-context learning
    "ComponentExample",
    "ExampleRequest",
    "RetrievedComponentExample",
    "ComponentExampleProvider",
    "StaticComponentExampleProvider",
    "RetrievalComponentExampleProvider",
    "CompositeComponentExampleProvider",
    "render_component_examples",
    "save_component_examples",
    "load_component_examples",
    "load_component_examples_from_runs",
    "default_operationalize_examples",
    "default_code_generation_examples",
    "validate_code_generation_example",
    "DEFAULT_EXAMPLE_VALIDATORS",
    "ICL_PRACTICE_HINTS",
    "DEFAULT_COMPONENT_EXAMPLES",
    "ICL_SUPPORTED_COMPONENTS",
    "build_example_provider",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
# LLMClient and MirascopeLLM now live in llm_backends (imported above and
# re-exported here, so `from component_runners import MirascopeLLM` still works).

# --------------------------------------------------------------------------- #
# Shared helpers (role prompt, input formatting, JSON extraction, ... now live in
# components/common.py and components/llm_step.py; imported above)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# In-context learning: components/icl.py (imported above). Components register
# their examples there; operationalize's are in components/operationalize.
# --------------------------------------------------------------------------- #


# code_generation examples: components/code_generation/examples.py

# Components whose runners accept an `example_provider` (checked by build_runners).
ICL_SUPPORTED_COMPONENTS = frozenset({"operationalize", "code_generation"})


# --------------------------------------------------------------------------- #
# The LLM engine shared by the reasoning components: components/llm_step.py
# (`_llm_component` above). operationalize: components/operationalize.
# --------------------------------------------------------------------------- #


# result_analysis: components/result_analysis (make_result_analysis_runner is imported above).



# answer_summarization: components/answer_summarization (make_answer_summarization_runner is imported above).


# --------------------------------------------------------------------------- #
# further_reading: components/further_reading (make_further_reading_runner is imported
# above); embedders: components/embeddings.py.
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Treebank loading: components/treebanks.py. Running generated code, result
# checks and the result cache: components/code_artifact.py. code_generation:
# components/code_generation. (All imported above.)
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# visualization: components/visualization (make_visualization_runner is imported above).
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# clarification: components/clarification (make_clarification_runner and
# ClarificationRequested are imported above).
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# dataset_selection: see components/dataset_selection (make_dataset_selection_runner
# is imported above).
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# code_execution: components/code_execution (make_code_execution_runner is imported above).
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Assemble the {component_name: runner} map for PlanExecutor.
# --------------------------------------------------------------------------- #
def build_runners(
    llm: LLMClient,
    *,
    allow_clarification: bool = True,
    clarification_handler: Optional[Callable[..., Optional[str]]] = None,
    clarification_answers: Optional[Dict[str, Any]] = None,
    clarification_pause: Optional[bool] = None,
    data_root: Optional[str] = None,
    dataset_selection: Optional[Dict[str, Any]] = None,
    code_exec: Optional[Dict[str, Any]] = None,
    references_path: Optional[str] = "references.json",
    embedder: Optional[Embedder] = None,
    further_reading: Optional[Dict[str, Any]] = None,
    example_providers: Optional[Dict[str, ComponentExampleProvider]] = None,
    code_llm: Optional[LLMClient] = None,
    code_generation: Optional[Dict[str, Any]] = None,
    visualization: Optional[Dict[str, Any]] = None,
    user_profile: Optional[str] = None,
    **kwargs
) -> Dict[str, ComponentRunner]:
    """Build a runner for every concrete component (``subplan`` is executor-handled).

    Parameters
    ----------
    llm:
        Shared :class:`LLMClient` for the reasoning components and for
        dataset_selection (required: there is no default model), e.g.
        ``MirascopeLLM("openai/gpt-5-mini")`` or ``MirascopeLLM("ollama/qwen3:32b")``.
        Any object with a ``complete(system, user)`` method works.
    allow_clarification:
        True (default): a clarification step pauses the run until its question is
        answered (or ``clarification_handler`` answers it). False: it never asks and
        continues with the most plausible candidate, marked as an assumption.
    clarification_handler:
        Called with a ClarificationRequest (question, candidates, step_id); returns
        the answer, or None to pause. E.g. ``components.clarification.ask_in_console``.
    clarification_answers:
        Answers supplied in advance, by step id (text or a candidate number), e.g.
        to resume a paused run.
    clarification_pause:
        Old option: False is the same as ``allow_clarification=False``.
    data_root:
        UD data root (default "UD_data") for dataset_selection, the test runs of
        code_generation, and code_execution.
    dataset_selection:
        kwargs forwarded to components.dataset_selection.make_dataset_selection_runner
        (metadata_path, max_attempts, max_per_language, timeout_seconds,
        show_language_families).
    code_exec:
        kwargs forwarded to components.code_execution.make_code_execution_runner
        (timeout_seconds, use_cache). The code runs in-process; the old sandbox options
        (cpu_seconds, mem_bytes, sandbox_command, python_executable) are ignored with a warning.
    example_providers:
        In-context example providers keyed by component name, e.g.
        ``{"operationalize": build_example_provider("operationalize", "manual"),
        "code_generation": build_example_provider("code_generation", "rag", runs_root=...)}``.
        Components without an entry run without examples. Only components in
        ICL_SUPPORTED_COMPONENTS are accepted.
    embedder:
        Embedder for further_reading. Defaults to :class:`OpenAIEmbedder` (OpenAI
        API); for a setup without OpenAI use e.g.
        ``OpenAIEmbedder("nomic-embed-text", base_url="http://localhost:11434/v1")``.
    further_reading:
        kwargs forwarded to components.further_reading.make_further_reading_runner
        (top_k, min_score, max_query_chars, embedding_cache, embedding_model_id).
        Reference vectors are cached next to the database by default
        (directory ``<database>.embeddings/``); ``{"embedding_cache": None}`` turns that off.
    code_llm:
        Optional separate (stronger) client for code_generation, e.g.
        ``MirascopeLLM("openai/gpt-5-mini")``. Defaults to ``llm``.
    code_generation:
        kwargs forwarded to make_code_generation_runner
        (max_test_sentences, max_attempts, test_timeout_seconds).
    visualization:
        kwargs forwarded to make_visualization_runner
        (max_attempts, max_figures, timeout_seconds, python_executable,
        figures_subdir, fail_on_error). It uses ``code_llm`` like code_generation.
    user_profile:
        The user profile answer_summarization writes for (see user_profiles/).
        None: the experiment's saved profile (user_profile.json), else the default.
    """
    client = llm
    ud_root = data_root or DEFAULT_UD_ROOT
    code_exec = {"data_root": ud_root, **(code_exec or {})}
    code_generation = code_generation or {}
    example_providers = {k: v for k, v in (example_providers or {}).items() if v is not None}
    if "operationalize" not in example_providers:
        example_providers["operationalize"] = build_example_provider("operationalize", mode="manual",
                                                                     manual_k=2)
    if "code_generation" not in example_providers:
        example_providers["code_generation"] = build_example_provider(
            "code_generation", "manual", runs_root="EXPERIMENT_RUNS", manual_k=2
        )

    unsupported = sorted(set(example_providers) - ICL_SUPPORTED_COMPONENTS)
    if unsupported:
        raise ValueError(
            f"In-context examples are not supported yet for {unsupported}; "
            f"supported: {sorted(ICL_SUPPORTED_COMPONENTS)}."
        )
    return {
        "operationalize": make_operationalize_runner(
            client,
            example_provider=example_providers.get("operationalize"),
            experiment_dir=kwargs.get("experiment_dir", None),
        ),
        "dataset_selection": make_dataset_selection_runner(
            client, data_root=ud_root, experiment_dir=kwargs.get("experiment_dir", None),
            **(dataset_selection or {}),
        ),
        "code_generation": make_code_generation_runner(
            code_llm or client,
            example_provider=example_providers.get("code_generation"),
            data_root=ud_root,
            experiment_dir=kwargs.get("experiment_dir", None),
            **code_generation,
        ),
        "code_execution": make_code_execution_runner(**code_exec, experiment_dir=kwargs.get("experiment_dir", None)),
        "result_analysis": make_result_analysis_runner(client, experiment_dir=kwargs.get("experiment_dir", None)),
        "visualization": make_visualization_runner(
            code_llm or client, experiment_dir=kwargs.get("experiment_dir", None), **(visualization or {})
        ),
        "answer_summarization": make_answer_summarization_runner(
            client, user_profile=user_profile, experiment_dir=kwargs.get("experiment_dir", None)
        ),
        "further_reading": make_further_reading_runner(
            references_path=references_path, embedder=embedder, experiment_dir=kwargs.get("experiment_dir", None),
            **(further_reading or {}),
        ),
        "clarification": make_clarification_runner(
            client,
            mode="ask" if allow_clarification and clarification_pause is not False else "assume",
            handler=clarification_handler,
            answers=clarification_answers,
            experiment_dir=kwargs.get("experiment_dir", None),
        ),
    }


if __name__ == "__main__":
    pass