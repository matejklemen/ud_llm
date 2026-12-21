"""Core logic of code_generation: spec -> working ``solve(treebanks)`` code.

    generate_code(task, llm, treebanks)          any LLMTask (what the runner uses)
    generate_from_spec(spec, llm, selection)     just a spec and treebank ids (scripts, an API)

1. Builds the DATA PROFILE of the treebanks (profile.py); only that is sent.
2. Asks the model for one fenced Python module defining ``solve(treebanks)``.
3. Runs it locally on the treebanks; on an exception, a malformed result or
   all-zero statistics, feeds the problems back (the repair prompt) and asks for
   a fix, up to ``max_attempts`` times. The best attempt is kept.
Code with a hard problem after the last attempt raises :class:`CodeGenerationError`;
code with only soft problems is returned with warnings. Without treebanks the
test run is skipped (static checks only). Independent of plans and executors.
"""
from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from llm_backends import LLMClient

from ..code_artifact import ENTRYPOINT, call_solve, generated_traceback, remember_result, result_problems
from ..common import CODE_BLOCK_RE, RunnerError, as_text, is_code_artifact, is_dataset_value, value_shape
from ..icl import ComponentExampleProvider, examples_used, render_component_examples, select_examples
from ..llm_step import LLMTask, OutputSpec, extract_json_object, format_inputs, prompted_system
from ..prompting import LoadedPrompt, PromptSource
from ..schemas import PromptUsage
from ..treebanks import DEFAULT_UD_ROOT, load_treebanks
from .profile import data_profile
from .prompts import MAIN_PROMPT, REPAIR_PROMPT
from .schemas import CodeArtifact, CodeAttempt, CodeGenerationResult, CodeValidation
from .spec import NAME

DEFAULT_TITLE = "Generate analysis code"
DEFAULT_DESCRIPTION = "Implement the spec as solve(treebanks), returning the statistics and a few examples."

NO_DATA_WARNING = (
    "No selected treebanks were available (neither among the inputs nor in memory), so the "
    "code was not test-run; code_execution will still check its result."
)


class CodeGenerationError(RunnerError):
    """No attempt produced working code; ``attempts`` holds them all (for the log)."""

    def __init__(self, message: str, attempts: List[CodeAttempt]) -> None:
        super().__init__(message)
        self.attempts = attempts


# ---- reading and checking the model's code -------------------------------------- #
def extract_code(reply: str) -> str:
    """The Python source in a model reply: the longest fenced block that defines
    solve(); else a JSON code artifact (older prompt format); else the raw text."""
    blocks = [b.strip("\n") for b in CODE_BLOCK_RE.findall(reply)]
    with_solve = [b for b in blocks if re.search(rf"^def {ENTRYPOINT}\(", b, re.M)]
    if with_solve or blocks:
        return max(with_solve or blocks, key=len)
    try:
        obj = extract_json_object(reply)
        art = next((v for v in obj.values() if is_code_artifact(v)), obj)
        if is_code_artifact(art):
            return art["source"]
    except (RunnerError, ValueError):
        pass
    return reply.strip()


def static_problems(source: str) -> List[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"SyntaxError: {e}"]
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == ENTRYPOINT), None)
    if fn is None:
        return ["The module defines no top-level function `solve(treebanks)`."]
    if len(fn.args.args) != 1:
        return ["`solve` must take exactly one argument (treebanks)."]
    return []


# ---- messages -------------------------------------------------------------------- #
def user_message(task: LLMTask, profile: str, examples_block: str = "") -> str:
    """The user message: examples, the step, its non-data inputs, the DATA PROFILE."""
    task_inputs = {k: v for k, v in task.inputs.items() if not is_dataset_value(v)}
    return (
        examples_block
        + f"STEP: {task.title}\nWHAT THIS STEP MUST DO:\n{task.description}\n\n"
        + f"INPUTS:\n{format_inputs(task_inputs, task.input_origins)}\n\n"
        + f"DATA PROFILE (from the treebanks your code will run on):\n{profile}\n\n"
        + "Reply with exactly one ```python block containing the complete module."
    )


NO_RESULT = "(none: the code did not run to the end)"


def repair_values(source: str, result: Any, problems: List[str]) -> Dict[str, Any]:
    """The values of every variable of the repair prompt."""
    shown = as_text(result, 3000) if result is not None else None
    return {
        "code": source,
        "result": shown if shown is not None else NO_RESULT,
        "result_section": f"ITS RESULT ON THE DATA:\n{shown}\n" if shown is not None else "",
        "problems": "\n".join(f"- {p}" for p in problems),
    }


def _loaded(spec: Any, source: Union[PromptSource, LoadedPrompt, None]) -> LoadedPrompt:
    return source if isinstance(source, LoadedPrompt) else spec.load(source)


# ---- the loop ---------------------------------------------------------------------- #
def generate_code(
    task: LLMTask,
    llm: LLMClient,
    treebanks: List[Dict[str, Any]],
    *,
    role_prompt: str = "",
    prompt: Union[PromptSource, LoadedPrompt, None] = None,
    repair_prompt: Union[PromptSource, LoadedPrompt, None] = None,
    example_provider: Optional[ComponentExampleProvider] = None,
    max_attempts: int = 4,
    test_timeout_seconds: Optional[int] = 600,
    remember: bool = True,
    treebanks_found_in: Optional[str] = None,
    experiment_dir: Optional[str] = None,
) -> CodeGenerationResult:
    """Write, test and repair code for ``task`` on ``treebanks`` (loaded, see
    components/treebanks.py). ``remember``: cache the accepted code's result so a
    code_execution step on the same data reuses it (only meaningful when the test
    ran on the full treebanks). ``experiment_dir`` only logs the example choice."""
    system, main_tpl = prompted_system(role_prompt, MAIN_PROMPT, prompt)
    repair_tpl = _loaded(REPAIR_PROMPT, repair_prompt)
    n_sentences = sum(len(tb["treebank_data"]) for tb in treebanks)

    hits = []
    if example_provider is not None:
        hits = select_examples(
            task.example_request(), example_provider, step_id=task.step_id or NAME, experiment_dir=experiment_dir
        )
    base_user = user_message(task, data_profile(treebanks), render_component_examples(hits, component=task.component))

    attempts: List[CodeAttempt] = []
    best: Optional[Tuple[CodeAttempt, Any]] = None
    feedback = ""
    for n in range(1, max_attempts + 1):
        print(f"\tAttempt {n}...")
        source = extract_code(llm.complete(system, base_user + feedback))
        hard, soft, result = static_problems(source), [], None
        if not hard and treebanks:
            try:
                result = call_solve(source, treebanks, test_timeout_seconds)
                hard, soft = result_problems(result, n_sentences)
            except Exception as e:  # noqa: BLE001 -- any failure of generated code is feedback
                hard = ["solve() raised an exception on the data:\n" + generated_traceback(e, source)]
        attempt = CodeAttempt(
            attempt=n, source=source, hard_problems=hard, soft_problems=soft,
            test_result=as_text(result, 3000) if result is not None else None,
        )
        attempts.append(attempt)
        if best is None or (len(hard), len(soft)) < (len(best[0].hard_problems), len(best[0].soft_problems)):
            best = (attempt, result)
        if not hard and not soft:
            break
        feedback = "\n\n" + REPAIR_PROMPT.render(repair_tpl.text, **repair_values(source, result, hard + soft))

    assert best is not None
    attempt, result = best
    if attempt.hard_problems:
        raise CodeGenerationError(
            f"code_generation step '{task.step_id}' produced no working code after {max_attempts} attempts: "
            + "; ".join(attempt.hard_problems),
            attempts,
        )
    warnings = list(attempt.soft_problems)
    if not treebanks:
        warnings.append(NO_DATA_WARNING)
    elif remember and result is not None:
        remember_result(attempt.source, treebanks, result)

    artifact = CodeArtifact(
        source=attempt.source,
        entrypoint=ENTRYPOINT,
        output_schema=value_shape(result) if result is not None else None,
        validation=CodeValidation(
            test_treebanks=[tb["id"] for tb in treebanks], test_sentences=n_sentences,
            treebanks_found_in=treebanks_found_in, attempts=len(attempts), warnings=warnings,
        ),
    )
    return CodeGenerationResult(
        artifact=artifact, attempts=attempts,
        prompts=[PromptUsage(**t.source()) for t in (main_tpl, repair_tpl)],
        examples=examples_used(hits),
    )


def generate_from_spec(
    spec: str,
    llm: LLMClient,
    selection: Sequence[Tuple[str, str]] = (),
    *,
    data_root: str = DEFAULT_UD_ROOT,
    max_test_sentences: Optional[int] = None,
    **kwargs: Any,
) -> CodeGenerationResult:
    """Generate code for a spec, tested on the (language, treebank id) pairs in
    ``selection`` (loaded from ``data_root``). ``kwargs`` go to :func:`generate_code`."""
    task = LLMTask(
        component=NAME, title=DEFAULT_TITLE, description=DEFAULT_DESCRIPTION, inputs={"spec": spec},
        outputs=[OutputSpec("code", "code")], input_origins={"spec": "the operationalized spec"},
    )
    data = load_treebanks(selection, data_root, max_sentences=max_test_sentences)
    kwargs.setdefault("remember", max_test_sentences is None)
    return generate_code(task, llm, data, **kwargs)
