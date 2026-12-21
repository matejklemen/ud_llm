"""Core logic of dataset_selection: query -> selected treebanks.

    select_treebanks(query, llm, catalog)
        1. ask the model for ``select_treebank(treebank_metadata)``;
        2. run it on the metadata (child process, see sandbox.py);
        3. validate the returned names against the catalogue;
        4. on problems, feed them back and ask for a fix (up to ``max_attempts``).

Independent of plans and executors: call it from the runner, a script or an API.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from llm_backends import LLMClient

from ..prompting import LoadedPrompt, PromptSource, PromptSpec
from . import prompts
from .metadata import TreebankCatalog
from .sandbox import ENTRYPOINT, run_selection_code
from .schemas import DatasetSelectionResult, PromptUsage, SelectionAttempt, TreebankChoice


class DatasetSelectionError(RuntimeError):
    """No usable selection could be produced."""


def validate_selection(
    output: Any, catalog: TreebankCatalog, *, max_per_language: int = 1
) -> Tuple[Dict[str, List[str]], List[str], List[str], List[str]]:
    """Check what ``select_treebank`` returned.

    Returns ``(selection, hard_problems, soft_problems, notes)``:
      * selection: {canonical language name: [treebank ids]} (only valid entries);
      * hard problems: the output is unusable as is (wrong type, unknown names, ...);
      * soft problems: suspicious but possibly correct (an empty selection);
      * notes: harmless remarks passed on to downstream steps.
    """
    if not isinstance(output, dict):
        return {}, [
            f"{ENTRYPOINT}() returned {type(output).__name__}; it must return a dict "
            "{language: [name_long, ...]}."
        ], [], []

    selection: Dict[str, List[str]] = {}
    hard: List[str] = []
    notes: List[str] = []
    for raw_lang, raw_tbs in output.items():
        lang = catalog.canonical_language(str(raw_lang))
        if lang is None:
            hard.append(f"'{raw_lang}' is not a language key of treebank_metadata.")
            continue
        tbs = [raw_tbs] if isinstance(raw_tbs, str) else raw_tbs
        if not isinstance(tbs, (list, tuple)) or not tbs:
            hard.append(f"{lang}: expected a non-empty list of treebank names (name_long), got {raw_tbs!r}.")
            continue
        names: List[str] = []
        for tb in tbs:
            info = catalog.find(str(tb), language=lang)
            if info is None:
                valid = [t.name_long for t in catalog.treebanks(lang)]
                hard.append(f"'{tb}' is not a treebank of {lang}; valid names (name_long): {valid}.")
            elif info.name_long not in names:
                names.append(info.name_long)
        if len(names) > max_per_language:
            notes.append(
                f"{lang}: {len(names)} treebanks were selected; kept the first {max_per_language}: "
                f"{names[:max_per_language]}."
            )
            names = names[:max_per_language]
        if names:
            selection[lang] = names

    soft: List[str] = []
    if not selection and not hard:
        soft.append(
            "No treebank was selected. If the query concerns languages that are in treebank_metadata, "
            "check how languages are matched (keys are language names such as 'Slovenian'). If it "
            "really concerns no language in the metadata, return {} again."
        )
    return selection, hard, soft, notes


def _ranking_notes(selection: Dict[str, List[str]], catalog: TreebankCatalog) -> List[str]:
    """Remarks where the choice differs from the default constraint ranking
    (legitimate if the query asked for e.g. spoken data; worth surfacing anyway)."""
    notes = []
    for lang, names in selection.items():
        best = catalog.default_choice(lang)
        if best is not None and len(names) == 1 and names[0] != best.name_long:
            notes.append(
                f"{lang}: selected {names[0]}, while {best.name_long} has the most sentences "
                f"({best.num_sentences})."
            )
    return notes


def _choices(selection: Dict[str, List[str]], catalog: TreebankCatalog) -> Tuple[List[TreebankChoice], List[str]]:
    choices, notes = [], []
    for lang, names in selection.items():
        for name in names:
            info = catalog.find(name, language=lang)
            path = catalog.local_path(name)
            if catalog.data_root and path is None:
                notes.append(f"{name} is not available under '{catalog.data_root}'; downstream steps will skip it.")
            choices.append(TreebankChoice(
                language=lang, treebank=name, code=catalog.language_code(name),
                num_sentences=info.num_sentences if info else 0,
                genres=list(info.genres) if info else [], local_path=path,
            ))
    return choices, notes


def _loaded(spec: PromptSpec, source: Union[PromptSource, LoadedPrompt, None]) -> LoadedPrompt:
    if isinstance(source, LoadedPrompt):
        if source.key != spec.key:
            raise ValueError(f"Expected the prompt '{spec.key}', got '{source.key}'.")
        return source
    return spec.load(source)


def select_treebanks(
    query: str,
    llm: LLMClient,
    catalog: TreebankCatalog,
    *,
    hints: Optional[Dict[str, Any]] = None,
    role_prompt: str = "",
    max_attempts: int = 3,
    max_per_language: int = 1,
    timeout_seconds: int = 30,
    show_language_families: bool = False,
    prompt: Union[PromptSource, LoadedPrompt, None] = None,
    repair_prompt: Union[PromptSource, LoadedPrompt, None] = None,
    on_attempt: Optional[Callable[[SelectionAttempt], None]] = None,
) -> DatasetSelectionResult:
    """Select treebanks for ``query``.

    ``hints`` (e.g. the planner's ``languages`` or the operationalized spec) are
    available to the prompt as ``{hints}``. ``prompt`` / ``repair_prompt`` replace the
    templates (a .txt path, a directory of .txt parts, a list of paths, or an
    already loaded :class:`LoadedPrompt`; default: the settings-dir override, else
    the shipped default; see prompts.py). Where each was read from is recorded in
    ``result.prompts``. ``on_attempt`` is called after every attempt,
    e.g. to stream progress to a UI. Raises :class:`DatasetSelectionError` if no
    attempt produced a usable selection; an attempt with only soft problems (an
    empty selection) is accepted at the end, with a note.
    """
    # Templates are loaded (and validated) once, so all attempts use the same text.
    main_tpl = _loaded(prompts.MAIN_PROMPT, prompt)
    repair_tpl = _loaded(prompts.REPAIR_PROMPT, repair_prompt)
    system = role_prompt
    user = prompts.MAIN_PROMPT.render(main_tpl.text, **prompts.main_values(
        query, catalog=catalog, hints=hints,
        show_language_families=show_language_families, max_per_language=max_per_language,
    ))
    attempts: List[SelectionAttempt] = []
    best: Optional[Tuple[SelectionAttempt, Dict[str, List[str]], List[str]]] = None
    feedback = ""
    for n in range(1, max_attempts + 1):
        source = prompts.extract_code(llm.complete(system, user + feedback))
        output, error, selection, notes = None, None, {}, []
        hard = prompts.static_problems(source)
        soft: List[str] = []
        if not hard:
            output, error = run_selection_code(source, catalog.raw, timeout_seconds=timeout_seconds)
            if error:
                hard = [f"{ENTRYPOINT}() failed:\n{error}"]
            else:
                selection, hard, soft, notes = validate_selection(output, catalog, max_per_language=max_per_language)
        attempt = SelectionAttempt(
            attempt=n, code=source, output=output, error=error, hard_problems=hard, soft_problems=soft
        )
        attempts.append(attempt)
        if on_attempt is not None:
            on_attempt(attempt)
        if not hard and (best is None or len(soft) < len(best[0].soft_problems)):
            best = (attempt, selection, notes)
        if not hard and not soft:
            break
        feedback = "\n\n" + prompts.REPAIR_PROMPT.render(
            repair_tpl.text, **prompts.repair_values(source, output, hard + soft)
        )

    if best is None:
        last = attempts[-1]
        raise DatasetSelectionError(
            f"No usable treebank selection after {max_attempts} attempt(s): " + "; ".join(last.hard_problems)
        )
    attempt, selection, notes = best
    choices, availability = _choices(selection, catalog)
    notes = notes + _ranking_notes(selection, catalog) + availability
    if not choices:
        notes.append("No treebank in the UD metadata matches the languages of the query.")
    return DatasetSelectionResult(
        query=query, selections=choices, notes=notes, code=attempt.code, attempts=attempts,
        prompts=[PromptUsage(**t.source()) for t in (main_tpl, repair_tpl)],
    )
