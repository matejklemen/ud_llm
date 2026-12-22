"""Run an experiment: plan the question, then execute the plan.

The code lives in the ``planning`` package (see planning/__init__.py for which
file does what); this module re-exports it, so existing imports such as
``from experiment_planning_component import run_experiment`` keep working, and
holds the settings for running experiments from the command line::

    python experiment_planning_component.py

With ``QUERIES_FILE`` set, every query in that tab-separated file (columns: ID,
Language, Query) is run as its own experiment in ``EXPERIMENT_RUNS/<ID>-<Language>``.
"""
import csv
import os
import traceback
from typing import Any, Optional

from dotenv import load_dotenv

from components.clarification import ClarificationRequested, ask_in_console
from components.embeddings import OpenAIEmbedder  # noqa: F401  (for RUNNER_KWARGS, see below)
from planning import *  # noqa: F401,F403  (the public planning API, re-exported)
from planning import QUERY_FILE, load_plan, plan_experiment, run_experiment

RUNS_ROOT = "EXPERIMENT_RUNS"
_HEADER = ("id", "language", "query")


def read_queries_file(path: str) -> list[tuple[str, str, str]]:
    """(ID, Language, Query) rows of a tab-separated file. A header row
    ("ID", "Language", "Query", any case), empty lines and lines starting with
    "#" are skipped; columns after the third are ignored."""
    rows: list[tuple[str, str, str]] = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for line_no, row in enumerate(csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE), start=1):
            cells = [c.strip() for c in row]
            if not any(cells) or cells[0].startswith("#"):
                continue
            if tuple(c.lower() for c in cells[:3]) == _HEADER:
                continue
            if len(cells) < 3 or not all(cells[:3]):
                raise ValueError(f"{path}, line {line_no}: expected ID<TAB>Language<TAB>Query, got {row!r}")
            rows.append((cells[0], cells[1], cells[2]))
    ids = [f"{i}-{lang}" for i, lang, _ in rows]
    repeated = sorted({d for d in ids if ids.count(d) > 1})
    if repeated:
        raise ValueError(f"{path}: these ID-Language pairs occur more than once: {repeated}")
    return rows


def experiment_dir_name(query_id: str, language: str) -> str:
    """<ID>-<Language>, with characters that cannot be in a directory name replaced."""
    name = f"{query_id}-{language}"
    return "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name)


if __name__ == "__main__":
    load_dotenv()
    # One model for planning and for every component. Any mirascope model id works:
    #   "openai/gpt-5-mini", "anthropic/claude-sonnet-4-5"  -- commercial APIs (API key in .env)
    #   "ollama/qwen3:32b"                                  -- local Ollama, no key needed
    #   "vllm/Qwen/Qwen3-32B"                               -- any OpenAI-compatible server, after:
    #       from llm_backends import register_openai_compatible
    #       register_openai_compatible("vllm", "http://localhost:8000/v1")
    MODEL = "openai/gpt-6-sol"
    # Open models only: for further_reading without OpenAI, pass a local embedder, e.g.
    #   RUNNER_KWARGS = {"embedder": OpenAIEmbedder("nomic-embed-text", base_url="http://localhost:11434/v1")}
    # (OpenAIEmbedder is in components/embeddings.py, also importable from component_runners).
    RUNNER_KWARGS: dict[str, Any] = {}
    # Queries from a file: a tab-separated file with the columns ID, Language, Query
    # (a header row is optional). Each query is run as its own experiment in
    # EXPERIMENT_RUNS/<ID>-<Language>; finished steps of earlier runs are reused.
    # None -> run the single USER_QUERY below in EXPERIMENT_DIR.
    QUERIES_FILE: Optional[str] = "queries_dominance.tsv"  # e.g. "queries.tsv"
    USER_QUERY = "Which order of subject, verb and direct object is most frequent in the Slovenian language?"
    # USER_QUERY = "Which grammatical gender is most frequent on nouns?"
    # USER_QUERY = "Write me a chapter about adjectival modifiers in English"
    # USER_QUERY = "Which word classes are attested in the Slovenian language?"
    # USER_QUERY = "Are there any distributional differences that influence the order between the two objects in the Slovenian language, such as the difference in the lexical choice of the ditransitive verb selecting the two objects?"
    EXPERIMENT_DIR = f"{RUNS_ROOT}/debug"
    STOP_AFTER = None  # TODO: debugging limit; None runs the whole plan, otherwise number of steps to run
    # Clarification questions to the user (used sparingly by the planner):
    #   ALLOW_CLARIFICATION = False -> never ask; the plan states assumptions instead.
    #   INTERACTIVE_CLARIFICATION   -> True: ask on the terminal and continue; False: stop the
    #                                  run at a question, answer it in CLARIFICATION_ANSWERS
    #                                  ({step id: answer or candidate number}) and run again.
    #                                  With QUERIES_FILE, a paused query is reported and the
    #                                  next one runs; the answers apply to every query.
    ALLOW_CLARIFICATION = False
    INTERACTIVE_CLARIFICATION = False
    CLARIFICATION_ANSWERS: dict[str, Any] = {}
    # User profile (user_profiles/; the answer is written for it):
    #   USER_PROFILE = None -> detect it from the query; or a name: "general", "linguist", "literal".
    #   PROFILE_DETECTION   -> "decisions" (OpenAI Decisions API, falling back to MODEL), "llm" (MODEL), "off".
    #   The profile is saved as user_profile.json; delete it (or set USER_PROFILE) to change it.
    USER_PROFILE: Optional[str] = "general"
    PROFILE_DETECTION = "off"

    if INTERACTIVE_CLARIFICATION:
        RUNNER_KWARGS["clarification_handler"] = ask_in_console

    def run_query(experiment_dir: str, query: str) -> None:
        """Plan (unless a plan exists) and run one query in ``experiment_dir``."""
        os.makedirs(experiment_dir, exist_ok=True)
        with open(os.path.join(experiment_dir, QUERY_FILE), "w", encoding="utf-8") as _f:
            print(query, file=_f, end="")

        if load_plan(experiment_dir) is not None:
            print(f"Found existing plan in '{experiment_dir}'.")
        else:
            plan_experiment(experiment_dir, model=MODEL, icl_mode="manual", max_subplan_depth=0,
                            allow_clarification=ALLOW_CLARIFICATION, user_profile=USER_PROFILE,
                            profile_detection=PROFILE_DETECTION)
        run_experiment(experiment_dir, model=MODEL, stop_after=STOP_AFTER, runner_kwargs=dict(RUNNER_KWARGS),
                       allow_clarification=ALLOW_CLARIFICATION, clarification_answers=CLARIFICATION_ANSWERS,
                       user_profile=USER_PROFILE, profile_detection=PROFILE_DETECTION)

    if QUERIES_FILE is None:
        try:
            run_query(EXPERIMENT_DIR, USER_QUERY)
        except ClarificationRequested as question:
            print(f"\nThe run is paused for a clarification.\n{question}")
    else:
        queries = read_queries_file(QUERIES_FILE)
        print(f"Running {len(queries)} queries from '{QUERIES_FILE}'.")
        outcome: dict[str, str] = {}
        for number, (query_id, language, query) in enumerate(queries, start=1):
            experiment_dir = os.path.join(RUNS_ROOT, experiment_dir_name(query_id, language))
            print(f"\n{'=' * 80}\n[{number}/{len(queries)}] {query_id} ({language}): {query}\n"
                  f"Experiment directory: '{experiment_dir}'\n{'=' * 80}", flush=True)
            try:
                run_query(experiment_dir, query)
                outcome[experiment_dir] = "done"
            except ClarificationRequested as question:
                print(f"\nThe run is paused for a clarification.\n{question}")
                outcome[experiment_dir] = "paused for a clarification"
            except Exception as error:  # one failing query must not stop the others
                traceback.print_exc()
                outcome[experiment_dir] = f"failed: {type(error).__name__}: {error}"
        print(f"\n{'=' * 80}\nSummary:")
        for experiment_dir, result in outcome.items():
            print(f"  {experiment_dir}: {result}")
