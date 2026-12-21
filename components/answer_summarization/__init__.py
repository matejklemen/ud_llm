"""answer_summarization: write the grounded final Markdown answer for the user.

Where to change what:
    spec.py             how the planner describes the component
    default_prompts/    main.txt (structure and rules of the answer), figures.txt
                        (how to embed figures; used only when there are figures);
                        custom prompts: SYSTEM_SETTINGS/answer_summarization/<name>.txt
                        or prompt=... / figures_prompt=... in code (see prompts.py)
    figures.py          what the model sees of figure sets; removing image links
                        to figures that do not exist
    summarization.py    the call itself, example capping, the output check
    schemas.py          result models (API / UI shape)
    runner.py           wiring into the plan executor (writes answer_<step>.md)

Typical use outside the executor::

    from llm_backends import MirascopeLLM
    from components.answer_summarization import answer_query

    result = answer_query("Is pro-drop frequent in Slovenian?", {"findings": {...}},
                          MirascopeLLM("openai/gpt-5-mini"))
    print(result.answer)
"""
from .figures import clean_answer, collect_figures, compact_figure_sets, ground_figure_links
from .prompts import FIGURES_PROMPT, MAIN_PROMPT
from .runner import make_answer_summarization_runner
from .schemas import AnswerRequest, AnswerResult
from .spec import NAME, SPEC
from .summarization import answer_query, check_answer, summarize

__all__ = [
    "NAME",
    "SPEC",
    "MAIN_PROMPT",
    "FIGURES_PROMPT",
    "collect_figures",
    "compact_figure_sets",
    "ground_figure_links",
    "clean_answer",
    "summarize",
    "answer_query",
    "check_answer",
    "AnswerRequest",
    "AnswerResult",
    "make_answer_summarization_runner",
]
