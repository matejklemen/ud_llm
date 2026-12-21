"""result_analysis: interpret raw results (compare, test, flag confounds).

Where to change what:
    spec.py                how the planner describes the component
    default_prompts/main.txt   the instructions given to the model (custom
                           prompts: SYSTEM_SETTINGS/result_analysis/main.txt or
                           prompt=... in code; see prompts.py)
    analysis.py            the call itself, example capping, the output check
    schemas.py             result models (API / UI shape)
    runner.py              wiring into the plan executor

Shared machinery: components/llm_step.py (prompting the model for JSON outputs),
components/common.py (cap_examples), components/prompting.py (prompt files).

Typical use outside the executor::

    from llm_backends import MirascopeLLM
    from components.result_analysis import analyze

    result = analyze({"counts": {...}}, MirascopeLLM("openai/gpt-5-mini"), context={"query": "..."})
    result.outputs["findings"]
"""
from .analysis import analyze, analyze_results, check_findings
from .prompts import MAIN_PROMPT
from .runner import make_result_analysis_runner
from .schemas import ResultAnalysisRequest, ResultAnalysisResult
from .spec import NAME, SPEC

__all__ = [
    "NAME",
    "SPEC",
    "MAIN_PROMPT",
    "analyze",
    "analyze_results",
    "check_findings",
    "ResultAnalysisRequest",
    "ResultAnalysisResult",
    "make_result_analysis_runner",
]
