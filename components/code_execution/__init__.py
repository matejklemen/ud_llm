"""code_execution: run generated code on the selected treebanks. No model is involved.

Where to change what:
    spec.py         how the planner describes the component
    execution.py    running the code, reusing code_generation's test run, the report
    schemas.py      result and report models (API / UI shape)
    runner.py       wiring into the plan executor (finding the inputs, outputs)

Shared with code_generation: components/code_artifact.py (running solve, the
result checks and cache) and components/treebanks.py (loading treebanks).

Typical use outside the executor::

    from components.code_execution import execute_on

    result = execute_on(artifact, [("Slovenian", "UD_Slovenian-SSJ")])
    result.output, result.report
"""
from .execution import CODE_PARAMS, execute, execute_on, find_code_artifact, find_input
from .runner import make_code_execution_runner
from .schemas import ExecutionReport, ExecutionRequest, ExecutionResult
from .spec import NAME, SPEC

__all__ = [
    "NAME",
    "SPEC",
    "CODE_PARAMS",
    "execute",
    "execute_on",
    "find_code_artifact",
    "find_input",
    "ExecutionReport",
    "ExecutionRequest",
    "ExecutionResult",
    "make_code_execution_runner",
]
