"""Executor components, one package per component.

Every component package follows the same layout, so you always know where to
look when you want to change something:

    components/<name>/
        __init__.py   public API of the component (import from here)
        spec.py       SPEC: how the planner sees the component (purpose, inputs, ...)
        schemas.py    pydantic models of its results (what an API would return)
        <core>.py     the logic itself, independent of plans/executors
        runner.py     make_<name>_runner(): adapter between a PlanStep and the core

The core never imports the planner or the executor, so the same function can be
called from the executor, a script, a notebook or an HTTP endpoint.

Shared by several components:
    common.py      runner helpers (role prompt, query lookup, output routing, logs)
    prompting.py   editable prompt templates and where they are read from
    llm_step.py    the "ask the model for JSON outputs, retry on errors" engine
    icl.py         in-context examples (components register their own)
    schemas.py     result models used by several components
"""
