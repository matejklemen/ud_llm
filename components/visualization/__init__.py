"""visualization: design figures that answer the user's question, then plot them.

Where to change what:
    spec.py             how the planner describes the component
    default_prompts/    design.txt (what to show), code.txt (the plotting-code
                        contract), repair.txt (message after a failed attempt);
                        custom prompts: SYSTEM_SETTINGS/visualization/<name>.txt
                        or *_prompt=... in code (see prompts.py)
    design.py           stage 1: asking for and normalising the design
    visualization.py    stage 2: write -> run -> check -> repair; the figure set
    checks.py           what counts as a problem with the produced figures
    sandbox.py          the child process that runs make_figures(data, output_dir)
    palette.py          colours (one category = one colour across a run)
    schemas.py          the figure set and result models (API / UI shape)
    runner.py           wiring into the plan executor

Typical use outside the executor::

    from llm_backends import MirascopeLLM
    from components.visualization import visualize_data

    result = visualize_data({"counts": {...}}, MirascopeLLM("openai/gpt-5-mini"),
                            "Do Spanish and German differ in adjective position?", "out/figures")
    result.figure_set.figures
"""
from .checks import check_figures
from .design import normalise_design
from .palette import OTHER_COLOR, PALETTE
from .prompts import CODE_PROMPT, DESIGN_PROMPT, REPAIR_PROMPT
from .runner import make_visualization_runner
from .schemas import Figure, FigureSet, VisualizationRequest, VisualizationResult
from .spec import NAME, SPEC
from .visualization import VisualizationError, plot_data, visualize, visualize_data

__all__ = [
    "NAME",
    "SPEC",
    "DESIGN_PROMPT",
    "CODE_PROMPT",
    "REPAIR_PROMPT",
    "PALETTE",
    "OTHER_COLOR",
    "check_figures",
    "normalise_design",
    "plot_data",
    "visualize",
    "visualize_data",
    "VisualizationError",
    "Figure",
    "FigureSet",
    "VisualizationRequest",
    "VisualizationResult",
    "make_visualization_runner",
]
