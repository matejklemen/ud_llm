"""The LLM engine shared by the reasoning components (operationalize,
result_analysis, answer_summarization, clarification).

One "LLM step" = prompt the model with the step's task, its inputs and the
outputs it must produce, and require a JSON object keyed by the output names;
on a malformed reply, say what was wrong and ask again.

    run_llm_step(task, llm, system=...)       plan-independent core (API, scripts)
    llm_component(step, inputs, ctx, ...)     adapter for runners (the old _llm_component)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

from llm_backends import LLMClient, strip_reasoning

from .common import RunnerError, as_text, role_prompt
from .icl import ComponentExampleProvider, ExampleRequest, render_component_examples, select_examples
from .prompting import LoadedPrompt, PromptSource, PromptSpec
from .schemas import LLMAttempt

if TYPE_CHECKING:
    from planning import ExecutionContext, PlanStep

OutputCheck = Callable[[Dict[str, Any]], List[str]]


@dataclass
class OutputSpec:
    """One output the model must produce."""

    name: str
    type: str = "text"
    description: str = ""


@dataclass
class LLMTask:
    """Everything an LLM step is asked to do, independent of plans.

    ``input_origins`` (param -> e.g. "from variable 'spec'") only annotates the
    inputs in the prompt; it may be empty.
    """

    component: str
    title: str
    description: str
    inputs: Dict[str, Any]
    outputs: List[OutputSpec]
    step_id: str = ""
    input_origins: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_step(cls, step: "PlanStep", inputs: Dict[str, Any]) -> "LLMTask":
        return cls(
            component=step.component, title=step.title, description=step.description, inputs=inputs,
            outputs=[OutputSpec(o.name, o.type, getattr(o, "description", "") or "") for o in step.outputs],
            step_id=step.id, input_origins=input_origins(step),
        )

    @property
    def output_names(self) -> List[str]:
        return [o.name for o in self.outputs]

    def example_request(self) -> ExampleRequest:
        return ExampleRequest(component=self.component, task=f"{self.title}\n{self.description}", inputs=self.inputs)


@dataclass
class LLMStepResult:
    outputs: Dict[str, Any]
    attempts: List[LLMAttempt]


# ---- prompt pieces --------------------------------------------------------- #
def input_origins(step: "PlanStep") -> Dict[str, str]:
    """Where each of a step's inputs comes from, as shown in the prompt."""
    out = {}
    for b in getattr(step, "inputs", []) or []:
        if b.source == "variable":
            out[b.param] = f"from variable '{b.variable}'"
        elif b.source == "external":
            out[b.param] = f"from runtime input '{b.key}'"
        else:
            out[b.param] = "constant"
    return out


def format_inputs(inputs: Dict[str, Any], origins: Optional[Dict[str, str]] = None) -> str:
    if not inputs:
        return "(this step takes no inputs)"
    origins = origins or {}
    lines = []
    for name, value in inputs.items():
        origin = f" [{origins[name]}]" if name in origins else ""
        lines.append(f"### input `{name}`{origin}\n{as_text(value)}")
    return "\n\n".join(lines)


def format_inputs_for_step(step: "PlanStep", inputs: Dict[str, Any]) -> str:
    """format_inputs with the origins of a plan step's bindings."""
    return format_inputs(inputs, input_origins(step))


def format_outputs(outputs: List[OutputSpec]) -> str:
    lines = [f'- "{o.name}" (type: {o.type})' + (f" — {o.description}" if o.description else "") for o in outputs]
    return "\n".join(lines) if lines else "- (no outputs declared)"


def user_message(task: LLMTask, examples_block: str = "") -> str:
    """The user message of an LLM step (examples first, then the step itself)."""
    return examples_block + (
        f"STEP: {task.title}\n"
        f"WHAT THIS STEP MUST DO:\n{task.description}\n\n"
        f"INPUTS (already loaded for you):\n{format_inputs(task.inputs, task.input_origins)}\n\n"
        "PRODUCE EXACTLY THESE OUTPUT VARIABLES, as a single JSON object whose keys "
        "are the variable names below and whose values are the content for each "
        "(objects/arrays/strings as appropriate to the stated type):\n"
        f"{format_outputs(task.outputs)}\n\n"
        "Return ONLY that JSON object — no prose, no markdown fences.\n"
        f"RETURN_KEYS: {', '.join(task.output_names)}"
    )


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from a model reply, tolerating reasoning blocks, code
    fences and prose."""
    t = strip_reasoning(text)
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9]*\n?", "", t)
        t = re.sub(r"\n?```$", "", t).strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fall back to the outermost {...} span.
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = json.loads(t[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise RunnerError("Model reply did not contain a JSON object.")


def prompted_system(
    role_prompt: str, spec: PromptSpec, prompt: Union[PromptSource, LoadedPrompt, None] = None, **values: Any
) -> Tuple[str, LoadedPrompt]:
    """The system prompt of a component: its role followed by its own instructions
    (prompt ``spec``, read from ``prompt`` or its default lookup and filled with
    ``values``). Returns the text and the loaded prompt (for its source)."""
    loaded = prompt if isinstance(prompt, LoadedPrompt) else spec.load(prompt)
    instructions = spec.render(loaded.text, **values)
    return (f"{role_prompt}\n{instructions}" if role_prompt else instructions), loaded


def empty_output_problems(outputs: Dict[str, Any], what: str = "content") -> List[str]:
    """An output check: every output must be non-empty."""
    def empty(v: Any) -> bool:
        if isinstance(v, str):
            return not v.strip()
        return v is None or (isinstance(v, (dict, list)) and not v)
    return [f"Output '{name}' is empty; write the {what}." for name, v in outputs.items() if empty(v)]


# ---- the engine -------------------------------------------------------------- #
def run_llm_step(
    task: LLMTask,
    llm: LLMClient,
    *,
    system: str,
    examples_block: str = "",
    max_attempts: int = 2,
    check: Optional[OutputCheck] = None,
) -> LLMStepResult:
    """Ask for ``task``'s outputs as JSON, retrying with feedback.

    ``check`` (optional) returns problems with the parsed outputs (e.g. an empty
    spec); they are fed back like a missing key. Raises :class:`RunnerError` if
    no attempt produced valid outputs.
    """
    names = task.output_names
    base_user = user_message(task, examples_block)
    feedback = ""
    attempts: List[LLMAttempt] = []
    for n in range(1, max_attempts + 1):
        print(f"\tAttempt {n}...")
        reply = llm.complete(system, base_user + feedback)
        try:
            obj = extract_json_object(reply)
        except (RunnerError, ValueError) as e:
            attempts.append(LLMAttempt(attempt=n, reply=reply, problems=[str(e)]))
            feedback = f"\n\nYour previous reply was invalid: {e}. Return ONLY a JSON object."
            continue
        missing = [k for k in names if k not in obj]
        if missing:
            attempts.append(LLMAttempt(attempt=n, reply=reply, problems=[f"missing keys {missing}"]))
            feedback = (
                f"\n\nYour previous reply was missing required keys {missing}. "
                f"Return a JSON object with EXACTLY these keys: {names}."
            )
            continue
        outputs = {k: obj[k] for k in names}  # keep only declared outputs
        problems = check(outputs) if check else []
        attempts.append(LLMAttempt(attempt=n, reply=reply, problems=problems, output=outputs))
        if problems:
            feedback = (
                "\n\nYour previous reply had these problems:\n" + "\n".join(f"- {p}" for p in problems)
                + f"\nReturn a corrected JSON object with EXACTLY these keys: {names}."
            )
            continue
        return LLMStepResult(outputs=outputs, attempts=attempts)

    last = "; ".join(attempts[-1].problems) if attempts else "no attempt"
    where = f" step '{task.step_id}'" if task.step_id else ""
    raise RunnerError(f"{task.component}{where} did not produce valid output after {max_attempts} attempts ({last}).")


def llm_component(
    step: "PlanStep",
    inputs: Dict[str, Any],
    ctx: "ExecutionContext",
    *,
    llm: LLMClient,
    extra_instructions: str = "",
    max_attempts: int = 2,
    example_provider: Optional[ComponentExampleProvider] = None,
    experiment_dir: Optional[str] = None,
    **_ignored: Any,
) -> Dict[str, Any]:
    """Drive one LLM-backed plan step (the runners' entry point; returns the outputs).

    The system prompt is the component role followed by ``extra_instructions``.
    If ``example_provider`` is given, the in-context examples it selects are placed
    at the start of the user prompt and logged to ``<experiment_dir>/icl_<step.id>.json``.
    """
    task = LLMTask.from_step(step, inputs)
    system = role_prompt(step, ctx)
    if extra_instructions:
        system += "\n" + extra_instructions
    block = ""
    if example_provider is not None:
        hits = select_examples(task.example_request(), example_provider, step_id=step.id, experiment_dir=experiment_dir)
        block = render_component_examples(hits, component=step.component)
    return run_llm_step(task, llm, system=system, examples_block=block, max_attempts=max_attempts).outputs
