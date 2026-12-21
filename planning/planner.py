"""The planner: the single LLM touch-point of planning (mirascope v2).

Generates a plan for a query with a bounded repair loop (structural and
data-flow validation errors are fed back), optionally expands `subplan` steps
recursively, and validates the whole tree. The planner's system prompt is the
editable prompt 'planner/main' (see prompts.py), read fresh for every call.
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Union

from mirascope import llm

from components.prompting import LoadedPrompt, PromptSource
from llm_backends import default_format_mode, extract_json_object, normalize_model_id

from .examples import ExampleProvider, ExampleScope, plan_components, render_examples
from .plan import QUERY_INPUT, ExperimentPlan, PlanStep
from .prompts import PLANNER_PROMPT
from .registry import SUBPLAN, ComponentSpec, concrete_registry, default_registry, registry_text
from .validation import count_nodes, validate_dataflow, validate_expanded_plan, validate_plan


def _subquery(parent: ExperimentPlan, step: PlanStep) -> str:
    """Build the task text for recursively expanding one compound step."""
    ctx = "\n".join(f"  - {a}" for a in parent.assumptions) or "  - (none)"
    incoming = step.variable_inputs()
    incoming_txt = ", ".join(incoming) if incoming else "(none)"
    required = step.output_names()
    required_txt = ", ".join(required) if required else "(none declared)"
    return (
        "You are expanding ONE step of a larger plan into its own sub-plan. Produce "
        "a plan whose steps together accomplish exactly this step's goal and yield "
        "its declared output. Do NOT re-solve the parent query.\n\n"
        f"Parent goal: {parent.interpretation}\n"
        f"Inherited assumptions:\n{ctx}\n\n"
        "STEP TO EXPAND:\n"
        f"  title:       {step.title}\n"
        f"  description: {step.description}\n\n"
        "DATA-FLOW CONTRACT (must hold exactly):\n"
        f"  - Variables available to read as inputs (source 'variable'): {incoming_txt}. "
        "The user query is also available as external 'query'.\n"
        f"  - Your sub-plan MUST ultimately produce these output variable(s), with "
        f"these exact names: {required_txt}. The step(s) that produce them are your "
        "terminal step(s); nothing else should depend on them.\n"
        "  - Any other variables you introduce must be produced within this sub-plan "
        "before they are consumed.\n"
    )


class ExperimentPlanner:
    """Generates, expands, and validates an :class:`ExperimentPlan` for a query.

    Parameters
    ----------
    model:
        A mirascope v2 model id, e.g. ``"anthropic/claude-sonnet-4-5"``.
    registry:
        The component menu (defaults to :func:`default_registry`).
    max_repairs:
        Re-prompts with validation feedback before giving up (per scope).
    max_subplan_depth:
        Max nesting of `subplan` decomposition. 0 disables recursion entirely;
        2 allows top-level and one further level.
    max_total_nodes:
        Budget on total steps across the whole tree (breadth guard).
    external_inputs:
        The set of runtime input keys the plan may read via source=='external'.
        Always includes ``"query"``. Add e.g. ``"corpus_root"`` if the executor
        will inject one.
    format_mode:
        mirascope structured-output mode: "tool", "strict" or "json". None (default)
        picks per model (:func:`llm_backends.default_format_mode`): "tool" for
        commercial APIs, "json" (schema in the prompt; works with any chat model)
        for open models. For an open-model server with structured-output support
        (vLLM, SGLang, llama.cpp, recent Ollama), "strict" constrains decoding to
        the schema and is usually more reliable.
    example_provider:
        Source of in-context examples (see section 4), e.g.
        ``StaticExampleProvider(default_examples())`` for manual examples or
        ``RetrievalExampleProvider(pool, k=2)`` for RAG. None disables ICL.
        Examples are fetched once per plan scope (not per repair attempt); those
        using components outside the current registry view are skipped.
    example_format:
        How example plans are rendered: "json" (the output schema; best format
        adherence) or "text" (the compact :func:`render_plan` view; fewer tokens).
    """

    def __init__(
        self,
        model: str,
        registry: Optional[dict[str, ComponentSpec]] = None,
        max_repairs: int = 2,
        max_subplan_depth: int = 2,
        max_total_nodes: int = 30,
        external_inputs: Optional[frozenset[str]] = None,
        format_mode: Optional[str] = None,
        example_provider: Optional[ExampleProvider] = None,
        example_format: Literal["json", "text"] = "json",
        prompt: Union[PromptSource, LoadedPrompt, None] = None,
        **params: Any,
    ) -> None:
        # mirascope v2 model ids are "provider/name"; a bare name is taken as OpenAI.
        self.model = normalize_model_id(model)

        self.registry = registry or default_registry()
        self.max_repairs = max_repairs
        self.max_subplan_depth = max_subplan_depth
        self.max_total_nodes = max_total_nodes
        self.external_inputs = frozenset({QUERY_INPUT}) | frozenset(external_inputs or ())
        self.format_mode = format_mode or default_format_mode(self.model)
        self.params = params
        self.example_provider = example_provider
        self.example_format = example_format
        # The system prompt: None reads 'planner/main' from the settings (or the
        # shipped default) at every call; a file, a PromptText or a LoadedPrompt
        # fixes it for this planner (e.g. an unsaved edit to try out).
        PLANNER_PROMPT.check_source(None if isinstance(prompt, LoadedPrompt) else prompt)
        self.prompt = prompt
        # Which examples were shown for each generated scope (for logging/eval).
        self.examples_log: list[dict[str, Any]] = []
        # Building the call needs no API key; the key is only needed when it runs.
        self._call = self._build_call()

    def _template(self) -> LoadedPrompt:
        return self.prompt if isinstance(self.prompt, LoadedPrompt) else PLANNER_PROMPT.load(self.prompt)

    def _build_call(self) -> llm.Call:
        """The planner call: structured output parsed into an ExperimentPlan.

        `llm.format` pins the structured-output mode ("tool"/"strict"/"json"/"parser").
        `params` are mirascope call params (temperature, max_tokens, thinking, ...).
        """

        @llm.call(self.model, format=llm.format(ExperimentPlan, mode=self.format_mode), **self.params)
        def planner(task: str, registry: str, feedback: str, examples: str) -> list[llm.Message]:
            return [
                llm.messages.system(
                    PLANNER_PROMPT.render(self._template().text, registry=registry, feedback=feedback, examples=examples)
                ),
                llm.messages.user(task),
            ]

        return planner

    def _generate_plan(self, task: str, registry: str, feedback: str, examples: str) -> ExperimentPlan:
        """One planner call, parsed into an :class:`ExperimentPlan` (raises llm.ParseError).

        Parsed here rather than with ``response.parse()``: open reasoning models may
        put a <think>...</think> block (which can contain braces) before the JSON,
        and mirascope's extractor would take the first "{" it finds.
        """
        response = self._call(task, registry, feedback, examples)
        try:
            return ExperimentPlan.model_validate(extract_json_object(response.text()))
        except ValueError as e:  # no JSON object, or pydantic.ValidationError
            raise llm.ParseError(f"The planner reply is not a valid plan: {e}", original_exception=e) from e

    def _examples_text(
        self,
        retrieval_text: str,
        scope: ExampleScope,
        registry_view: dict[str, ComponentSpec],
    ) -> str:
        """Select and render in-context examples for one scope ('' if ICL is off)."""
        if self.example_provider is None:
            return ""
        allowed = set(registry_view)
        hits = self.example_provider.get_examples(
            retrieval_text,
            scope=scope,
            accept=lambda ex: plan_components(ex.plan) <= allowed,
        )
        self.examples_log.append(
            {
                "scope": scope,
                "retrieval_text": retrieval_text,
                "examples": [
                    {"query": h.example.query, "score": h.score, "source": h.example.source}
                    for h in hits
                ],
            }
        )
        return render_examples(hits, fmt=self.example_format)

    def _generate_validated(
        self,
        task: str,
        *,
        require_summarization: bool,
        allow_subplan: bool,
        incoming_vars: frozenset[str] = frozenset(),
        retrieval_text: Optional[str] = None,
        scope: ExampleScope = "plan",
    ) -> tuple[ExperimentPlan, list[str]]:
        """Generate one plan scope with a bounded repair loop (structure + dataflow)."""
        registry_view = self.registry if allow_subplan else concrete_registry(self.registry)
        menu_text = registry_text(registry_view)
        examples_text = self._examples_text(retrieval_text or task, scope, registry_view)
        feedback = ""
        plan: Optional[ExperimentPlan] = None
        issues: list[str] = []
        parse_error: Optional[llm.ParseError] = None
        for _ in range(self.max_repairs + 1):
            try:
                candidate = self._generate_plan(task, menu_text, feedback, examples_text)
            except llm.ParseError as e:
                # Malformed structured output: feed the error back like a validation issue.
                parse_error = e
                feedback = (
                    "\nYour previous reply could not be parsed as a plan; return a plan that "
                    f"matches the schema exactly. Error: {e}\n"
                )
                continue
            plan = candidate
            issues = validate_plan(
                plan,
                registry_view,
                require_summarization=require_summarization,
                allow_subplan=allow_subplan,
            )
            issues += validate_dataflow(
                plan,
                incoming_vars=incoming_vars,
                allowed_external=self.external_inputs,
            )
            if not issues:
                return plan, []
            feedback = (
                "\nYour previous attempt had these problems; fix ALL of them:\n"
                + "\n".join(f"  - {i}" for i in issues)
                + "\n"
            )
        if plan is None:  # every attempt failed to parse
            assert parse_error is not None
            raise parse_error
        return plan, issues  # best effort after exhausting repairs

    def _expand(self, plan: ExperimentPlan, depth: int, counter: dict[str, int]) -> None:
        """Recursively expand `subplan` steps at plan time, honouring the budget."""
        for step in plan.steps:
            if step.component != SUBPLAN or step.subplan is not None:
                continue
            if counter["nodes"] >= self.max_total_nodes:
                # Leave unexpanded on purpose; validate_expanded_plan will flag both
                # the budget breach and the unexpanded subplan.
                continue
            child_depth = depth + 1
            allow_further = child_depth < self.max_subplan_depth
            sub, _ = self._generate_validated(
                _subquery(plan, step),
                require_summarization=False,
                allow_subplan=allow_further,
                incoming_vars=frozenset(step.variable_inputs()),
                # Retrieve on the step itself, not the long contract-laden task text.
                retrieval_text=f"{step.title}\n{step.description}",
                scope="subplan",
            )
            sub.query = step.title  # tidy label for rendering
            step.subplan = sub
            counter["nodes"] += count_nodes(sub)
            self._expand(sub, child_depth, counter)

    def plan(self, query: str, *, expand: bool = True) -> tuple[ExperimentPlan, list[str]]:
        """Generate, (optionally) expand, and validate a plan.

        Returns the plan tree and the list of remaining validation issues (empty
        on success). The caller decides whether to proceed on a non-empty list.
        """
        print(f"\tplanner: {self._template().source_summary()}")  # also fails early if it is missing
        self.examples_log = []

        top, _ = self._generate_validated(
            query,
            require_summarization=True,
            allow_subplan=self.max_subplan_depth > 0,
            incoming_vars=frozenset(),
            retrieval_text=query,
            scope="plan",
        )
        if expand and self.max_subplan_depth > 0:
            self._expand(top, depth=0, counter={"nodes": count_nodes(top)})

        issues = validate_expanded_plan(
            top,
            self.registry,
            max_depth=self.max_subplan_depth,
            max_total_nodes=self.max_total_nodes,
            external_inputs=self.external_inputs,
        )
        return top, issues
