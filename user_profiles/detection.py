"""Detecting the user profile from the query.

    detect_profile(query, deciders)  -> ProfileDetection

A *decider* picks one option from a list. Two are provided:

  * ``DecisionsAPIDecider`` -- OpenAI's Decisions API (``client.decisions.create``,
    openai >= 3.26), a one-question "choice" request. It is fast and returns a
    confidence and a probability for every option.
  * ``LLMDecider`` -- any LLMClient (``complete(system, user)``), asked for JSON and
    checked against the options; it gives no confidence. Works with every backend.

``detect_profile`` tries the deciders in order and uses the first that answers.
A non-default profile is only kept if the decider's confidence reaches the
profile set's ``min_confidence``; otherwise, and if every decider fails, the
default profile is used. Detection never raises for a failed model call: the
reason is recorded in the result instead.

The instructions are the editable prompt 'user_profiles/detect' (prompts.py);
the options and their descriptions come from the profile set (profiles.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from llm_backends import LLMClient, extract_json_object

from .prompts import DETECT_PROMPT
from .profiles import ProfileSet, load_profiles
from .schemas import ProfileDetection

DECISIONS_MODEL = "gpt-6-luna"
QUESTION_NAME = "user_profile"


@dataclass
class Choice:
    value: str
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = field(default_factory=dict)


class Decider(Protocol):
    method: str
    model: str

    def choose(self, instructions: str, text: str, options: Sequence[Tuple[str, str]]) -> Choice:
        """Pick one of ``options`` ((value, description) pairs) for ``text``."""
        ...


class DecisionsAPIDecider:
    """OpenAI's Decisions API. ``client``: an ``openai.OpenAI`` (default: a new
    one, reading OPENAI_API_KEY / OPENAI_BASE_URL from the environment)."""

    method = "decisions_api"

    def __init__(self, model: str = DECISIONS_MODEL, client: Any = None, timeout: float = 20.0) -> None:
        self.model, self._client, self.timeout = model, client, timeout

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI()
        return self._client

    def choose(self, instructions: str, text: str, options: Sequence[Tuple[str, str]]) -> Choice:
        decision = self.client.decisions.create(
            model=self.model,
            input=text,
            questions=[{
                "type": "choice",
                "name": QUESTION_NAME,
                "instructions": instructions,
                "choices": [{"value": value, "description": description} for value, description in options],
            }],
            timeout=self.timeout,
        )
        answer = decision.answers[0]
        if answer.type != "choice":
            raise RuntimeError(f"the Decisions API returned a {answer.type!r} answer instead of a choice")
        return Choice(
            value=str(answer.choice),
            confidence=answer.confidence,
            probabilities={str(p.value): p.probability for p in (answer.probabilities or [])},
        )


class LLMDecider:
    """Any chat model, asked to reply with JSON naming one option."""

    method = "llm"

    def __init__(self, llm: LLMClient, model: str = "", max_attempts: int = 2) -> None:
        self.llm, self.max_attempts = llm, max_attempts
        self.model = model or str(getattr(llm, "model", "") or type(llm).__name__)

    def choose(self, instructions: str, text: str, options: Sequence[Tuple[str, str]]) -> Choice:
        values = [value for value, _ in options]
        system = (
            f"{instructions}\n\nThe options:\n"
            + "\n".join(f"- {value}: {description}" for value, description in options)
            + f'\n\nReply with only a JSON object: {{"{QUESTION_NAME}": "<one of: {", ".join(values)}>"}}'
        )
        problem = ""
        for _ in range(self.max_attempts):
            user = f"The question:\n{text}" + (f"\n\nYour previous reply was invalid: {problem}" if problem else "")
            reply = self.llm.complete(system, user)
            try:
                value = str(extract_json_object(reply).get(QUESTION_NAME, "")).strip()
            except ValueError as e:
                problem = str(e)
                continue
            if value in values:
                return Choice(value=value)
            problem = f"'{value}' is not one of {values}."
        raise RuntimeError(f"no valid option after {self.max_attempts} attempts ({problem})")


def detect_profile(
    query: str,
    deciders: Sequence[Decider],
    *,
    profiles: Optional[ProfileSet] = None,
    prompt: Any = None,
) -> ProfileDetection:
    """The profile of whoever wrote ``query`` (see the module docstring).
    ``prompt``: an explicit source for the instructions (a file, PromptText, ...)."""
    profiles = profiles or load_profiles()
    template = DETECT_PROMPT.load(prompt)
    instructions = DETECT_PROMPT.render(template.text)
    options = [(p.name, p.description) for p in profiles.profiles]
    notes: List[str] = []
    for decider in deciders:
        try:
            choice = decider.choose(instructions, query, options)
        except Exception as e:  # try the next decider; detection must not stop an experiment
            notes.append(f"{decider.method} ({decider.model}) failed: {type(e).__name__}: {e}")
            continue
        if choice.value not in profiles.names():
            notes.append(f"{decider.method} ({decider.model}) chose the unknown profile '{choice.value}'")
            continue
        profile = choice.value
        if (
            profile != profiles.default and choice.confidence is not None
            and choice.confidence < profiles.min_confidence
        ):
            notes.append(
                f"'{profile}' was chosen with confidence {choice.confidence:.2f}, below the minimum "
                f"{profiles.min_confidence:.2f}; using the default profile"
            )
            profile = profiles.default
        return ProfileDetection(
            profile=profile, label=profiles.get(profile).label, method=decider.method, model=decider.model,
            chosen=choice.value, confidence=choice.confidence, probabilities=choice.probabilities,
            notes=notes, prompt=template.source(),
        )
    notes.append("no detector answered; using the default profile")
    return default_detection(profiles, method="default", notes=notes, prompt=template.source())


def default_detection(profiles: ProfileSet, *, method: str = "default", notes: Sequence[str] = (), **extra: Any) -> ProfileDetection:
    return ProfileDetection(
        profile=profiles.default, label=profiles.default_profile.label, method=method, notes=list(notes), **extra
    )


def given_profile(name: str, profiles: Optional[ProfileSet] = None) -> ProfileDetection:
    """A profile chosen by the user (or a test), not detected."""
    profiles = profiles or load_profiles()
    return ProfileDetection(profile=name, label=profiles.get(name).label, method="given")
