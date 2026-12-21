"""Model-backend helpers shared by the planner, the component runners and
dataset selection, so the agent runs on commercial APIs and on open models alike.

Model ids are mirascope v2 ids, "<provider>/<model>":

* commercial APIs:  "openai/gpt-5-mini", "anthropic/claude-sonnet-4-5", "google/gemini-2.5-pro"
* Ollama (local):   "ollama/qwen3:32b"           -- built into mirascope, no key needed
                    (server URL: OLLAMA_BASE_URL, default http://localhost:11434/v1/)
* hosted open models: "openrouter/...", "together/..." (keys: OPENROUTER_API_KEY, TOGETHER_API_KEY)
* any other OpenAI-compatible server (vLLM, LM Studio, llama.cpp, TGI, SGLang):
  call :func:`register_openai_compatible` once at startup, e.g.
  ``register_openai_compatible("vllm", "http://localhost:8000/v1")`` and then use
  "vllm/Qwen/Qwen3-32B" (the part after "vllm/" is what the server is sent).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, ClassVar, Dict, Literal, Optional, Protocol, runtime_checkable

from mirascope import llm
from mirascope.llm.providers import BaseOpenAICompletionsProvider

__all__ = [
    "LLMClient",
    "MirascopeLLM",
    "normalize_model_id",
    "register_openai_compatible",
    "default_format_mode",
    "strip_reasoning",
    "extract_json_object",
]

# Providers whose APIs reliably honour a forced tool call (mirascope's "tool" mode).
_TOOL_MODE_PROVIDERS = frozenset({"openai", "anthropic", "google", "xai", "mirascope"})


def normalize_model_id(model: str) -> str:
    """A mirascope v2 model id ("provider/name"); a bare name is taken as OpenAI."""
    return model if "/" in model else f"openai/{model}"


def default_format_mode(model_id: str) -> Literal["tool", "json"]:
    """Structured-output mode that works for ``model_id`` without extra setup.

    Commercial APIs get "tool" (forced tool call, schema enforced by the provider).
    Everything else gets "json": the schema goes into the system prompt and the
    reply is parsed and validated locally, which works with any chat model. If
    your open-model server supports structured outputs (vLLM, recent Ollama, ...),
    "strict" (grammar-constrained decoding) is usually more reliable; pass it
    explicitly.
    """
    provider = normalize_model_id(model_id).split("/", 1)[0]
    return "tool" if provider in _TOOL_MODE_PROVIDERS else "json"


def register_openai_compatible(
    prefix: str,
    base_url: str,
    *,
    api_key: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> None:
    """Route model ids "<prefix>/<model>" to an OpenAI-compatible server.

    For vLLM, LM Studio, llama.cpp's server, TGI, SGLang, a self-hosted gateway,
    ... (Ollama needs no registration: use "ollama/<model>"). The server is sent
    "<model>", i.e. the id without "<prefix>/". The API key is ``api_key``, else
    the environment variable ``api_key_env``, else a placeholder (most local
    servers ignore it). Structured output: "json" mode (the default for such ids)
    works with any server; "strict" sends ``response_format`` json_schema, which
    vLLM, SGLang, llama.cpp and recent Ollama/LM Studio versions support.
    """
    prefix = prefix.rstrip("/")
    if prefix in ("openai", "anthropic", "google", "ollama"):
        raise ValueError(f"'{prefix}' is a built-in mirascope provider prefix; choose another one.")
    key = api_key or (os.environ.get(api_key_env) if api_key_env else None) or "not-needed"

    class _OpenAICompatibleProvider(BaseOpenAICompletionsProvider):
        id: ClassVar[str] = prefix
        default_scope: ClassVar[str] = f"{prefix}/"
        api_key_env_var: ClassVar[str] = api_key_env or f"{prefix.upper().replace('-', '_')}_API_KEY"
        api_key_required: ClassVar[bool] = False
        provider_name: ClassVar[Optional[str]] = prefix

        def _model_name(self, model_id: str) -> str:
            return model_id.removeprefix(f"{prefix}/")

    llm.register_provider(_OpenAICompatibleProvider(api_key=key, base_url=base_url), scope=f"{prefix}/")


# Many open reasoning models (Qwen3, DeepSeek-R1, QwQ, gpt-oss via some servers,
# ...) write their reasoning into the reply text. It may contain braces and code,
# which would break JSON/code extraction, so it is removed before parsing.
_REASONING_BLOCK_RE = re.compile(
    r"<(think|thinking|reasoning)>.*?</\1>\s*", re.DOTALL | re.IGNORECASE
)
_DANGLING_CLOSE_RE = re.compile(r"^.*?</(think|thinking|reasoning)>\s*", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """``text`` without <think>...</think>-style reasoning blocks. Also handles a
    reply that starts inside the block (chat templates that pre-fill "<think>")."""
    text = _REASONING_BLOCK_RE.sub("", text)
    if re.search(r"</(think|thinking|reasoning)>", text, re.IGNORECASE):
        text = _DANGLING_CLOSE_RE.sub("", text, count=1)
    return text.strip()


def extract_json_object(text: str) -> Dict[str, Any]:
    """The first JSON object in a model reply (after removing reasoning blocks),
    tolerating code fences and prose around it. Raises ValueError if none parses."""
    text = strip_reasoning(text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("The reply contains no JSON object.")


# --------------------------------------------------------------------------- #
# The text-in/text-out client every LLM-backed component depends on.
# (Moved here from component_runners so that components living in their own
# packages can use it without importing component_runners.)
# --------------------------------------------------------------------------- #
@runtime_checkable
class LLMClient(Protocol):
    """Minimal text-in/text-out interface the LLM components depend on."""

    def complete(self, system: str, user: str) -> str: ...


class MirascopeLLM:
    """Default backend: a mirascope v2 ``llm.Model`` returning plain text.

    ``model`` is any mirascope model id: a commercial API ("openai/gpt-5-mini",
    "anthropic/..."), a local Ollama model ("ollama/qwen3:32b") or any
    OpenAI-compatible server registered with :func:`register_openai_compatible`
    ("vllm/Qwen/Qwen3-32B"). ``params`` are mirascope call params (temperature,
    max_tokens, top_p, seed, stop_sequences, thinking, ...). Building the model
    needs no API key; the key is only needed when ``complete`` is called.
    Reasoning blocks that open models write into their reply (<think>...</think>)
    are stripped from the returned text. Swap in your own object with a
    ``complete`` method to use a different backend.
    """

    def __init__(self, model: str, **params: Any) -> None:
        self.model = normalize_model_id(model)
        self.params = params
        self._model = llm.Model(self.model, **params)

    @property
    def llm_model(self) -> llm.Model:
        """The underlying mirascope model, for code that calls mirascope directly."""
        return self._model

    def complete(self, system: str, user: str) -> str:
        response = self._model.call([llm.messages.system(system), llm.messages.user(user)])
        return strip_reasoning(response.text())
