"""One way to name a model, whichever provider serves it.

A model is written `provider:model_id`, for example

    anthropic:claude-sonnet-4-5
    bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0
    openai:gpt-4.1
    ollama:llama3.1
    compatible:my-model            any OpenAI-compatible endpoint (vLLM, LM Studio, a gateway); set MODEL_BASE_URL
    litellm:gemini/gemini-2.0-flash   anything LiteLLM can reach

The platform uses a model in two shapes, and this module builds both from
the same name:

    completion_for(spec)      prompt -> text, for the LangGraph specialists
    strands_model_for(spec)   a Strands `Model`, for the tool-calling agent

`readiness(spec)` says what is missing (a package, an environment variable)
without calling anything, so a run can refuse to start instead of failing
halfway through. `register` adds a provider, which is how the tests plug in
a scripted one and how a locally hosted model would be added.

Nothing here has been run against a live provider. The request shapes for
the OpenAI-compatible route are tested against a fake HTTP server; the
Anthropic, Bedrock and LiteLLM routes delegate to their SDKs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

type Completion = Callable[[str], str]

MAX_OUTPUT_TOKENS = 1024
REQUEST_TIMEOUT_SECONDS = 120.0
OPENAI_BASE_URL = "https://api.openai.com/v1"
OLLAMA_BASE_URL = "http://localhost:11434/v1"


class ModelNotReady(RuntimeError):
    """The model cannot be used as configured. The message lists everything that is missing."""


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model_id: str

    @classmethod
    def parse(cls, text: str) -> "ModelSpec":
        provider, _, model_id = text.strip().partition(":")
        if not provider or not model_id.strip():
            raise ValueError(f"Write a model as provider:model_id, for example anthropic:claude-sonnet-4-5 (got {text!r}).")
        if provider not in _PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}. Known providers: {', '.join(sorted(_PROVIDERS))}.")
        return cls(provider, model_id.strip())

    def __str__(self) -> str:
        return f"{self.provider}:{self.model_id}"


@dataclass(frozen=True)
class Provider:
    name: str
    completion: Callable[[ModelSpec], Completion]
    strands_model: Callable[[ModelSpec], Any]
    packages: tuple[str, ...] = ()            # needed for either shape
    strands_packages: tuple[str, ...] = ()    # needed only for the Strands shape
    required_env: tuple[str, ...] = ()        # every one must be set
    any_env: tuple[str, ...] = ()             # at least one must be set
    note: str = ""


_PROVIDERS: dict[str, Provider] = {}


def register(provider: Provider) -> None:
    _PROVIDERS[provider.name] = provider


def providers() -> list[str]:
    return sorted(_PROVIDERS)


def readiness(spec: ModelSpec, *, strands: bool = True, env: dict[str, str] | None = None) -> list[str]:
    """What is missing before this model can be called. Empty means ready.
    Checks packages and environment only; it does not prove a key is valid."""
    env = os.environ if env is None else env  # type: ignore[assignment]
    provider, missing = _PROVIDERS[spec.provider], []
    for package in provider.packages + (provider.strands_packages if strands else ()):
        if importlib.util.find_spec(package) is None:
            missing.append(f"install the `{package}` package")
    missing += [f"set {name}" for name in provider.required_env if not env.get(name)]
    if provider.any_env and not any(env.get(name) for name in provider.any_env):
        missing.append(f"set one of {', '.join(provider.any_env)}")
    return missing


def _require_ready(spec: ModelSpec, *, strands: bool) -> Provider:
    missing = readiness(spec, strands=strands)
    if missing:
        raise ModelNotReady(f"{spec} is not ready: {'; '.join(missing)}.")
    return _PROVIDERS[spec.provider]


def completion_for(spec: ModelSpec, *, retries: int = 3, cache_dir: Path | None = None) -> "MeteredCompletion":
    """`prompt -> text` for this model, with retries, call counting and an optional on-disk cache."""
    provider = _require_ready(spec, strands=False)
    return MeteredCompletion(provider.completion(spec), name=str(spec), retries=retries, cache_dir=cache_dir)


def strands_model_for(spec: ModelSpec) -> Any:
    """A Strands `Model` for this model, at temperature 0 where the provider allows it."""
    return _require_ready(spec, strands=True).strands_model(spec)


# ---------------------------------------------------------------------------
# Retries, counting and cache
# ---------------------------------------------------------------------------


@dataclass
class MeteredCompletion:
    """Wraps a completion function for evaluation runs.

    - retries a failed call with exponential backoff, then re-raises
    - counts calls, so a report can say what a run cost in requests
    - with `cache_dir`, stores each reply under a hash of the model name and
      the prompt, so a re-run of the same prompt costs nothing and returns
      the same text. Delete the directory to force fresh replies.
    """

    complete: Completion
    name: str = "model"
    retries: int = 3
    cache_dir: Path | None = None
    sleep: Callable[[float], None] = time.sleep
    calls: int = 0
    cache_hits: int = 0
    failures: int = 0
    _memory: dict[str, str] = field(default_factory=dict, repr=False)

    def _path(self, prompt: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return Path(self.cache_dir) / f"{hashlib.sha256(f'{self.name}\n{prompt}'.encode()).hexdigest()}.json"

    def __call__(self, prompt: str) -> str:
        path = self._path(prompt)
        if path is not None and path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())["reply"]
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                self.calls += 1
                reply = self.complete(prompt)
                break
            except Exception as err:  # noqa: BLE001 - any provider error is retried, then surfaced
                last = err
                self.failures += 1
                if attempt < self.retries:
                    self.sleep(min(30.0, 2.0 ** attempt))
        else:
            raise RuntimeError(f"{self.name} failed after {self.retries + 1} attempts: {type(last).__name__}") from last
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"model": self.name, "prompt": prompt, "reply": reply}))
        return reply


# ---------------------------------------------------------------------------
# Built-in providers
# ---------------------------------------------------------------------------


def _anthropic_completion(spec: ModelSpec) -> Completion:
    from llm_agents import anthropic_completion

    return anthropic_completion(spec.model_id)


def _anthropic_strands(spec: ModelSpec) -> Any:
    from strands.models.anthropic import AnthropicModel

    return AnthropicModel(model_id=spec.model_id, max_tokens=MAX_OUTPUT_TOKENS, params={"temperature": 0})


def _bedrock_completion(spec: ModelSpec) -> Completion:
    from bedrock_models import bedrock_completion

    return bedrock_completion(spec.model_id, role="eval", max_output_tokens=MAX_OUTPUT_TOKENS)


def _bedrock_strands(spec: ModelSpec) -> Any:
    from strands.models.bedrock import BedrockModel

    return BedrockModel(model_id=spec.model_id, region_name=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"), temperature=0)


def _endpoint(spec: ModelSpec) -> tuple[str, str | None]:
    """Base URL and API key for an OpenAI-compatible provider."""
    if spec.provider == "openai":
        return os.environ.get("OPENAI_BASE_URL") or OPENAI_BASE_URL, os.environ.get("OPENAI_API_KEY")
    if spec.provider == "ollama":
        return os.environ.get("OLLAMA_BASE_URL") or OLLAMA_BASE_URL, None
    return os.environ["MODEL_BASE_URL"], os.environ.get("MODEL_API_KEY")


def openai_compatible_completion(model_id: str, base_url: str, api_key: str | None = None, *, client: Any = None) -> Completion:
    """`prompt -> text` through the chat completions route that OpenAI,
    Ollama, vLLM, LM Studio and most gateways share.

    MODEL_EXTRA_BODY (a JSON object) is merged into every request body, for
    models that need different fields: for example
    {"max_completion_tokens": 2048, "max_tokens": null, "temperature": null}
    for a model that rejects `max_tokens` or a fixed temperature. A null
    value removes the field."""
    import httpx

    extra = json.loads(os.environ.get("MODEL_EXTRA_BODY") or "{}")
    if not isinstance(extra, dict):
        raise ValueError("MODEL_EXTRA_BODY must be a JSON object.")
    http = client or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def complete(prompt: str) -> str:
        body: dict[str, Any] = {"model": model_id, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": MAX_OUTPUT_TOKENS}
        body.update(extra)
        body = {k: v for k, v in body.items() if v is not None}
        response = http.post(f"{base_url.rstrip('/')}/chat/completions", json=body, headers=headers)
        response.raise_for_status()
        choices = response.json().get("choices") or []
        if not choices:
            raise RuntimeError("The model returned no choices.")
        return choices[0].get("message", {}).get("content") or ""

    return complete


def _compatible_completion(spec: ModelSpec) -> Completion:
    base_url, api_key = _endpoint(spec)
    return openai_compatible_completion(spec.model_id, base_url, api_key)


def _compatible_strands(spec: ModelSpec) -> Any:
    from strands.models.openai import OpenAIModel

    base_url, api_key = _endpoint(spec)
    return OpenAIModel(client_args={"base_url": base_url, "api_key": api_key or "not-needed"}, model_id=spec.model_id,
                       params={"temperature": 0, "max_tokens": MAX_OUTPUT_TOKENS})


def _litellm_completion(spec: ModelSpec) -> Completion:
    import litellm

    def complete(prompt: str) -> str:
        response = litellm.completion(model=spec.model_id, messages=[{"role": "user", "content": prompt}], temperature=0,
                                      max_tokens=MAX_OUTPUT_TOKENS, timeout=REQUEST_TIMEOUT_SECONDS)
        return response.choices[0].message.content or ""

    return complete


def _litellm_strands(spec: ModelSpec) -> Any:
    from strands.models.litellm import LiteLLMModel

    return LiteLLMModel(model_id=spec.model_id, params={"temperature": 0, "max_tokens": MAX_OUTPUT_TOKENS})


register(Provider("anthropic", _anthropic_completion, _anthropic_strands, packages=("anthropic",), required_env=("ANTHROPIC_API_KEY",)))
register(Provider("bedrock", _bedrock_completion, _bedrock_strands, packages=("boto3",), any_env=("AWS_REGION", "AWS_DEFAULT_REGION"),
                  note="AWS credentials come from the usual chain (environment, profile or role) and are not checked here."))
register(Provider("openai", _compatible_completion, _compatible_strands, packages=("httpx",), strands_packages=("openai",), required_env=("OPENAI_API_KEY",)))
register(Provider("ollama", _compatible_completion, _compatible_strands, packages=("httpx",), strands_packages=("openai",),
                  note="Expects an Ollama server at OLLAMA_BASE_URL (default http://localhost:11434/v1)."))
register(Provider("compatible", _compatible_completion, _compatible_strands, packages=("httpx",), strands_packages=("openai",), required_env=("MODEL_BASE_URL",),
                  note="Any OpenAI-compatible endpoint. MODEL_API_KEY is sent as a bearer token when set."))
register(Provider("litellm", _litellm_completion, _litellm_strands, packages=("litellm",),
                  note="LiteLLM reads each provider's own key from the environment; that is not checked here."))

__all__ = ["Completion", "MeteredCompletion", "ModelNotReady", "ModelSpec", "Provider", "completion_for", "openai_compatible_completion",
           "providers", "readiness", "register", "strands_model_for"]
