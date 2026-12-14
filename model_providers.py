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

Only the ollama provider's completion route has been run against a live
server, once, in the live-eval CI job. The request shapes for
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
STRANDS_MAX_OUTPUT_TOKENS = 4096   # a tool-calling turn carries a tool call or the structured answer, not just one query
PROTECTED_BODY_FIELDS = ("model", "messages")
REQUEST_TIMEOUT_SECONDS = 120.0
MAX_TIMEOUT_SECONDS = 86400.0   # a day; anything longer is a mistake, and far larger values overflow in the HTTP client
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
        provider, model_id = provider.strip().lower(), model_id.strip()
        if not provider or not model_id or any(ch.isspace() for ch in model_id):
            raise ValueError(f"Write a model as provider:model_id, for example anthropic:claude-sonnet-4-5 (got {text!r}).")
        if provider not in _PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}. Known providers: {', '.join(sorted(_PROVIDERS))}.")
        return cls(provider, model_id)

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
    if spec.provider not in _PROVIDERS:
        return [f"provider {spec.provider!r} is not registered"]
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


def spec_from_setting(value: str, default_provider: str) -> ModelSpec:
    """A model named in configuration: `provider:model_id`, or a bare model id for `default_provider`. A bare
    id may itself contain a colon (Bedrock ids do), so only a registered provider name before the first colon
    counts as a provider."""
    prefix, _, rest = value.strip().partition(":")
    if not prefix.strip() or (prefix.strip().lower() in _PROVIDERS and not rest.strip()):
        raise ValueError(f"Write a model as a model id or provider:model_id (got {value!r}).")
    if rest and prefix.strip().lower() in _PROVIDERS:
        return ModelSpec.parse(value)
    return ModelSpec.parse(f"{default_provider}:{value.strip()}")


def lazy_completion(spec: ModelSpec, *, retries: int = 1) -> Completion:
    """`prompt -> text` that builds the client on first use, so a process can start, and report a missing key
    or package clearly, before any model is called. One retry by default: this is for serving requests, where
    a person is waiting and several seconds of backoff per model call is worse than a prompt refusal."""
    built: list[MeteredCompletion] = []

    def complete(prompt: str) -> str:
        if not built:
            built.append(completion_for(spec, retries=retries))
        return built[0](prompt)

    return complete


def unchecked(spec: ModelSpec) -> str:
    """What `readiness` cannot check for this provider, in the provider's own words."""
    return _PROVIDERS[spec.provider].note if spec.provider in _PROVIDERS else ""


def _settings(spec: ModelSpec) -> str:
    """Everything besides the prompt that changes a reply: part of the cache key, so the same model name
    at another endpoint or with other request fields never reads this one's cached replies."""
    if spec.provider in ("openai", "ollama", "compatible"):
        return json.dumps([_endpoint(spec)[0], os.environ.get("MODEL_EXTRA_BODY") or ""])
    return ""


def completion_for(spec: ModelSpec, *, retries: int = 3, cache_dir: Path | None = None) -> "MeteredCompletion":
    """`prompt -> text` for this model, with retries, call counting and an optional on-disk cache."""
    provider = _require_ready(spec, strands=False)
    return MeteredCompletion(provider.completion(spec), name=str(spec), retries=retries, cache_dir=cache_dir, settings=_settings(spec))


def strands_model_for(spec: ModelSpec) -> Any:
    """A Strands `Model` for this model, at temperature 0 where the provider allows it."""
    return _require_ready(spec, strands=True).strands_model(spec)


# ---------------------------------------------------------------------------
# Retries, counting and cache
# ---------------------------------------------------------------------------


class EmptyReply(RuntimeError):
    """The provider answered with no text."""


class Truncated(RuntimeError):
    """The reply stopped at the output limit. Half a reply is not a reply: a query cut off after its time bound
    is still a valid query with its last conditions missing, and it would pass every gate. So a cut-off reply
    is raised, the agents treat it like any model failure, and the request is refused."""


class Declined(RuntimeError):
    """The model answered, and its answer was a refusal to reply. This is the model's decision, not an
    outage: it is counted apart from errors and never retried.

    The Anthropic route raises it on stop_reason=refusal, the Bedrock route when a guardrail or content filter
    replaced the reply, the OpenAI-compatible route on finish_reason=content_filter. On Bedrock that is the
    platform's filter and not the model, but it is handled the same way: asking again changes nothing. The
    Strands runtime has no equivalent."""


def _retryable(err: Exception) -> bool:
    """Retry what waiting can fix. A spent budget, a bad key or a malformed request will fail the same way again."""
    if type(err).__name__ == "BudgetExceeded":
        return False
    response = getattr(err, "response", None)
    status = getattr(response, "status_code", None) or getattr(err, "status_code", None)
    if isinstance(response, dict):                      # botocore puts the HTTP status inside a dict
        status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    return not (isinstance(status, int) and 400 <= status < 500 and status not in (408, 429))


@dataclass
class MeteredCompletion:
    """Wraps a completion function for evaluation runs.

    - retries a failed call with exponential backoff when waiting could help,
      then re-raises
    - counts calls, and counts `errors`: prompts that got no reply at all, so
      a run can tell "the model answered badly" from "the model never answered"
    - treats an empty reply as a failure, not as an answer
    - with `cache_dir`, stores each reply under a hash of the model
      name, its endpoint settings and the prompt, so a re-run of the same
      prompt costs nothing and returns the same text. An unreadable cache
      file is treated as a miss, and a cache that cannot be written is
      switched off for the run (`cache_write_failed`) without losing the
      reply. Delete the directory to force fresh replies.

    Not thread-safe: an evaluation run calls it from one thread.
    """

    complete: Completion
    name: str = "model"
    retries: int = 3
    cache_dir: Path | None = None
    sleep: Callable[[float], None] | None = None   # defaults to time.sleep
    settings: str = ""
    calls: int = 0
    cache_hits: int = 0
    failures: int = 0
    errors: int = 0
    empty_replies: int = 0
    declined: int = 0
    truncated: int = 0
    cache_write_failed: bool = False

    def _path(self, prompt: str) -> Path | None:
        if self.cache_dir is None:
            return None
        key = json.dumps([self.name, self.settings, prompt])
        return Path(self.cache_dir) / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def _cached(self, path: Path | None) -> str | None:
        if path is None or not path.exists():
            return None
        try:
            reply = json.loads(path.read_text())["reply"]
        except (ValueError, KeyError, TypeError, OSError):
            return None
        return reply if isinstance(reply, str) and reply else None

    def __call__(self, prompt: str) -> str:
        path = self._path(prompt)
        cached = self._cached(path)
        if cached is not None:
            self.cache_hits += 1
            return cached
        attempts, last = max(0, self.retries) + 1, None
        for attempt in range(attempts):
            try:
                self.calls += 1
                reply = self.complete(prompt)
                if not isinstance(reply, str) or not reply.strip():
                    # No text at all is not an answer: usually a token cap spent before any content, or a filtered reply.
                    self.empty_replies += 1
                    raise EmptyReply(f"{self.name} returned an empty reply")
                break
            except Declined:
                self.declined += 1
                raise
            except Truncated:
                # Not retried: the same prompt stops at the same limit, at the same price. Not counted as a
                # provider error either: the model answered and its answer is unusable, which is its failure.
                self.truncated += 1
                raise
            except Exception as err:  # noqa: BLE001 - any provider error is counted, retried if that could help, then surfaced
                last = err
                self.failures += 1
                if not _retryable(err):
                    self.errors += 1
                    raise
                if attempt < attempts - 1:
                    (self.sleep or time.sleep)(min(30.0, 2.0 ** attempt))
        else:
            self.errors += 1
            raise RuntimeError(f"{self.name} failed after {attempts} attempts: {type(last).__name__}") from last
        if path is not None and not self.cache_write_failed:
            partial = path.with_suffix(".tmp")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                partial.write_text(json.dumps({"model": self.name, "prompt": prompt, "reply": reply}))
                partial.replace(path)                   # a half-written file is never left under the real name
            except OSError:
                # A cache that cannot be written must never cost the reply it was meant to save.
                self.cache_write_failed = True
                try:
                    partial.unlink(missing_ok=True)
                except OSError:
                    pass
        return reply


# ---------------------------------------------------------------------------
# Built-in providers
# ---------------------------------------------------------------------------


def _anthropic_completion(spec: ModelSpec) -> Completion:
    # No temperature is sent on either Anthropic route. Strands 1.65 documents that API version 2026-10-21, the
    # default on anthropic 2.x, rejects sampling parameters, and refuses to build such a request. Replies are
    # therefore not pinned to be repeatable; use the reply cache or repeats to see how much they vary.
    import anthropic

    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        message = client.messages.create(model=spec.model_id, max_tokens=MAX_OUTPUT_TOKENS, messages=[{"role": "user", "content": prompt}])
        text = "".join(block.text for block in message.content if block.type == "text")
        if str(getattr(message, "stop_reason", None)) == "max_tokens":
            raise Truncated(f"{spec.model_id} stopped at the output limit of {MAX_OUTPUT_TOKENS} tokens")
        if not text.strip():
            reason = str(getattr(message, "stop_reason", None))
            if reason == "refusal":
                raise Declined(f"{spec.model_id} declined to reply (stop_reason=refusal)")
            raise EmptyReply(f"{spec.model_id} returned no text (stop_reason={reason})")
        return text

    return complete


def _anthropic_strands(spec: ModelSpec) -> Any:
    from strands.models.anthropic import AnthropicModel

    return AnthropicModel(model_id=spec.model_id, max_tokens=STRANDS_MAX_OUTPUT_TOKENS)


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

    MODEL_TIMEOUT_SECONDS is how long to wait for one reply (default 120).

    MODEL_EXTRA_BODY (a JSON object) is merged into every request body, for
    models that need different fields: for example
    {"max_completion_tokens": 2048, "max_tokens": null, "temperature": null}
    for a model that rejects `max_tokens` or a fixed temperature. A null
    value removes the field."""
    import httpx

    extra, timeout = _extra_body(), request_timeout()
    http = client or httpx.Client(timeout=timeout)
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
        finished = str(choices[0].get("finish_reason") or "")
        if finished == "length":
            raise Truncated(f"{model_id} stopped at the output limit (finish_reason=length)")
        if finished == "content_filter":
            raise Declined(f"{model_id} did not answer (finish_reason=content_filter)")
        return choices[0].get("message", {}).get("content") or ""

    return complete


def request_timeout() -> float:
    """Seconds to wait for one reply: MODEL_TIMEOUT_SECONDS, or two minutes. A model served from a CPU can
    need far longer than a hosted one, and a reply cut off by the clock is scored as the provider failing."""
    raw = os.environ.get("MODEL_TIMEOUT_SECONDS")
    if not raw:
        return REQUEST_TIMEOUT_SECONDS
    try:
        seconds = float(raw)
    except ValueError:
        seconds = 0.0
    if not 0 < seconds <= MAX_TIMEOUT_SECONDS:
        raise ValueError(f"MODEL_TIMEOUT_SECONDS must be a number of seconds above zero and at most {MAX_TIMEOUT_SECONDS:g}.")
    return seconds


def _extra_body() -> dict[str, Any]:
    extra = json.loads(os.environ.get("MODEL_EXTRA_BODY") or "{}")
    if not isinstance(extra, dict):
        raise ValueError("MODEL_EXTRA_BODY must be a JSON object.")
    if any(name in extra for name in PROTECTED_BODY_FIELDS):
        raise ValueError(f"MODEL_EXTRA_BODY cannot set {' or '.join(PROTECTED_BODY_FIELDS)}.")
    return extra


def _compatible_completion(spec: ModelSpec) -> Completion:
    base_url, api_key = _endpoint(spec)
    return openai_compatible_completion(spec.model_id, base_url, api_key)


def _compatible_strands(spec: ModelSpec) -> Any:
    from strands.models.openai import OpenAIModel

    base_url, api_key = _endpoint(spec)
    # The same MODEL_EXTRA_BODY applies here as on the completion route, so a model that needs different
    # fields works on both runtimes or on neither.
    params: dict[str, Any] = {"temperature": 0, "max_tokens": STRANDS_MAX_OUTPUT_TOKENS, **_extra_body()}
    # The SDK's own timeout stands unless MODEL_TIMEOUT_SECONDS is set.
    waits = {"timeout": request_timeout()} if os.environ.get("MODEL_TIMEOUT_SECONDS") else {}
    return OpenAIModel(client_args={"base_url": base_url, "api_key": api_key or "not-needed", **waits}, model_id=spec.model_id,
                       params={k: v for k, v in params.items() if v is not None})


def _litellm_completion(spec: ModelSpec) -> Completion:
    import litellm

    timeout = request_timeout()   # read once, here, so a bad setting stops the run before the first case

    def complete(prompt: str) -> str:
        response = litellm.completion(model=spec.model_id, messages=[{"role": "user", "content": prompt}], temperature=0,
                                      max_tokens=MAX_OUTPUT_TOKENS, timeout=timeout)
        return response.choices[0].message.content or ""

    return complete


def _litellm_strands(spec: ModelSpec) -> Any:
    from strands.models.litellm import LiteLLMModel

    return LiteLLMModel(model_id=spec.model_id, params={"temperature": 0, "max_tokens": STRANDS_MAX_OUTPUT_TOKENS})


register(Provider("anthropic", _anthropic_completion, _anthropic_strands, packages=("anthropic",), required_env=("ANTHROPIC_API_KEY",)))
register(Provider("bedrock", _bedrock_completion, _bedrock_strands, packages=("boto3",), any_env=("AWS_REGION", "AWS_DEFAULT_REGION"),
                  note="AWS credentials come from the usual chain (environment, profile or role) and are not checked here."))
register(Provider("openai", _compatible_completion, _compatible_strands, packages=("httpx",), strands_packages=("openai",), required_env=("OPENAI_API_KEY",)))
register(Provider("ollama", _compatible_completion, _compatible_strands, packages=("httpx",), strands_packages=("openai",),
                  note="Expects an Ollama server at OLLAMA_BASE_URL (default http://localhost:11434/v1); whether it is running is not checked here."))
register(Provider("compatible", _compatible_completion, _compatible_strands, packages=("httpx",), strands_packages=("openai",), required_env=("MODEL_BASE_URL",),
                  note="Any OpenAI-compatible endpoint. MODEL_API_KEY is sent as a bearer token when set."))
register(Provider("litellm", _litellm_completion, _litellm_strands, packages=("litellm",),
                  note="LiteLLM reads each provider's own key from the environment; that is not checked here."))

__all__ = ["Completion", "MeteredCompletion", "ModelNotReady", "ModelSpec", "Provider", "completion_for", "lazy_completion",
           "openai_compatible_completion", "providers", "readiness", "register", "spec_from_setting", "strands_model_for", "unchecked"]
