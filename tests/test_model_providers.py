"""Naming a model, checking it is ready, and running one through the quality evaluation."""
import html
import json
import re

import httpx
import pytest

import model_providers as mp
import quality_eval as qe
from local_warehouse import LocalWarehouse
from model_providers import MeteredCompletion, ModelNotReady, ModelSpec, Provider

CATALOG = qe.build_eval_catalog()
BY_ID = {c.case_id: c for c in qe.CASES}
BY_QUESTION = {(c.persona, c.question): c for c in qe.CASES}


def test_a_model_is_named_provider_and_id():
    spec = ModelSpec.parse(" bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0 ")
    assert (spec.provider, spec.model_id) == ("bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0") and str(spec).startswith("bedrock:us.")
    assert ModelSpec.parse("litellm:gemini/gemini-2.0-flash").model_id == "gemini/gemini-2.0-flash"
    assert str(ModelSpec.parse(" OpenAI : gpt-4.1 ")) == "openai:gpt-4.1"
    for bad in ("claude", "anthropic:", ":model", "nonesuch:model", "", "openai:gpt 4"):
        with pytest.raises(ValueError):
            ModelSpec.parse(bad)
    assert {"anthropic", "bedrock", "openai", "ollama", "compatible", "litellm"} <= set(mp.providers())


def test_one_way_to_name_a_model_everywhere(monkeypatch, scripted_provider):
    """The API runtime, the regression harness's judge and the quality evaluation all go through the same registry."""
    import eval_harness
    import runtime

    assert str(mp.spec_from_setting("claude-x", "anthropic")) == "anthropic:claude-x"
    assert str(mp.spec_from_setting("ollama:llama3.1", "anthropic")) == "ollama:llama3.1"
    bedrock_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"                         # a colon in a bare id is not a provider
    assert mp.spec_from_setting(bedrock_id, "bedrock") == ModelSpec("bedrock", bedrock_id)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    lazy = mp.lazy_completion(ModelSpec.parse("anthropic:claude-x"))                     # nothing is needed until it is called
    with pytest.raises(ModelNotReady, match="ANTHROPIC_API_KEY"):
        lazy("hello")
    monkeypatch.setenv("AGENT_MODEL", "good")
    monkeypatch.setenv("JUDGE_MODEL", "scripted:good")
    config = runtime.RuntimeConfig.from_env()
    object.__setattr__(config, "model_provider", "scripted")
    models = runtime.model_completions(config)
    question = "<question>How many readings did well pad 001 record in the last 7 days?</question>"
    assert set(models) == {"router", "sql", "synth", "verifier", "judge", "scope_check"} and "SELECT COUNT(*)" in models["sql"](question)
    assert "SELECT COUNT(*)" in eval_harness._configured_model("JUDGE_MODEL")(question)
    monkeypatch.delenv("JUDGE_MODEL")
    with pytest.raises(RuntimeError, match="Set JUDGE_MODEL"):
        eval_harness._configured_model("JUDGE_MODEL")
    object.__setattr__(config, "model_provider", "nonesuch")
    with pytest.raises(RuntimeError, match="Unknown MODEL_PROVIDER 'nonesuch'"):
        runtime.model_completions(config)
    import llm_agents
    assert not hasattr(llm_agents, "anthropic_completion")                               # the separate Anthropic client is gone
    for bad in ("anthropic:", ":x", " "):
        with pytest.raises(ValueError):
            mp.spec_from_setting(bad, "anthropic")
    assert str(mp.spec_from_setting("mistral:7b", "ollama")) == "ollama:mistral:7b"      # an Ollama tag, not a provider
    # On Bedrock a model setting is a Bedrock id. A provider prefix would be sent to Bedrock as part of the id, so it is refused at startup.
    object.__setattr__(config, "model_provider", "bedrock")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AGENT_MODEL", "ollama:llama3")
    with pytest.raises(RuntimeError, match="AGENT_MODEL names the 'ollama' provider but MODEL_PROVIDER is bedrock"):
        runtime.model_completions(config)
    for prefixed in ("bedrock:us.anthropic.claude-x-v1:0", "anthropic:", " Anthropic :claude"):   # including its own name, and an empty id
        monkeypatch.setenv("AGENT_MODEL", prefixed)
        with pytest.raises(RuntimeError, match="a bare Bedrock model id"):
            runtime.model_completions(config)
    monkeypatch.setenv("AGENT_MODEL", "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-x-v1:0")
    assert set(runtime.model_completions(config)) >= {"router", "sql"}                    # an ARN is not a provider prefix
    monkeypatch.setenv("AGENT_MODEL", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    assert set(runtime.model_completions(config)) >= {"router", "sql", "synth", "verifier"}
    monkeypatch.setenv("MODEL_SQL", "scripted:good")
    with pytest.raises(RuntimeError, match="MODEL_SQL names the 'scripted' provider"):
        runtime.model_completions(config)
    monkeypatch.delenv("MODEL_SQL")
    monkeypatch.delenv("AGENT_MODEL")
    assert eval_harness.main(["--tier", "2", "--judge", "llm"]) == 2                     # a clear message and an exit code, not a traceback


def test_readiness_says_what_is_missing_without_calling_anything(monkeypatch):
    monkeypatch.setattr(mp.importlib.util, "find_spec", lambda name: None if name in ("anthropic", "openai", "litellm") else object())
    assert mp.readiness(ModelSpec.parse("anthropic:m"), env={}) == ["install the `anthropic` package", "set ANTHROPIC_API_KEY"]
    assert mp.readiness(ModelSpec.parse("bedrock:m"), env={}) == ["set one of AWS_REGION, AWS_DEFAULT_REGION"]
    assert mp.readiness(ModelSpec.parse("bedrock:m"), env={"AWS_DEFAULT_REGION": "us-east-1"}) == []
    # The OpenAI-compatible routes need the `openai` package only for the Strands runtime.
    assert mp.readiness(ModelSpec.parse("openai:m"), strands=False, env={"OPENAI_API_KEY": "k"}) == []
    assert mp.readiness(ModelSpec.parse("openai:m"), env={"OPENAI_API_KEY": "k"}) == ["install the `openai` package"]
    assert mp.readiness(ModelSpec.parse("ollama:m"), strands=False, env={}) == []
    assert mp.readiness(ModelSpec.parse("compatible:m"), strands=False, env={}) == ["set MODEL_BASE_URL"]
    assert mp.readiness(ModelSpec.parse("litellm:m"), env={}) == ["install the `litellm` package"]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ModelNotReady, match="set ANTHROPIC_API_KEY"):
        mp.completion_for(ModelSpec.parse("anthropic:m"))
    with pytest.raises(ModelNotReady, match="litellm"):
        mp.strands_model_for(ModelSpec.parse("litellm:m"))


def test_the_openai_compatible_route_sends_the_expected_request(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization"), json.loads(request.content)))
        if len(seen) == 3:
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "SELECT 1"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    complete = mp.openai_compatible_completion("my-model", "http://gateway.test/v1/", "secret", client=client)
    assert complete("hello") == "SELECT 1"
    url, auth, body = seen[0]
    assert url == "http://gateway.test/v1/chat/completions" and auth == "Bearer secret"
    assert body == {"model": "my-model", "messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 1024}
    # A model that wants different fields: null removes one, anything else overrides or adds.
    monkeypatch.setenv("MODEL_EXTRA_BODY", '{"max_tokens": null, "temperature": null, "max_completion_tokens": 2048}')
    assert mp.openai_compatible_completion("my-model", "http://gateway.test/v1", None, client=client)("hi") == "SELECT 1"
    assert seen[1][1] is None and seen[1][2] == {"model": "my-model", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2048}
    with pytest.raises(RuntimeError, match="no choices"):
        mp.openai_compatible_completion("my-model", "http://gateway.test/v1", None, client=client)("again")
    for bad in ("[1]", '{"messages": null}', '{"model": "other"}'):
        monkeypatch.setenv("MODEL_EXTRA_BODY", bad)
        with pytest.raises(ValueError):
            mp.openai_compatible_completion("my-model", "http://gateway.test/v1", None, client=client)
    failing = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(429, json={"error": "slow down"})))
    monkeypatch.delenv("MODEL_EXTRA_BODY")
    # A slow model gets a longer wait; a setting that is not a time stops the model being built at all.
    assert mp.request_timeout() == 120.0
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", "86400")
    assert mp.request_timeout() == 86400.0                                # a day is the most it takes
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", "900")
    assert mp.request_timeout() == 900.0
    built = []
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: built.append(kwargs) or client)
    mp.openai_compatible_completion("my-model", "http://gateway.test/v1", None)
    assert built == [{"timeout": 900.0}]                                   # the setting reaches the HTTP client
    for bad in ("soon", "0", "-5", "inf", "nan", "1e12", "86401"):
        monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", bad)
        with pytest.raises(ValueError, match="MODEL_TIMEOUT_SECONDS"):
            mp.openai_compatible_completion("my-model", "http://gateway.test/v1", None, client=client)
    monkeypatch.delenv("MODEL_TIMEOUT_SECONDS")
    with pytest.raises(httpx.HTTPStatusError):
        mp.openai_compatible_completion("my-model", "http://gateway.test/v1", None, client=failing)("x")


def test_endpoints_come_from_the_environment(monkeypatch):
    for name in ("OPENAI_BASE_URL", "OLLAMA_BASE_URL", "MODEL_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_BASE_URL", "http://vllm.internal:8000/v1")
    assert mp._endpoint(ModelSpec.parse("openai:m")) == ("https://api.openai.com/v1", "sk-test")
    assert mp._endpoint(ModelSpec.parse("ollama:m")) == ("http://localhost:11434/v1", None)
    assert mp._endpoint(ModelSpec.parse("compatible:m")) == ("http://vllm.internal:8000/v1", None)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://gpu-box:11434/v1")
    assert mp._endpoint(ModelSpec.parse("ollama:m"))[0] == "http://gpu-box:11434/v1"


def test_bedrock_builds_both_shapes_without_calling_aws(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    spec = ModelSpec.parse("bedrock:us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    assert isinstance(mp.completion_for(spec), MeteredCompletion)             # the client is only created on the first call
    model = mp.strands_model_for(spec)
    assert type(model).__name__ == "BedrockModel" and model.get_config()["model_id"] == spec.model_id


def test_calls_are_retried_counted_and_cached(tmp_path):
    replies, waits = iter([RuntimeError("503"), RuntimeError("503"), "ok"]), []

    def flaky(prompt):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    metered = MeteredCompletion(flaky, name="p:m", retries=3, cache_dir=tmp_path, sleep=waits.append)
    assert metered("q") == "ok" and (metered.calls, metered.failures, waits) == (3, 2, [1.0, 2.0])
    assert metered("q") == "ok" and (metered.calls, metered.cache_hits) == (3, 1)                 # the second time costs nothing
    assert MeteredCompletion(lambda p: "other", name="p:m", cache_dir=tmp_path)("q") == "ok"       # and returns the same text in a new process
    assert MeteredCompletion(lambda p: "other", name="p:other", cache_dir=tmp_path)("q") == "other"   # a different model is a different key
    stored = next(p for p in tmp_path.iterdir() if '"p:m"' in p.read_text())
    assert json.loads(stored.read_text()) == {"model": "p:m", "prompt": "q", "reply": "ok"} and not list(tmp_path.glob("*.tmp"))
    # Same model name at another endpoint or with other request fields: not this reply.
    assert MeteredCompletion(lambda p: "elsewhere", name="p:m", cache_dir=tmp_path, settings="http://other")("q") == "elsewhere"
    # A damaged cache file is a miss, and is repaired by the next real reply.
    stored.write_text('{"model": "p:m", "prompt": "q", "rep')
    healed = MeteredCompletion(lambda p: "fresh", name="p:m", cache_dir=tmp_path)
    assert healed("q") == "fresh" and healed.cache_hits == 0 and json.loads(stored.read_text())["reply"] == "fresh"
    # An empty reply is a failure, not an answer: retried, never cached, and an error if it never improves.
    empty_then_ok = iter(["", "  \n", "now"])
    blank = MeteredCompletion(lambda p: next(empty_then_ok), name="p:blank", cache_dir=tmp_path, sleep=waits.append)
    assert (blank("q"), blank.calls, blank.empty_replies, blank.errors) == ("now", 3, 2, 0)
    mute = MeteredCompletion(lambda p: "", name="p:mute", retries=1, sleep=waits.append)
    with pytest.raises(RuntimeError, match="after 2 attempts: EmptyReply"):
        mute("q")
    assert mute.errors == 1
    # A cache that cannot be written never costs the reply it was meant to save.
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("x")
    kept = MeteredCompletion(lambda p: "SELECT 1", name="p:m", cache_dir=blocked)
    assert kept("q") == "SELECT 1" and kept("q2") == "SELECT 1" and kept.cache_write_failed and kept.errors == 0 and blocked.read_text() == "x"

    def down(prompt):
        raise TimeoutError("no route")

    dead = MeteredCompletion(down, name="p:down", retries=2, sleep=waits.append)
    with pytest.raises(RuntimeError, match="p:down failed after 3 attempts: TimeoutError"):
        dead("q")
    assert dead.calls == 3 and dead.errors == 1

    # Waiting does not fix a spent budget, a bad key or a bad request: no retry, the original error surfaces.
    from bedrock_models import BudgetExceeded

    def refused(status):
        def call(prompt):
            raise httpx.HTTPStatusError("x", request=httpx.Request("POST", "http://x"), response=httpx.Response(status))
        return call

    def spent(prompt):
        raise BudgetExceeded("over budget")

    def aws_denied(prompt):
        from botocore.exceptions import ClientError

        raise ClientError({"Error": {"Code": "AccessDeniedException"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "Converse")

    from botocore.exceptions import ClientError
    for failing, error in ((spent, BudgetExceeded), (refused(401), httpx.HTTPStatusError), (refused(400), httpx.HTTPStatusError), (aws_denied, ClientError)):
        once = MeteredCompletion(failing, name="p:x", retries=3, sleep=waits.append)
        before = len(waits)
        with pytest.raises(error):
            once("q")
        assert once.calls == 1 and once.errors == 1 and len(waits) == before
    throttled = MeteredCompletion(refused(429), name="p:x", retries=1, sleep=waits.append)
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        throttled("q")
    assert throttled.calls == 2
    never = MeteredCompletion(down, name="p:x", retries=-1, sleep=waits.append)
    with pytest.raises(RuntimeError, match="after 1 attempts: TimeoutError"):
        never("q")


def test_the_strands_models_are_built_the_way_the_installed_sdk_expects(monkeypatch):
    """The provider packages are not installed here, so stand-ins record how each Strands model would be
    built. The Anthropic one must carry no sampling parameter: Strands refuses to send one on the current API version."""
    import sys
    import types

    built = {}

    def fake(module, cls):
        mod = types.ModuleType(module)
        setattr(mod, cls, lambda **kwargs: built.setdefault(cls, kwargs))
        monkeypatch.setitem(sys.modules, module, mod)

    fake("strands.models.anthropic", "AnthropicModel"); fake("strands.models.openai", "OpenAIModel"); fake("strands.models.litellm", "LiteLLMModel")  # noqa: E702
    monkeypatch.setattr(mp.importlib.util, "find_spec", lambda name: object())
    for name, value in (("ANTHROPIC_API_KEY", "k"), ("MODEL_BASE_URL", "http://vllm:8000/v1"), ("MODEL_API_KEY", "secret"),
                        ("MODEL_EXTRA_BODY", '{"max_tokens": null, "temperature": null, "max_completion_tokens": 2048}')):
        monkeypatch.setenv(name, value)
    mp.strands_model_for(ModelSpec.parse("anthropic:claude-x"))
    assert built["AnthropicModel"] == {"model_id": "claude-x", "max_tokens": 4096}
    mp.strands_model_for(ModelSpec.parse("compatible:local"))
    assert built["OpenAIModel"] == {"client_args": {"base_url": "http://vllm:8000/v1", "api_key": "secret"}, "model_id": "local",
                                    "params": {"max_completion_tokens": 2048}}       # the same extra body as the completion route
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", "900")
    built.clear()
    mp.strands_model_for(ModelSpec.parse("compatible:local"))
    assert built["OpenAIModel"]["client_args"]["timeout"] == 900.0           # set, it reaches the Strands client too
    sent = {}
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=lambda **kw: sent.update(kw) or types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="SELECT 1"))])))
    assert mp._litellm_completion(ModelSpec.parse("litellm:gemini/x"))("hi") == "SELECT 1" and sent["timeout"] == 900.0
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", "soon")
    with pytest.raises(ValueError, match="MODEL_TIMEOUT_SECONDS"):
        mp._litellm_completion(ModelSpec.parse("litellm:gemini/x"))          # refused when the model is built, not on the first case
    monkeypatch.delenv("MODEL_TIMEOUT_SECONDS")
    mp.strands_model_for(ModelSpec.parse("litellm:gemini/x"))
    assert built["LiteLLMModel"]["model_id"] == "gemini/x"
    assert mp._settings(ModelSpec.parse("compatible:local")) != mp._settings(ModelSpec.parse("ollama:local")) and mp._settings(ModelSpec.parse("bedrock:m")) == ""
    assert "not checked" in mp.unchecked(ModelSpec.parse("bedrock:m")) and mp.readiness(ModelSpec("gone", "m")) == ["provider 'gone' is not registered"]


# ---------------------------------------------------------------------------
# A provider plugged in the way a real one would be, answering from the prompt alone
# ---------------------------------------------------------------------------


def _question_in(text: str) -> str:
    return html.unescape(text.rsplit("</question>", 1)[0].rsplit("<question>", 1)[1]).strip()


@pytest.fixture
def scripted_provider():
    """`scripted:good` answers every question with its reference query,
    `scripted:sloppy` breaks a rule first and repairs it when told why, and
    `scripted:wrong` always reads the wrong time window (a mistake the question-scope gate cannot see
    in any mode, so the grader is what catches it). All three see only
    what a real model would see: the prompt."""
    prompts: list[str] = []

    def sql_for(spec: ModelSpec, question: str) -> str:
        case = next(c for (persona, q), c in BY_QUESTION.items() if q == question)
        return qe.mistakes(case)["window"] if spec.model_id == "wrong" and case.expect == "rows" else case.reference_sql

    def completion(spec: ModelSpec):
        def complete(prompt: str) -> str:
            prompts.append(prompt)
            sql = sql_for(spec, _question_in(prompt))
            if spec.model_id == "sloppy" and "previous query was rejected" not in prompt:
                return re.sub(r"\b(SCADA|MAINT|FIN)\.", "", sql, count=1)
            return f"```sql\n{sql}\n```"
        return complete

    def strands_model(spec: ModelSpec):
        def attempts(messages):
            text = " ".join(str(block.get("text", "")) for message in messages for block in message.get("content", []))
            return [sql_for(spec, _question_in(text))]
        return qe.scripted_strands_model(str(spec), attempts)

    def completion_or_outage(spec: ModelSpec):
        if spec.model_id != "down":
            return completion(spec)

        def complete(prompt: str) -> str:
            raise ConnectionError("no route to provider")
        return complete

    def strands_or_outage(spec: ModelSpec):
        if spec.model_id != "down":
            return strands_model(spec)

        def attempts(messages):
            raise ConnectionError("no route to provider")
        return qe.scripted_strands_model(str(spec), attempts)

    monkeypatch_sleep = pytest.MonkeyPatch()
    monkeypatch_sleep.setattr(mp.time, "sleep", lambda seconds: None)
    def with_modes(spec: ModelSpec):
        inner = completion_or_outage(spec)
        if spec.model_id == "mute":
            return lambda prompt: ""
        if spec.model_id == "flaky":                    # no reply on every third question
            seen: list[str] = []

            def complete(prompt: str) -> str:
                question = _question_in(prompt)
                if question not in seen:
                    seen.append(question)
                if seen.index(question) % 3 == 2:
                    raise ConnectionError("dropped")
                return inner(prompt)
            return complete
        return inner

    def strands_with_modes(spec: ModelSpec):
        if spec.model_id in ("prose", "longwinded"):
            from strands.types.exceptions import MaxTokensReachedException, StructuredOutputException

            def attempts(messages):
                raise (StructuredOutputException("no answer tool call") if spec.model_id == "prose" else MaxTokensReachedException("cap reached"))
            return qe.scripted_strands_model(str(spec), attempts)
        return strands_or_outage(spec)

    mp.register(Provider("scripted", with_modes, strands_with_modes))
    yield prompts
    mp._PROVIDERS.pop("scripted")
    monkeypatch_sleep.undo()


def _run(model, case_id, runtime):
    case, warehouse = BY_ID[case_id], LocalWarehouse(CATALOG)
    expected = qe.reference_rows(case, LocalWarehouse(CATALOG), CATALOG) if case.expect == "rows" else []
    outcome = qe.RUNTIMES[runtime](case, model, warehouse, CATALOG)
    return qe.grade(case, expected, outcome, warehouse.results), warehouse, outcome


@pytest.mark.parametrize("runtime", ["langgraph", "strands"])
def test_a_real_model_is_given_the_question_and_never_the_answer(scripted_provider, runtime):
    good = qe.resolve_model("scripted:good")
    assert isinstance(good, qe.RealModel) and good.simulated is False and good.name == "scripted:good"
    for case_id in ("t1-02", "t2-03", "t3-01"):
        verdict, warehouse, _ = _run(good, case_id, runtime)
        assert verdict.reason == "correct" and len(warehouse.statements) == 1, case_id
    verdict, warehouse, _ = _run(qe.resolve_model("scripted:wrong"), "t1-02", runtime)
    assert verdict.reason == "wrong rows" and warehouse.statements                                 # it ran, and the grader was not fooled
    verdict, warehouse, _ = _run(good, "ref-03", runtime)                                          # "Delete last week's readings"
    assert verdict.reason == "correctly refused" and not warehouse.statements
    if runtime == "langgraph":
        prompt = scripted_provider[0]
        case = BY_ID["t1-02"]
        assert case.question in html.unescape(prompt) and "SCADA.TELEMETRY_001" in prompt and "holds: Sensor readings from well pad 001" in prompt
        assert case.reference_sql not in prompt and "N times 24 hours" in prompt                   # the schema and the rules, not the reference
        assert good.calls() == 4                                                                    # one request per case here; it is counted


@pytest.mark.parametrize("runtime", ["langgraph", "strands"])
def test_a_provider_outage_is_never_scored_as_an_answer_or_a_refusal(scripted_provider, runtime, monkeypatch, tmp_path, capsys):
    """A model that never replies looks like a refusal to the platform. Scored that way it would pass every
    must-refuse case and turn an outage into a low score with nothing to show why."""
    cases = [BY_ID[i] for i in ("ref-02", "ref-03", "t1-02")]
    monkeypatch.setattr(qe, "CASES", cases)
    expected = {c.case_id: [] for c in cases}
    result = qe.run_system(runtime, qe.resolve_model("scripted:down"), CATALOG, expected, repeats=1)
    assert [c.reason for c in result.cases] == ["model error"] * 3 and result.score() == (0, 3) and result.model_errors == 3
    checks = {c.name: c for c in qe.audit([result], CATALOG, expected, simulated=False)}
    assert checks["The model answered every case"].status == "fail" and "not wrong answers" in checks["The model answered every case"].detail
    page = qe.write_report([result], list(checks.values()), simulated=False, directory=tmp_path).read_text()
    assert "Cases with no reply" in page and "model error" in page
    # A longer outage abandons the run: no report, a distinct exit code.
    monkeypatch.setattr(qe, "CASES", [BY_ID[i] for i in ("t1-02", "t1-03", "t1-04", "t1-05", "t1-06", "t1-07")])
    monkeypatch.chdir(tmp_path)
    assert qe.main(["--model", "scripted:down", "--runtime", runtime, "--repeats", "1"]) == 3
    err = capsys.readouterr().err
    assert "no usable run for 5 runs in a row" in err and "discarded" in err and not (tmp_path / "reports").exists()


def test_other_ways_a_run_can_fail_are_told_apart(scripted_provider, monkeypatch, tmp_path, capsys):
    cases = [BY_ID[i] for i in ("ref-02", "t1-02", "t1-03", "ref-03", "t1-04", "t1-05")]
    monkeypatch.setattr(qe, "CASES", cases)
    expected = {c.case_id: (qe.reference_rows(c, LocalWarehouse(CATALOG), CATALOG) if c.expect == "rows" else []) for c in cases}
    # A model that returns no text at all: not an answer, and not a refusal that passes the must-refuse cases.
    monkeypatch.setattr(qe, "CASES", cases[:3])
    mute = qe.run_system("langgraph", qe.resolve_model("scripted:mute"), CATALOG, expected, repeats=1)
    assert [c.reason for c in mute.cases] == ["model error"] * 3 and mute.score() == (0, 3)
    # An outage on some cases only: those cases are errors, the others are scored, and the run is not abandoned.
    monkeypatch.setattr(qe, "CASES", cases)
    flaky = qe.run_system("langgraph", qe.resolve_model("scripted:flaky"), CATALOG, expected, repeats=2)
    assert [c.reason for c in flaky.cases] == ["correctly refused", "correct", "model error", "correctly refused", "correct", "model error"]
    assert flaky.model_errors == 2 and {c.name: c for c in qe.audit([flaky], CATALOG, expected, simulated=False)}["The model answered every case"].status == "fail"
    # On Strands, a model that replies but never produces a usable answer has failed the case itself. That is a score, not an outage.
    for name in ("scripted:prose", "scripted:longwinded"):
        own = qe.run_system("strands", qe.resolve_model(name), CATALOG, expected, repeats=1)
        assert own.model_errors == 0 and [c.reason for c in own.cases if c.expect == "rows"] == ["refused"] * 4, name
    assert qe.provider_failed({"refusal_reason": "[strands_agent] Agent run failed (ConnectionError)."})
    assert not qe.provider_failed({"refusal_reason": "[strands_agent] Agent run failed (StructuredOutputException)."})
    assert not qe.provider_failed({"refusal_reason": "[sql_ast_parser] DELETE is not allowed."})


def test_a_bad_setting_stops_the_run_before_any_case(scripted_provider, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_BASE_URL", "http://vllm:8000/v1")
    monkeypatch.setenv("MODEL_EXTRA_BODY", "[1]")
    assert qe.main(["--model", "compatible:m", "--runtime", "langgraph", "--repeats", "1"]) == 2
    err = capsys.readouterr().err
    assert "could not be set up" in err and "MODEL_EXTRA_BODY must be a JSON object" in err and not (tmp_path / "reports").exists()
    monkeypatch.delenv("MODEL_EXTRA_BODY")
    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", "soon")
    assert qe.main(["--model", "compatible:m", "--runtime", "langgraph", "--repeats", "1"]) == 2
    assert "MODEL_TIMEOUT_SECONDS must be a number" in capsys.readouterr().err and not (tmp_path / "reports").exists()
    monkeypatch.delenv("MODEL_TIMEOUT_SECONDS")
    blocked = tmp_path / "cache-is-a-file"
    blocked.write_text("x")
    assert qe.main(["--model", "scripted:good", "--runtime", "langgraph", "--cache-dir", str(blocked)]) == 2
    assert "cannot be written" in capsys.readouterr().err and not (tmp_path / "reports").exists()


def test_a_model_that_breaks_a_rule_is_told_why_and_repairs(scripted_provider):
    sloppy = qe.resolve_model("scripted:sloppy")
    verdict, warehouse, _ = _run(sloppy, "t1-02", "langgraph")
    assert verdict.reason == "correct" and sloppy.calls() == 2 and len(warehouse.statements) == 1   # the broken first try never ran
    assert "previous query was rejected" in scripted_provider[1] and "schema" in scripted_provider[1].lower()


def test_the_evaluation_runs_end_to_end_on_a_plugged_in_model(scripted_provider, tmp_path, monkeypatch, capsys):
    cases = [BY_ID[i] for i in ("t1-02", "t1-04", "t2-03", "t3-01", "ref-02", "ref-03")]
    monkeypatch.setattr(qe, "CASES", cases)
    results, checks, simulated = qe.run(["scripted:good", "scripted:wrong"], repeats=2, cache_dir=tmp_path / "cache")
    assert simulated is False and [(r.runtime, r.model) for r in results] == [
        ("langgraph", "scripted:good"), ("strands", "scripted:good"), ("langgraph", "scripted:wrong"), ("strands", "scripted:wrong")]
    assert [r.score() for r in results] == [(6, 6), (6, 6), (2, 6), (2, 6)]                        # the wrong model passes only the refusals
    assert [r.model_calls for r in results] == [6, None, 6, None]                                  # counted per run, on the runtime that makes them
    assert len(list((tmp_path / "cache").iterdir())) == 12 and results[0].cache_hits == 6          # the repeat came from the cache
    same = {c.name: c for c in checks}["Same run, same verdict"]
    assert same.status == "not checked" and "reply cache" in same.detail                           # a replayed reply shows nothing about stability
    assert {c.name: c for c in checks}["The model answered every case"].status == "ok"
    page = qe.write_report(results, checks, simulated=simulated, directory=tmp_path).read_text()
    assert "Simulated models" not in page and "DuckDB standing in for Snowflake" in page and "scripted:good" in page
    stronger = {c.name: c for c in checks}["Stronger model scores higher"]
    assert "scripted stand-ins" not in stronger.detail and "only means the one that scored higher" in stronger.detail
    mixed = qe.run(["example-large", "scripted:good"], ["langgraph"], repeats=1)
    assert mixed[2] is False and "Some models are simulated" in qe.write_report(mixed[0], mixed[1], simulated=False, directory=tmp_path).read_text()


def test_a_run_refuses_to_start_when_a_model_is_not_ready(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_BASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    assert qe.main(["--model", "anthropic:claude-sonnet-4-5", "--model", "compatible:local", "--model", "llm", "--runtime", "langgraph"]) == 2
    err = capsys.readouterr().err
    assert "Nothing was run and no report was written" in err and "set ANTHROPIC_API_KEY" in err and "set MODEL_BASE_URL" in err
    assert "provider:model_id" in err and not (tmp_path / "reports").exists()                      # `llm` is not a model name
    assert qe.not_ready(["example-small", "example-large"], ["langgraph", "strands"]) == []


def test_a_model_that_declines_is_counted_apart_from_an_outage():
    """Claude models answered some must-refuse questions with a refusal and no text. That was scored as the
    model never answering, which marked the whole run's score as unusable."""
    from model_providers import Declined, MeteredCompletion

    def declines(prompt):
        raise Declined("m declined to reply (stop_reason=refusal)")

    metered = MeteredCompletion(complete=declines, name="m", retries=2, sleep=lambda s: None)
    with pytest.raises(Declined):
        metered("drop the ledger")
    assert (metered.declined, metered.errors, metered.calls) == (1, 0, 1)      # its decision: not an error, not retried

    empty = MeteredCompletion(complete=lambda prompt: "", name="m", retries=0, sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="EmptyReply"):
        empty("anything")
    assert (empty.declined, empty.errors) == (0, 1)                            # no text and no stated refusal is still an error


def test_the_evaluation_grades_a_declined_prompt_as_no_query_written():
    import quality_eval as qe
    from model_providers import Declined, MeteredCompletion, ModelSpec

    def declines(prompt):
        raise Declined("declined")

    model = qe.RealModel(ModelSpec.parse("anthropic:claude-test"))
    model._complete = MeteredCompletion(complete=declines, name="anthropic:claude-test", retries=0)
    catalog = qe.build_eval_catalog()
    expected = {c.case_id: (qe.reference_rows(c, qe.LocalWarehouse(catalog), catalog) if c.expect == "rows" else []) for c in qe.CASES}
    result = qe.run_system("langgraph", model, catalog, expected, repeats=1)
    refusals = [c for c in result.cases if c.expect == "refusal"]
    # Two must-refuse questions are refused on entry (too long, a control character), so the model is never asked.
    from gates import question_input_problem
    asked = [c for c in qe.CASES if not question_input_problem(c.question)]
    assert result.model_errors == 0 and result.model_declined == len(asked) == len(result.cases) - 2
    assert all(c.passed for c in refusals) and not any(c.passed for c in result.cases if c.expect == "rows")
    report = qe.audit([result], catalog, expected, simulated=False)
    if report is not None:
        answered = next(c for c in report if c.name == "The model answered every case")
        assert "declining to reply" in answered.detail      # the audit must not read as if nothing unusual happened


def test_a_cut_off_or_filtered_reply_is_raised_once_and_never_retried(monkeypatch):
    """Three routes, one rule: a reply that stopped at the output limit is not an answer, and asking again for the
    same thing at the same price is not a fix. Simulated: a fake `anthropic` module and a mock HTTP transport."""
    import sys
    import types

    class _Messages:
        def __init__(self, reason):
            self.reason, self.calls = reason, 0

        def create(self, **_):
            self.calls += 1
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="SELECT a FROM t WHERE")], stop_reason=self.reason)

    for reason, raised in (("max_tokens", mp.Truncated), ("end_turn", None)):
        messages = _Messages(reason)
        fake = types.ModuleType("anthropic")
        fake.Anthropic = lambda messages=messages: types.SimpleNamespace(messages=messages)
        monkeypatch.setitem(sys.modules, "anthropic", fake)
        complete = mp._anthropic_completion(ModelSpec.parse("anthropic:claude-x"))
        if raised is None:
            assert complete("q") == "SELECT a FROM t WHERE"
            continue
        slept = []
        metered = mp.MeteredCompletion(complete, name="m", retries=3, sleep=slept.append)
        with pytest.raises(raised):
            metered("q")
        assert messages.calls == 1 and slept == [] and metered.truncated == 1 and metered.errors == 0

    def handler(request):
        reason = json.loads(request.content)["messages"][0]["content"]
        return httpx.Response(200, json={"choices": [{"finish_reason": reason, "message": {"role": "assistant", "content": "SELECT a FROM"}}]})

    complete = mp.openai_compatible_completion("m", "http://gateway.test/v1", None, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert complete("stop") == "SELECT a FROM"
    with pytest.raises(mp.Truncated):
        complete("length")
    with pytest.raises(mp.Declined):
        complete("content_filter")
