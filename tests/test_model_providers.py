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
    for bad in ("claude", "anthropic:", ":model", "nonesuch:model", ""):
        with pytest.raises(ValueError):
            ModelSpec.parse(bad)
    assert {"anthropic", "bedrock", "openai", "ollama", "compatible", "litellm"} <= set(mp.providers())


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
    monkeypatch.setenv("MODEL_EXTRA_BODY", "[1]")
    with pytest.raises(ValueError):
        mp.openai_compatible_completion("my-model", "http://gateway.test/v1", None, client=client)
    failing = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(429, json={"error": "slow down"})))
    monkeypatch.delenv("MODEL_EXTRA_BODY")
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
    stored = json.loads(next(p for p in tmp_path.iterdir() if "p:m" in p.read_text()).read_text())
    assert stored == {"model": "p:m", "prompt": "q", "reply": "ok"}

    def down(prompt):
        raise TimeoutError("no route")

    dead = MeteredCompletion(down, name="p:down", retries=2, sleep=waits.append)
    with pytest.raises(RuntimeError, match="p:down failed after 3 attempts: TimeoutError"):
        dead("q")
    assert dead.calls == 3 and not list(tmp_path.glob("*down*"))


# ---------------------------------------------------------------------------
# A provider plugged in the way a real one would be, answering from the prompt alone
# ---------------------------------------------------------------------------


def _question_in(text: str) -> str:
    return html.unescape(text.rsplit("</question>", 1)[0].rsplit("<question>", 1)[1]).strip()


@pytest.fixture
def scripted_provider():
    """`scripted:good` answers every question with its reference query,
    `scripted:sloppy` breaks a rule first and repairs it when told why, and
    `scripted:wrong` always reads the neighbouring table. All three see only
    what a real model would see: the prompt."""
    prompts: list[str] = []

    def sql_for(spec: ModelSpec, question: str) -> str:
        case = next(c for (persona, q), c in BY_QUESTION.items() if q == question)
        return qe.mistakes(case)["table"] if spec.model_id == "wrong" and case.expect == "rows" else case.reference_sql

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

    mp.register(Provider("scripted", completion, strands_model))
    yield prompts
    mp._PROVIDERS.pop("scripted")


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
    assert results[0].model_calls == 6 and len(list((tmp_path / "cache").iterdir())) == 12         # the repeat came from the cache
    page = qe.write_report(results, checks, simulated=simulated, directory=tmp_path).read_text()
    assert "Simulated models" not in page and "DuckDB standing in for Snowflake" in page and "scripted:good" in page
    stronger = {c.name: c for c in checks}["Stronger model scores higher"]
    assert "scripted stand-ins" not in stronger.detail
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
