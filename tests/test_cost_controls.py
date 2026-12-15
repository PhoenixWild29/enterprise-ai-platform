"""Team budgets, model fallback and live tracing. Simulated: scripted models, an in-memory span exporter, the
development identity provider. No real spend or outage has been measured with any of this."""
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import mcp_server
import telemetry
from auth import IDP
from bedrock_models import BudgetExceeded, request_budget
from cost_controls import FallbackStats, TeamBudgetExceeded, TeamBudgets, with_fallback
from graph import AgentDeps
from model_providers import Declined, EmptyReply, ModelNotReady, Truncated


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


def exporter_and_provider():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider


# -- team budgets ---------------------------------------------------------------------------------------------------

def test_a_team_is_refused_once_its_allowance_is_spent_and_other_teams_are_untouched():
    clock = Clock()
    budgets = TeamBudgets({"OPS_ANALYST": 1000, "*": 300}, clock)
    budgets.check("OPS_ANALYST")
    budgets.spend("OPS_ANALYST", {"total_tokens": 999, "estimated_cost_usd": 0.02, "model_calls": 3})
    budgets.check("OPS_ANALYST")                                # under: one more request may start
    budgets.spend("OPS_ANALYST", {"total_tokens": 400, "estimated_cost_usd": 0.01, "model_calls": 1})
    with pytest.raises(TeamBudgetExceeded):
        budgets.check("OPS_ANALYST")
    budgets.check("FIN_ANALYST")                                # another team has its own count
    budgets.spend("FIN_ANALYST", {"total_tokens": 300, "estimated_cost_usd": None, "model_calls": 1})
    with pytest.raises(TeamBudgetExceeded):
        budgets.check("FIN_ANALYST")                            # the "*" allowance, at exactly the limit
    report = {row["team"]: row for row in budgets.report()}
    assert report["OPS_ANALYST"] == {"team": "OPS_ANALYST", "requests_today": 2, "tokens_today": 1399, "token_allowance": 1000, "estimated_cost_usd_today": 0.03}
    assert report["FIN_ANALYST"]["estimated_cost_usd_today"] is None      # an unpriced model: no number is better than a wrong one
    clock.now -= 90000
    with pytest.raises(TeamBudgetExceeded):
        budgets.check("OPS_ANALYST")                            # a clock stepping back resets nothing
    clock.now += 90000 + 86400
    budgets.check("OPS_ANALYST")
    unlimited = TeamBudgets({"OPS_ANALYST": 5}, clock)
    unlimited.spend("OTHER", {"total_tokens": 10**9})
    unlimited.check("OTHER")                                    # no allowance named and no "*": counted, not limited
    assert unlimited.report()[0]["token_allowance"] is None


@pytest.mark.parametrize("raw", ['{"OPS": 5}', '{"*": 5, "OPS": -1}', '{"OPS": 1.5}', '{"OPS": true}', '{"": 5}', '[1]', '{"OPS": "many"}', "{not json"])
def test_malformed_team_budgets_stop_the_service_from_starting(raw, monkeypatch):
    monkeypatch.setenv("TEAM_TOKEN_BUDGETS_JSON", raw)
    with pytest.raises(ValueError):
        TeamBudgets.from_env()


def test_the_api_refuses_a_team_over_its_allowance_before_any_model_is_called_and_charges_every_run(monkeypatch):
    import main

    budgets = TeamBudgets({"OPS_ANALYST": 50, "*": 10**9})
    monkeypatch.setattr(main, "TEAM_BUDGETS", budgets)
    client = TestClient(main.app)
    dana = IDP.issue_user_token("dana.ops@contoso.com", "oid-budget-dana", ["Lakehouse.Operator"])
    fay = IDP.issue_user_token("fay.fin@contoso.com", "oid-budget-fay", ["Lakehouse.Finance"])
    admin = IDP.issue_user_token("ada.admin@contoso.com", "oid-budget-ada", ["Lakehouse.Admin"])
    body = {"query": "What is the bearing temperature alarm limit for the centrifugal pumps?"}
    first = client.post("/v1/query", json=body, headers={"Authorization": f"Bearer {dana}"})
    assert first.status_code == 200
    assert budgets.report()[0]["requests_today"] == 1            # counted even though the simulated agents use no tokens
    budgets.spend("OPS_ANALYST", {"total_tokens": 50})
    calls = []
    monkeypatch.setattr(main.GRAPH, "invoke", lambda *a, **k: calls.append(1))
    refused = client.post("/v1/query", json=body, headers={"Authorization": f"Bearer {dana}"})
    assert refused.status_code == 429 and "allowance" in refused.json()["detail"] and calls == []
    monkeypatch.undo()
    monkeypatch.setattr(main, "TEAM_BUDGETS", budgets)
    assert client.post("/v1/query", json=body, headers={"Authorization": f"Bearer {fay}"}).status_code == 200      # another team
    usage = client.get("/v1/usage", headers={"Authorization": f"Bearer {admin}"}).json()
    assert {row["team"] for row in usage["teams"]} >= {"OPS_ANALYST", "FIN_ANALYST"} and set(usage["fallbacks"]) == {"primary_ok", "fell_back", "both_failed", "reasons"}
    assert client.get("/v1/usage", headers={"Authorization": f"Bearer {dana}"}).status_code == 403


# -- fallback -------------------------------------------------------------------------------------------------------

def _status_error(code):
    return httpx.HTTPStatusError("x", request=httpx.Request("POST", "http://m"), response=httpx.Response(code))


def _boto_error(code, status):
    from botocore.exceptions import ClientError
    return ClientError({"Error": {"Code": code, "Message": "arn:aws:bedrock:us-east-1:123456789012:secret"}, "ResponseMetadata": {"HTTPStatusCode": status}}, "Converse")


@pytest.mark.parametrize("error, falls_back", [
    (_status_error(429), True), (_status_error(503), True), (_status_error(500), True), (_status_error(408), True),
    (_boto_error("ThrottlingException", 429), True), (_boto_error("ModelNotReadyException", 429), True),
    (_boto_error("ServiceUnavailableException", 503), True), (httpx.ConnectError("down"), True), (TimeoutError(), True),
    (EmptyReply("nothing"), True),
    (Declined("refused"), False),                       # a refusal is not shopped to another model
    (Truncated("cut off"), False),
    (BudgetExceeded("spent"), False),
    (_status_error(400), False), (_status_error(401), False), (_status_error(403), False),
    (_boto_error("ValidationException", 400), False), (_boto_error("AccessDeniedException", 403), False),
    # Not on the list of passing failures: a bug or a misconfigured primary must not hide behind the second model.
    (TypeError("bug"), False), (KeyError("bug"), False), (AssertionError("bug"), False), (ValueError("bug"), False),
    (ModelNotReady("no key"), False), (RuntimeError("anything else"), False), (type("SubBudget", (BudgetExceeded,), {})("spent"), False),
])
def test_the_second_model_is_used_only_for_failures_another_model_does_not_share(error, falls_back):
    calls, noted, stats = [], [], FallbackStats()

    def primary(prompt):
        calls.append("primary")
        raise error

    def second(prompt):
        calls.append("second")
        return "from the fallback"

    complete = with_fallback(primary, second, stats, noted.append)
    if falls_back:
        assert complete("q") == "from the fallback" and calls == ["primary", "second"]
        assert (stats.primary_ok, stats.fell_back, stats.both_failed) == (0, 1, 0)
        assert noted == [type(error).__name__] and stats.report()["reasons"] == {type(error).__name__: 1}
        assert "123456789012" not in str(stats.reasons) + str(noted)          # the kind of failure, never its text
    else:
        with pytest.raises(type(error)):
            complete("q")
        assert calls == ["primary"] and noted == [] and (stats.fell_back, stats.both_failed) == (0, 0)


def test_a_working_primary_never_touches_the_fallback_and_a_double_failure_is_the_fallbacks_error():
    stats = FallbackStats()
    never = lambda prompt: (_ for _ in ()).throw(AssertionError("the fallback must not be called"))   # noqa: E731
    assert with_fallback(lambda p: "ok", never, stats)("q") == "ok" and stats.primary_ok == 1

    def down(prompt):
        raise _status_error(503)

    def refuses(prompt):
        raise Declined("no")

    with pytest.raises(Declined):
        with_fallback(down, refuses, stats)("q")
    assert stats.both_failed == 1 and stats.fell_back == 0

    # A retry wrapper reports "failed after N attempts": the real cause decides, and is what gets recorded.
    def wrapped(prompt):
        try:
            raise _status_error(503)
        except httpx.HTTPStatusError as cause:
            raise RuntimeError("m failed after 2 attempts: HTTPStatusError") from cause

    def wrapped_bug(prompt):
        try:
            raise TypeError("bug")
        except TypeError as cause:
            raise RuntimeError("m failed after 2 attempts: TypeError") from cause

    later = FallbackStats()
    assert with_fallback(wrapped, lambda p: "second", later)("q") == "second" and later.report()["reasons"] == {"HTTPStatusError": 1}
    with pytest.raises(RuntimeError):
        with_fallback(wrapped_bug, never, later)("q")


ROLES = ("router", "sql", "synth", "verifier", "judge")


@pytest.fixture
def outage(monkeypatch):
    """A service whose every primary model is unreachable, with a working fallback of the same provider."""
    import runtime

    seen = []

    def first(prompt):
        seen.append("first")
        raise _status_error(503)

    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("AGENT_MODEL", "main-model")
    monkeypatch.setenv("FALLBACK_MODEL", "backup-model")
    monkeypatch.setattr(runtime, "_primary_completions", lambda config: {role: first for role in ROLES})
    monkeypatch.setattr("model_providers.readiness", lambda spec, **_: [])
    monkeypatch.setattr("model_providers.lazy_completion", lambda spec: (lambda prompt: seen.append(str(spec)) or "backup says hi"))
    return runtime, seen


def test_the_roles_that_write_fall_back_and_the_roles_that_judge_never_do(outage):
    runtime, seen = outage
    by_role = runtime.model_completions(runtime.RuntimeConfig.from_env())
    assert set(by_role) == set(ROLES) | {"scope_check"}
    for role in ("router", "sql", "synth"):
        seen.clear()
        assert by_role[role]("q") == "backup says hi" and seen == ["first", "ollama:backup-model"], role
    for role in ("verifier", "judge", "scope_check"):
        seen.clear()
        with pytest.raises(httpx.HTTPStatusError):
            by_role[role]("q")
        assert seen == ["first"], role


def test_the_question_scope_check_is_given_the_model_without_the_fallback(outage, monkeypatch):
    """With the primary down, the check has to refuse. Answered by the fallback it would have passed this."""
    runtime, _ = outage
    from gates import DEFAULT_CATALOG
    from schemas import GateStatus

    monkeypatch.setenv("AGENT_BACKEND", "llm")
    monkeypatch.setattr("model_providers.lazy_completion", lambda spec: (lambda prompt: '{"change": false, "held": true}'))
    deps = runtime.build_agent_deps(runtime.RuntimeConfig.from_env())
    assert deps.scope_verifier is not None
    verdict = deps.scope_verifier("Please delete every reading from pump 7", list(DEFAULT_CATALOG.tables.values())[:3])
    assert verdict.status is GateStatus.REFUSED


def test_the_fallback_must_be_a_ready_model_of_the_same_provider(outage, monkeypatch):
    runtime, _ = outage
    config = runtime.RuntimeConfig.from_env()
    for bad in ("openai:gpt-backup", "bedrock:some.model", "two words", "ollama:"):
        monkeypatch.setenv("FALLBACK_MODEL", bad)
        with pytest.raises(RuntimeError):
            runtime.model_completions(config)
    monkeypatch.setenv("FALLBACK_MODEL", "ollama:backup-model")          # naming the same provider is fine
    assert runtime.model_completions(config)["sql"]("q") == "backup says hi"
    monkeypatch.setattr("model_providers.readiness", lambda spec, **_: ["OLLAMA_HOST is not set"])
    with pytest.raises(RuntimeError, match="OLLAMA_HOST"):
        runtime.model_completions(config)                                 # found at start-up, not at the first outage
    monkeypatch.delenv("FALLBACK_MODEL")
    with pytest.raises(httpx.HTTPStatusError):
        runtime.model_completions(config)["sql"]("q")                     # no fallback configured: the failure stands


def test_a_bedrock_fallback_is_metered_and_held_to_the_request_budget(monkeypatch):
    import boto3
    from botocore.stub import Stubber

    import bedrock_models
    import runtime

    client = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")
    monkeypatch.setattr(bedrock_models, "bedrock_client", lambda *a, **k: client)
    monkeypatch.setenv("MODEL_PROVIDER", "bedrock")
    monkeypatch.setenv("FALLBACK_MODEL", "backup.model-v1:0")

    def down(prompt):
        raise _status_error(503)

    monkeypatch.setattr(runtime, "_primary_completions", lambda config: {role: down for role in ROLES})
    by_role = runtime.model_completions(runtime.RuntimeConfig.from_env())
    reply = {"output": {"message": {"role": "assistant", "content": [{"text": "SELECT 1"}]}}, "stopReason": "end_turn",
             "usage": {"inputTokens": 70, "outputTokens": 30, "totalTokens": 100}, "metrics": {"latencyMs": 5}}
    with Stubber(client) as stub:
        stub.add_response("converse", reply)
        with request_budget(100) as budget:
            assert by_role["sql"]("q") == "SELECT 1"
            assert budget.total_tokens == 100                    # the fallback's tokens are counted
            with pytest.raises(BudgetExceeded):
                by_role["sql"]("q")                              # and a spent budget stops the fallback too


# -- live tracing ---------------------------------------------------------------------------------------------------

def test_a_model_call_leaves_a_span_with_the_model_the_role_the_tokens_and_how_it_ended():
    exporter, provider = exporter_and_provider()

    def metered(prompt):
        from bedrock_models import current_budget
        current_budget().add(120, 30, 0.001)
        return "SELECT 1"

    with request_budget():
        assert telemetry.traced_completion(metered, "bedrock:model-a", "sql", lambda: provider)("the secret question") == "SELECT 1"

    def fails(prompt):
        raise RuntimeError("the secret question could not be answered")

    with pytest.raises(RuntimeError):
        telemetry.traced_completion(fails, "bedrock:model-a", "router", lambda: provider)("the secret question")
    ok, bad = exporter.get_finished_spans()
    assert ok.name == "gen_ai.chat" and dict(ok.attributes) == {"gen_ai.operation.name": "chat", "gen_ai.request.model": "bedrock:model-a",
                                                                 "platform.agent_role": "sql", "gen_ai.usage.input_tokens": 120, "gen_ai.usage.output_tokens": 30}
    assert bad.attributes["error.type"] == "RuntimeError" and bad.status.status_code.name == "ERROR"
    assert ok.end_time >= ok.start_time
    everything = " ".join(str(dict(s.attributes)) + str(s.status.description) + str([dict(e.attributes) for e in s.events]) for s in (ok, bad))
    assert "secret question" not in everything and "SELECT 1" not in everything
    # With tracing off the wrapper is the function itself, and a broken exporter cannot fail a request.
    assert telemetry.traced_completion(lambda p: "plain", "m", "sql", lambda: None)("q") == "plain"


def test_a_fallback_is_marked_on_the_model_calls_own_span_as_the_service_wires_it(outage, monkeypatch):
    runtime, _ = outage
    exporter, provider = exporter_and_provider()
    monkeypatch.setattr(telemetry, "default_provider", lambda: provider)
    by_role = runtime.model_completions(runtime.RuntimeConfig.from_env())
    assert by_role["sql"]("q") == "backup says hi"
    with pytest.raises(httpx.HTTPStatusError):
        by_role["verifier"]("q")
    sql, verifier = exporter.get_finished_spans()
    assert sql.name == "gen_ai.chat" and sql.attributes["platform.agent_role"] == "sql" and sql.attributes["gen_ai.request.model"] == "ollama:main-model"
    assert sql.attributes["platform.model_fallback"] is True
    assert [(e.name, dict(e.attributes)) for e in sql.events] == [("platform.model_fallback", {"error.type": "HTTPStatusError"})]
    assert sql.status.status_code.name != "ERROR"
    assert verifier.attributes["platform.agent_role"] == "verifier" and verifier.attributes["error.type"] == "HTTPStatusError" and not verifier.events


def test_tracing_that_breaks_never_fails_the_call_it_describes():
    def broken_provider():
        raise RuntimeError("collector misconfigured")

    class BadTracerProvider:
        def get_tracer(self, name):
            raise RuntimeError("no tracer")

    assert telemetry.traced_completion(lambda p: "fine", "m", "sql", broken_provider)("q") == "fine"
    assert telemetry.traced_completion(lambda p: "fine", "m", "sql", lambda: BadTracerProvider())("q") == "fine"
    with telemetry.tool_span("run_sql", "acme", BadTracerProvider()) as span:
        span.finish("ok", 1, [])
    # An exception class can be given any name: only a plain identifier is exported.
    exporter, provider = exporter_and_provider()
    Odd = type("dana.ops@contoso.com asked: DROP TABLE x", (RuntimeError,), {})

    def fails(prompt):
        raise Odd("boom")

    with pytest.raises(RuntimeError):
        telemetry.traced_completion(fails, "m", "sql", lambda: provider)("q")
    assert exporter.get_finished_spans()[0].attributes["error.type"] == "Error"


def test_a_tool_that_raises_leaves_a_span_with_the_kind_of_error_and_none_of_its_text():
    exporter, provider = exporter_and_provider()
    with pytest.raises(RuntimeError):
        with telemetry.tool_span("run_sql", "acme", provider):
            raise RuntimeError("SELECT secret FROM dana.ops@contoso.com failed: password hunter2")
    (span,) = exporter.get_finished_spans()
    assert span.attributes["platform.outcome"] == "error" and span.attributes["error.type"] == "RuntimeError" and not span.events
    assert "hunter2" not in str(dict(span.attributes)) + str(span.status.description)


def test_the_request_trace_carries_the_team_and_the_measured_time():
    from graph import build_graph, run_query
    from quality_eval import context_for

    exporter, provider = exporter_and_provider()
    out = run_query("What is the bearing temperature alarm limit for the centrifugal pumps?", context_for("dana"), build_graph(AgentDeps()))
    telemetry.export_run(out, provider, team="OPS_ANALYST", duration_ms=1234.56)
    root = [s for s in exporter.get_finished_spans() if s.name == "platform.request"][0]
    assert root.attributes["platform.team"] == "OPS_ANALYST" and root.attributes["platform.duration_ms"] == 1234.6
    assert "dana" not in str(dict(root.attributes)).lower()


def test_every_mcp_tool_call_leaves_a_live_span_with_the_partner_and_never_the_request(monkeypatch):
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
    from schemas import DataDomain
    from tenancy import Partner, PartnerLimits, PartnerRegistry, Tenancy

    exporter, provider = exporter_and_provider()
    monkeypatch.setattr(mcp_server, "default_provider", lambda: provider)
    acme = Partner("acme", frozenset({"oid-span-dana"}), frozenset({"run_sql"}), frozenset({DataDomain.SCADA}), calls_per_minute=2)
    verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    server = mcp_server.build_server(AgentDeps(), verifier, Tenancy(PartnerRegistry([acme]), PartnerLimits(Clock()), lambda r: None))
    sql = "SELECT t.sensor_id, t.value FROM SCADA.TELEMETRY_001 AS t WHERE t.reading_ts >= DATEADD(day, -7, CURRENT_TIMESTAMP()) LIMIT 5"

    def call(tool, **args):
        async def run():
            access = await verifier.verify_token(IDP.issue_user_token("dana.ops@contoso.com", "oid-span-dana", ["Lakehouse.Operator"]))
            reset = auth_context_var.set(AuthenticatedUser(access))
            try:
                return await server.call_tool(tool, args)
            finally:
                auth_context_var.reset(reset)
        return asyncio.run(run())

    call("run_sql", sql=sql)
    call("run_sql", sql="DROP TABLE SCADA.TELEMETRY_001")
    call("run_sql", sql=sql)                                   # over the limit of two a minute
    call("find_tables", question="pumps")                      # not granted
    tools = [s for s in exporter.get_finished_spans() if s.name == "mcp.tool"]
    assert [(s.attributes["platform.partner"], s.attributes["platform.tool"], s.attributes["platform.outcome"]) for s in tools] == [
        ("acme", "run_sql", "ok"), ("acme", "run_sql", "refused"), ("acme", "run_sql", "not_admitted"), ("acme", "find_tables", "not_admitted")]
    assert tools[0].attributes["platform.rows"] >= 1 and tools[0].status.status_code.name != "ERROR" and tools[1].status.status_code.name == "ERROR"
    children = [s for s in exporter.get_finished_spans() if s.parent is not None and s.parent.span_id == tools[0].context.span_id]
    assert children, "the gates a call passed through are child spans of the call"
    everything = " ".join(str(dict(s.attributes)) for s in exporter.get_finished_spans())
    assert "dana" not in everything.lower() and "DROP" not in everything and "oid-span" not in everything
    # A server for one organisation is traced the same way, as "internal".
    exporter.clear()
    plain_verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    plain = mcp_server.build_server(AgentDeps(), plain_verifier)
    verifier, server = plain_verifier, plain
    call("run_sql", sql=sql)
    assert [s.attributes["platform.partner"] for s in exporter.get_finished_spans() if s.name == "mcp.tool"] == ["internal"]


def test_a_run_that_crashes_is_still_charged_and_the_trace_gets_the_team_and_the_time(monkeypatch):
    import main

    budgets, exported = TeamBudgets({"*": 10**9}), []
    monkeypatch.setattr(main, "TEAM_BUDGETS", budgets)
    monkeypatch.setattr(main, "export_run", lambda out, provider, **kw: exported.append(kw))
    client = TestClient(main.app, raise_server_exceptions=False)
    dana = IDP.issue_user_token("dana.ops@contoso.com", "oid-budget-dana", ["Lakehouse.Operator"])
    body = {"query": "What is the bearing temperature alarm limit for the centrifugal pumps?"}
    assert client.post("/v1/query", json=body, headers={"Authorization": f"Bearer {dana}"}).status_code == 200
    assert exported[-1]["team"] == "OPS_ANALYST" and exported[-1]["duration_ms"] > 0

    def crash(*a, **k):
        from bedrock_models import current_budget
        current_budget().add(400, 100, 0.01)
        raise RuntimeError("graph crashed")

    monkeypatch.setattr(main.GRAPH, "invoke", crash)
    assert client.post("/v1/query", json=body, headers={"Authorization": f"Bearer {dana}"}).status_code == 500
    row = budgets.report()[0]
    assert (row["team"], row["requests_today"], row["tokens_today"]) == ("OPS_ANALYST", 2, 500)
