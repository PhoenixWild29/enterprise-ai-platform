"""Team budgets, model fallback and live tracing. Simulated: scripted models, an in-memory span exporter, the
development identity provider. No real spend or outage has been measured with any of this."""
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import cost_controls
import mcp_server
import telemetry
from auth import IDP
from bedrock_models import BudgetExceeded, request_budget
from cost_controls import FallbackStats, TeamBudgetExceeded, TeamBudgets, with_fallback
from graph import AgentDeps
from model_providers import Declined, EmptyReply, Truncated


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


@pytest.mark.parametrize("raw", ['{"OPS": -1}', '{"OPS": 1.5}', '{"OPS": true}', '{"": 5}', '[1]', '{"OPS": "many"}', "{not json"])
def test_malformed_team_budgets_stop_the_service_from_starting(raw, monkeypatch):
    monkeypatch.setenv("TEAM_TOKEN_BUDGETS_JSON", raw)
    with pytest.raises(ValueError):
        TeamBudgets.from_env()


def test_the_api_refuses_a_team_over_its_allowance_before_any_model_is_called_and_charges_every_run(monkeypatch):
    import main

    budgets = TeamBudgets({"OPS_ANALYST": 50})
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
        assert noted == [type(error).__name__] and stats.reasons == {type(error).__name__: 1}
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


def test_the_service_builds_every_role_with_the_fallback_and_refuses_a_malformed_name(monkeypatch):
    import runtime

    monkeypatch.setenv("FALLBACK_MODEL", "ollama:backup-model")
    seen = []

    def first(prompt):
        seen.append("first")
        raise _status_error(503)

    monkeypatch.setattr(runtime, "_primary_completions", lambda config: {role: first for role in ("router", "sql", "synth", "verifier", "judge")})
    monkeypatch.setattr("model_providers.lazy_completion", lambda spec: (lambda prompt: seen.append(str(spec)) or "backup says hi"))
    config = runtime.RuntimeConfig.from_env()
    by_role = runtime.model_completions(config)
    assert set(by_role) == {"router", "sql", "synth", "verifier", "judge"}
    assert by_role["sql"]("q") == "backup says hi" and seen == ["first", "ollama:backup-model"]
    monkeypatch.setenv("FALLBACK_MODEL", "not a model name")
    with pytest.raises(ValueError):
        runtime.model_completions(config)
    monkeypatch.delenv("FALLBACK_MODEL")
    with pytest.raises(httpx.HTTPStatusError):
        runtime.model_completions(config)["sql"]("q")           # no fallback configured: the failure stands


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


def test_a_fallback_is_marked_on_the_span_that_was_open_when_it_happened():
    exporter, provider = exporter_and_provider()

    def down(prompt):
        raise _status_error(503)

    with provider.get_tracer("t").start_as_current_span("request"):
        with_fallback(down, lambda p: "ok", FallbackStats(), telemetry.record_fallback)("q")
    (span,) = exporter.get_finished_spans()
    assert [(e.name, dict(e.attributes)) for e in span.events] == [("platform.model_fallback", {"error.type": "HTTPStatusError"})]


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


def test_module_level_settings_are_read_from_the_environment_once():
    assert isinstance(cost_controls.TEAM_BUDGETS, TeamBudgets) and cost_controls.TEAM_BUDGETS.report() is not None
