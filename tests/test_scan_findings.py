"""Regression tests for the two findings of the first Claude Security scan.

F1 (CWE-209): what a gate tells a caller must not show whether a table outside
the caller's role exists, which domain it is in, or what its time column is.
F2 (CWE-117): a caller-supplied value must not be able to start a new line in
the authentication log.
"""

import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import main
from shared_state import MemoryStore
from auth import AuthContext, AuthError, AuthPath, authenticate_service, authorize_sql, log_failure, loggable, note_hidden_tables
from gates import DEFAULT_CATALOG, payload_safety_gate, sql_ast_gate
from graph import AgentDeps, _visible_catalog, build_graph, template_sql_generator
from platform_tools import PlatformTools, RunLedger
from schemas import DataDomain

REAL_HIDDEN = "FIN.LEDGER_000"       # exists, but not for an operator
NOT_REAL = "FIN.LEDGER_999"          # does not exist; the same length, so positions in messages match


def _operator() -> AuthContext:
    from datetime import UTC, datetime, timedelta

    return AuthContext(
        auth_path=AuthPath.USER_OBO, principal="dana@contoso.com", object_id="o-1", snowflake_user="DANA@CONTOSO.COM",
        snowflake_role="OPS_ANALYST", allowed_domains=frozenset({DataDomain.SCADA, DataDomain.MAINTENANCE}),
        scopes=("Lakehouse.Operator",), expires_at=datetime.now(UTC) + timedelta(minutes=5), token_fingerprint="t",
    )


def _probes(table: str) -> list[str]:
    return [
        f"SELECT COUNT(*) AS n FROM {table} p LIMIT 1",
        f"SELECT COUNT(*) AS n FROM {table} p WHERE p.posted_at >= '2026-01-01' LIMIT 1",
        f"SELECT * FROM {table} p WHERE p.posted_at >= '2026-01-01' LIMIT 1",
        f"SELECT p.amount FROM {table} p JOIN SCADA.TELEMETRY_001 t ON p.cost_center_id = t.sensor_id "
        f"WHERE t.reading_ts >= '2026-01-01' LIMIT 1",
    ]


def test_the_default_catalog_still_has_the_hidden_table():
    assert DEFAULT_CATALOG.get(REAL_HIDDEN) is not None and DEFAULT_CATALOG.get(NOT_REAL) is None
    assert DEFAULT_CATALOG.get(REAL_HIDDEN).domain is DataDomain.FINANCE


def test_visible_catalog_holds_only_the_callers_domains():
    ctx = _operator()
    visible = DEFAULT_CATALOG.visible_to(ctx.allowed_domains)
    assert visible.get(REAL_HIDDEN) is None and visible.get("SCADA.TELEMETRY_001") is not None
    assert {spec.domain for spec in visible.tables.values()} <= ctx.allowed_domains
    assert len(DEFAULT_CATALOG.visible_to(())) == 0 and DEFAULT_CATALOG.get(REAL_HIDDEN) is not None


def test_gates_say_the_same_thing_for_a_hidden_table_and_a_missing_one():
    ctx = _operator()
    visible = DEFAULT_CATALOG.visible_to(ctx.allowed_domains)
    for real, fake in zip(_probes(REAL_HIDDEN), _probes(NOT_REAL), strict=True):
        a, b = sql_ast_gate(real, visible), sql_ast_gate(fake, visible)
        assert not a.passed and not b.passed
        assert [r.replace(REAL_HIDDEN, "T") for r in a.reasons] == [r.replace(NOT_REAL, "T") for r in b.reasons]
        assert "lower bound" not in " ".join(a.reasons) and "FINANCE" not in " ".join(a.reasons).upper()
        pa = payload_safety_gate({"tool_name": "snowflake_query", "arguments": {"sql": real}, "principal": "p"}, visible)
        pb = payload_safety_gate({"tool_name": "snowflake_query", "arguments": {"sql": fake}, "principal": "p"}, visible)
        assert [r.replace(REAL_HIDDEN, "T") for r in pa.reasons] == [r.replace(NOT_REAL, "T") for r in pb.reasons]


def test_authorization_says_the_same_thing_for_both():
    ctx = _operator()
    for real, fake in zip(_probes(REAL_HIDDEN), _probes(NOT_REAL), strict=True):
        a, b = authorize_sql(real, ctx, DEFAULT_CATALOG), authorize_sql(fake, ctx, DEFAULT_CATALOG)
        assert not a.passed and not b.passed
        assert [r.replace(REAL_HIDDEN, "T") for r in a.reasons] == [r.replace(NOT_REAL, "T") for r in b.reasons]
        assert "FINANCE" not in " ".join(a.reasons).upper() and a.details == b.details


def test_the_agent_tool_says_the_same_thing_for_both():
    ctx = _operator()

    def ask(sql: str, mode: str) -> str:
        deps = AgentDeps(question_scope=mode)
        return PlatformTools(deps, RunLedger(query="how many rows are there", ctx=ctx, trace_id="t-1")).run_sql(sql)

    for mode in ("off", "observe", "enforce"):
        for real, fake in zip(_probes(REAL_HIDDEN), _probes(NOT_REAL), strict=True):
            assert ask(real, mode).replace(REAL_HIDDEN, "T") == ask(fake, mode).replace(NOT_REAL, "T")
            assert "REFUSED" in ask(real, mode)


def test_the_api_says_the_same_thing_for_both():
    client = TestClient(main.app)
    token = client.post("/v1/dev/token", json={"upn": "dana.ops@contoso.com", "role": "Lakehouse.Operator"})
    assert token.status_code == 200, token.text
    headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
    import json

    volatile = ("_id", "timestamp", "_nano", "_ms", "latency", "duration", "elapsed", "fingerprint")   # ids, clocks and per-request tokens differ between any two requests

    def scrub(value):
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items() if not any(mark in k for mark in volatile)}
        return [scrub(v) for v in value] if isinstance(value, list) else value

    def body(sql: str, name: str) -> str:
        out = client.post("/v1/query?include_audit=true", json={"query": f"sql: {sql}"}, headers=headers).json()
        assert out["status"] == "REFUSED" and out["audit"]
        return json.dumps(scrub(out), sort_keys=True).replace(name, "T")

    for real, fake in zip(_probes(REAL_HIDDEN), _probes(NOT_REAL), strict=True):
        assert body(real, REAL_HIDDEN) == body(fake, NOT_REAL)


FORGED = "x\n2026-11-30 10:00:00,000 platform.auth INFO auth.user_obo.ok provider=entra principal=ceo@contoso.com role=PLATFORM_ADMIN"


def test_loggable_keeps_a_value_on_one_line():
    for raw in (FORGED, "a\rb", "a\x1b[31mb", "a b", "a\x00b", "é" * 500):
        safe = loggable(raw)
        assert safe.isascii() and safe.isprintable() and len(safe) <= 203
    assert loggable("sp-rollup") == "sp-rollup" and loggable("daily_rollup:2026-11-30T00+00") == "daily_rollup:2026-11-30T00+00"


def test_a_failed_job_sign_in_writes_one_log_line(caplog):
    caplog.set_level(logging.WARNING, logger="platform.auth")
    for field in ("client_id", "airflow_dag_id", "airflow_dag_run_id"):
        caplog.clear()
        args = {"client_id": "nobody", "client_secret": "x", "airflow_dag_id": "d", "airflow_dag_run_id": "r"} | {field: FORGED}
        with pytest.raises(AuthError):
            authenticate_service(**args)
        lines = [r.getMessage() for r in caplog.records]
        assert len(lines) == 1 and "\n" not in lines[0] and "\r" not in lines[0]
        assert lines[0].startswith("auth.m2m.denied ")


def test_the_job_route_refuses_identifiers_that_are_not_identifiers():
    ok = {"client_id": "sp-rollup", "client_secret": "s", "airflow_dag_id": "daily_rollup", "airflow_dag_run_id": "scheduled__2026-11-30T00:00:00+00:00", "query": "q"}
    main.JobQueryRequest(**ok)
    main.JobQueryRequest(**(ok | {"airflow_dag_run_id": "manual__2026-11-30T00:00:00+00:00~1", "client_id": "8f0c2c9e-6b0a-4b1e-9a57-0d5f1c2b3a4d"}))
    for field in ("client_id", "airflow_dag_id", "airflow_dag_run_id"):
        for bad in (FORGED, "a b", "a\tb", "", "x" * 251):
            with pytest.raises(ValidationError):
                main.JobQueryRequest(**(ok | {field: bad}))
    client = TestClient(main.app)
    assert client.post("/v1/jobs/query", json=ok | {"airflow_dag_id": FORGED}).status_code == 422


def test_a_probe_of_a_hidden_table_is_noted_in_the_server_log_only(caplog):
    ctx = _operator()
    caplog.set_level(logging.INFO, logger="platform.auth")
    deps = AgentDeps(question_scope="off")
    for sql, expected in ((_probes(REAL_HIDDEN)[0], 1), (_probes(NOT_REAL)[0], 0), ("SELECT 1 FROM", 0), ("DROP TABLE FIN.LEDGER_000", 1)):
        caplog.clear()
        out = PlatformTools(deps, RunLedger(query="how many", ctx=ctx, trace_id="t")).run_sql(sql)
        noted = [r.getMessage() for r in caplog.records if r.getMessage().startswith("authz.hidden_table")]
        assert len(noted) == expected and "FINANCE" not in out.upper()
        if expected:
            assert "table=FIN.LEDGER_000 domain=FINANCE" in noted[0] and "principal=dana@contoso.com" in noted[0]
    note_hidden_tables(None, ctx, DEFAULT_CATALOG)   # never raises


def test_with_no_identity_the_gates_see_no_tables():
    deps = AgentDeps()
    assert len(_visible_catalog({}, deps)) == 0
    assert len(_visible_catalog({"auth_context": {"nonsense": True}}, deps)) == 0


def test_the_model_is_not_coached_about_a_hidden_table():
    from llm_agents import LLMSQLGenerator
    from schemas import Route

    ctx = _operator()

    def run(table: str) -> tuple[str, list[str]]:
        prompts: list[str] = []

        def model(prompt: str) -> str:
            prompts.append(prompt)
            if "lower bound on POSTED_AT" in prompt:   # a model that fixes whatever it is told
                return f"SELECT COUNT(*) AS n FROM {table} p WHERE p.posted_at >= '2026-01-01' LIMIT 1"
            return f"SELECT COUNT(*) AS n FROM {table} p LIMIT 1"

        sql = LLMSQLGenerator(model, DEFAULT_CATALOG)("count the rows please", Route.TEXT_TO_SQL, ctx.allowed_domains)
        return sql.replace(table, "T"), [p.replace(table, "T") for p in prompts]

    assert run(REAL_HIDDEN) == run(NOT_REAL)
    assert "posted_at" not in run(REAL_HIDDEN)[0].lower()
    assert len(run(REAL_HIDDEN)[1]) == 1   # and it is asked once: a table it may not read is refused, not repaired


def test_a_model_is_not_coached_into_answering_from_another_table():
    """On the first version of this fix the model was told the finance table was 'not in the allowed catalog',
    switched to work orders, and the operator's spend question was answered with work-order rows."""
    from llm_agents import LLMSQLGenerator

    ctx = _operator()
    calls: list[str] = []

    def model(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return "SELECT l.cost_center_id, SUM(l.amount) AS total_amount FROM FIN.LEDGER_000 AS l WHERE l.posted_at >= '2026-01-01' GROUP BY 1 LIMIT 10"
        return "SELECT w.work_order_id FROM MAINT.WORK_ORDERS_000 AS w WHERE w.opened_at >= '2026-01-01' LIMIT 10"

    deps = AgentDeps(sql_generator=LLMSQLGenerator(model, DEFAULT_CATALOG))
    out = build_graph(deps).invoke({"query": "total ledger spend by cost center", "auth_context": ctx.model_dump(mode="json")})
    assert out["gate_status"] == "REFUSED" and out.get("execution_results", []) == [] and len(calls) == 1


def test_the_graph_notes_a_probe_whatever_else_is_wrong_with_it(caplog):
    ctx = _operator()
    caplog.set_level(logging.WARNING, logger="platform.auth")
    graph = build_graph(AgentDeps(question_scope="off"))
    shapes = (
        "SELECT COUNT(*) AS n FROM fin.ledger_000 p LIMIT 1",
        'SELECT COUNT(*) AS n FROM "FIN"."LEDGER_000" p LIMIT 1',
        "SELECT p.amount FROM SCADA.TELEMETRY_001 t JOIN FIN.LEDGER_000 p ON 1 = 1 UNION ALL SELECT p.amount FROM FIN.LEDGER_000 p LIMIT 1",
        "DROP TABLE FIN.LEDGER_000",
        "SELECT 1; SELECT * FROM FIN.LEDGER_000",
        "SELECT (SELECT MAX(l.amount) FROM FIN.LEDGER_000 l) AS m FROM SCADA.TELEMETRY_001 t WHERE t.reading_ts >= '2026-01-01' LIMIT 1",
    )
    for sql in shapes:
        caplog.clear()
        out = graph.invoke({"query": f"sql: {sql}", "auth_context": ctx.model_dump(mode="json")})
        noted = [r.getMessage() for r in caplog.records if r.getMessage().startswith("authz.hidden_table")]
        assert out["gate_status"] == "REFUSED" and len(noted) == 1 and "table=FIN.LEDGER_000" in noted[0], sql
    caplog.clear()
    graph.invoke({"query": "sql: SELECT COUNT(*) AS n FROM FIN.LEDGER_999 p LIMIT 1", "auth_context": ctx.model_dump(mode="json")})
    graph.invoke({"query": "sql: WITH ledger_000 AS (SELECT 1 AS n) SELECT n FROM ledger_000", "auth_context": ctx.model_dump(mode="json")})
    assert not [r for r in caplog.records if r.getMessage().startswith("authz.hidden_table")]


def test_the_stand_in_generator_writes_nothing_over_a_hidden_table():
    from schemas import Route

    ctx = _operator()
    assert template_sql_generator("total spend by cost center", Route.TEXT_TO_SQL, ctx.allowed_domains) == ""
    assert "FIN.LEDGER_000" in template_sql_generator("total spend by cost center", Route.TEXT_TO_SQL, frozenset(DataDomain))
    assert "SCADA.TELEMETRY_001" in template_sql_generator("latest telemetry", Route.TEXT_TO_SQL, ctx.allowed_domains)
    assert template_sql_generator("sql: SELECT 1", Route.TEXT_TO_SQL, ctx.allowed_domains) == "SELECT 1"


def test_authorization_still_refuses_end_to_end_if_the_filtered_view_fails(monkeypatch):
    """The filtered catalog now stops a hidden table first. Authorization stays as the second lock: with
    the filter taken away, the same request must still be refused, and by the authorization gate."""
    monkeypatch.setattr(type(DEFAULT_CATALOG), "visible_to", lambda self, domains: self)
    ctx = _operator()
    sql = "SELECT l.cost_center_id, SUM(l.amount) AS total_amount FROM FIN.LEDGER_000 AS l WHERE l.posted_at >= '2026-01-01' GROUP BY 1 LIMIT 10"
    out = build_graph(AgentDeps(question_scope="off")).invoke({"query": f"sql: {sql}", "auth_context": ctx.model_dump(mode="json")})
    assert out["gate_status"] == "REFUSED" and "authorization" in out["refusal_reason"] and out.get("execution_results", []) == []
    assert "FINANCE" not in out["refusal_reason"].upper()
    tool = PlatformTools(AgentDeps(question_scope="off"), RunLedger(query="q", ctx=ctx, trace_id="t")).run_sql(sql)
    assert tool.startswith("REFUSED [authorization]")


def test_a_failure_is_logged_on_one_line(caplog):
    caplog.set_level(logging.ERROR, logger="x")
    try:
        raise ValueError(f"Could not convert string '{FORGED}' to TIMESTAMP")
    except ValueError as err:
        log_failure(logging.getLogger("x"), "executor.failed", err)
    (line,) = [r.getMessage() for r in caplog.records]
    assert "\n" not in line and line.startswith("executor.failed error=ValueError ") and caplog.records[0].exc_info is None

    class Rude:
        def __str__(self) -> str:
            raise RuntimeError("no")

    assert loggable(Rude()) == "<unprintable Rude>"


def test_a_warehouse_error_cannot_forge_a_log_line(caplog):
    ctx = _operator()
    caplog.set_level(logging.ERROR)

    def executor(sql, ctx, catalog):
        raise RuntimeError(f"Conversion Error: {sql}")

    sql = f"SELECT t.value FROM SCADA.TELEMETRY_001 t WHERE t.reading_ts >= '{FORGED}' LIMIT 1"
    out = build_graph(AgentDeps(executor=executor, question_scope="off")).invoke({"query": f"sql: {sql}", "auth_context": ctx.model_dump(mode="json")})
    tool = PlatformTools(AgentDeps(executor=executor, question_scope="off"), RunLedger(query="q", ctx=ctx, trace_id="t")).run_sql(sql)
    assert out["gate_status"] == "REFUSED" and tool.startswith("REFUSED")
    lines = [r.getMessage() for r in caplog.records if "executor.failed" in r.getMessage()]
    assert len(lines) == 2 and all("\n" not in line and "\r" not in line for line in lines)
    assert all(r.exc_info is None for r in caplog.records)


def test_noting_a_probe_costs_no_more_than_refusing_it():
    """An error-tolerant parse took 30 seconds on 20,000 characters of this; the caller chooses the input."""
    import time

    ctx = _operator()
    hostile = ("CASE ->" * 4000)[:20_000]
    started = time.perf_counter()
    note_hidden_tables(hostile, ctx, DEFAULT_CATALOG)
    note_hidden_tables("SELECT 1 FROM FIN.LEDGER_000 WHERE ((((", ctx, DEFAULT_CATALOG)
    out = PlatformTools(AgentDeps(question_scope="off"), RunLedger(query="q", ctx=ctx, trace_id="t")).run_sql(hostile)
    assert time.perf_counter() - started < 2.0 and out.startswith("REFUSED")


# ---- Second review (2026-12-02, by one review agent in a working session, not the Claude Security product) ----

def test_the_audit_trail_does_not_count_passages_the_caller_may_not_see():
    """Counts of matches in other domains told an operator which words are in finance documents."""
    client = TestClient(main.app)
    token = client.post("/v1/dev/token", json={"upn": "dana.ops@contoso.com", "role": "Lakehouse.Operator"}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    def retrieval_events(question: str) -> list[dict]:
        out = client.post("/v1/query?include_audit=true", json={"query": question}, headers=headers).json()
        events = [e for e in out["audit"] if e.get("event_type") == "tool_call" and "passage" in e.get("message", "")]
        assert events, out
        assert all("detail" in e for e in events), events
        return [{k: v for k, v in e.items() if k in ("message", "detail")} for e in events]

    for word_in_a_finance_document in ("usd", "approval", "ledger posted owner"):
        assert retrieval_events(word_in_a_finance_document) == retrieval_events("banana")
        assert "dropped_by_entitlement" not in str(retrieval_events(word_in_a_finance_document))


def test_the_stand_in_retriever_does_not_cut_before_the_entitlement_filter(monkeypatch):
    """Cut to the best four first, and four finance passages would push every passage an operator may read out."""
    import graph
    from schemas import Passage

    finance = [Passage(passage_id=f"fin-{n}", source="policy://x", text="pump seal vibration bearing limit", score=0.0, domain=DataDomain.FINANCE) for n in range(6)]
    visible = Passage(passage_id="sop-1", source="sop://x", text="pump seal", score=0.0, domain=DataDomain.MAINTENANCE)
    monkeypatch.setattr(graph, "KNOWLEDGE_BASE", [*finance, visible])
    found = graph.keyword_retriever("pump seal vibration bearing limit")
    assert len(found) == 7 and "sop-1" in {p.passage_id for p in found}
    assert len(graph.keyword_retriever("pump seal", top_k=2)) == 2


def test_parentheses_around_a_table_name_are_refused():
    """With `FROM (T) AS x` the row-level filter named the bare table, which an outer query could alias."""
    ctx = _operator()
    probe = (
        "SELECT WORK_ORDERS_001.work_order_id FROM MAINT.WORK_ORDERS_000 AS WORK_ORDERS_001 "
        "WHERE WORK_ORDERS_001.opened_at >= '2000-01-01' AND WORK_ORDERS_001.work_order_id IN ("
        "SELECT x.work_order_id FROM (MAINT.WORK_ORDERS_001) AS x WHERE opened_at >= '2000-01-01') LIMIT 1000"
    )
    for sql in (probe, "SELECT x.work_order_id FROM (MAINT.WORK_ORDERS_001) AS x WHERE x.opened_at >= '2026-01-01' LIMIT 5",
                "SELECT x.work_order_id FROM ((MAINT.WORK_ORDERS_001)) x WHERE x.opened_at >= '2026-01-01' LIMIT 5"):
        gate = sql_ast_gate(sql, DEFAULT_CATALOG)
        assert not gate.passed and "parentheses around the table name" in " ".join(gate.reasons), sql
        assert PlatformTools(AgentDeps(question_scope="off"), RunLedger(query="q", ctx=ctx, trace_id="t")).run_sql(sql).startswith("REFUSED")
    fine = "SELECT x.work_order_id FROM (SELECT w.work_order_id FROM MAINT.WORK_ORDERS_001 AS w WHERE w.opened_at >= '2026-01-01' LIMIT 5) AS x LIMIT 5"
    assert "parentheses around the table name" not in " ".join(sql_ast_gate(fine, DEFAULT_CATALOG).reasons)


def test_the_health_route_says_nothing_and_the_configuration_needs_an_admin():
    client = TestClient(main.app)
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/v1/config").status_code in (401, 403)
    operator = client.post("/v1/dev/token", json={"upn": "dana.ops@contoso.com", "role": "Lakehouse.Operator"}).json()["access_token"]
    assert client.get("/v1/config", headers={"Authorization": f"Bearer {operator}"}).status_code == 403
    admin = client.post("/v1/dev/token", json={"upn": "avery.admin@contoso.com", "role": "Lakehouse.Admin"}).json()["access_token"]
    assert client.get("/v1/config", headers={"Authorization": f"Bearer {admin}"}).json()["catalog_tables"] == 500


def test_a_token_whose_parts_are_not_objects_is_refused_not_a_crash():
    client = TestClient(main.app, raise_server_exceptions=False)
    for token in ("W10.e30.AAAA", "MQ.e30.AAAA", "IngI.e30.AAAA", "e30.W10.AAAA", "e30.MQ.AAAA"):
        assert client.post("/v1/query", json={"query": "latest telemetry"}, headers={"Authorization": f"Bearer {token}"}).status_code == 401, token


# ---- Medium-effort Claude Security scan, 2026-12-03 (five findings) ----

def test_two_tables_under_one_name_are_refused():
    """A table that shares its alias with another was skipped by the row-level filter and the time-bound check."""
    from auth import apply_row_level_security

    ctx = _operator()
    probes = (
        "SELECT a.work_order_id FROM MAINT.WORK_ORDERS_000 AS a JOIN MAINT.EQUIPMENT AS a ON a.equipment_id = a.equipment_id WHERE a.opened_at >= '2026-01-01' LIMIT 5",
        "SELECT EQUIPMENT.equipment_id FROM MAINT.WORK_ORDERS_000 AS EQUIPMENT JOIN MAINT.EQUIPMENT ON EQUIPMENT.equipment_id = EQUIPMENT.equipment_id WHERE EQUIPMENT.opened_at >= '2026-01-01' LIMIT 5",
        "SELECT a.work_order_id FROM MAINT.WORK_ORDERS_000 AS a, MAINT.WORK_ORDERS_001 AS a WHERE a.opened_at >= '2026-01-01' LIMIT 5",
        "SELECT a.work_order_id FROM MAINT.WORK_ORDERS_000 AS a JOIN (SELECT e.equipment_id FROM MAINT.EQUIPMENT AS e LIMIT 5) AS a ON a.equipment_id = a.equipment_id WHERE a.opened_at >= '2026-01-01' LIMIT 5",
    )
    for sql in probes:
        gate = sql_ast_gate(sql, DEFAULT_CATALOG)
        assert not gate.passed and "both called" in " ".join(gate.reasons), (sql, gate.reasons)
        with pytest.raises(Exception):
            apply_row_level_security(sql, ctx, DEFAULT_CATALOG)
    fine = ("SELECT w.work_order_id FROM MAINT.WORK_ORDERS_000 AS w JOIN MAINT.EQUIPMENT AS e ON w.equipment_id = e.equipment_id "
            "WHERE w.opened_at >= '2026-01-01' AND w.work_order_id IN (SELECT w.work_order_id FROM MAINT.WORK_ORDERS_001 AS w WHERE w.opened_at >= '2026-01-01') LIMIT 5")
    assert "both called" not in " ".join(sql_ast_gate(fine, DEFAULT_CATALOG).reasons)   # the same name in a nested query is its own scope


def test_a_failed_sign_in_gets_one_answer():
    """The 401 body used to carry the reason: the expected audience, the provider's error code, whether a client id is registered."""
    client = TestClient(main.app, raise_server_exceptions=False)
    bodies = set()
    for token in ("W10.e30.AAAA", "not-a-token", "e30.e30.AAAA", ""):
        r = client.post("/v1/query", json={"query": "latest telemetry"}, headers={"Authorization": f"Bearer {token}"} if token else {})
        if r.status_code == 401:
            bodies.add(r.json()["detail"])
    job = {"client_secret": "wrong", "airflow_dag_id": "hourly_anomaly_scan", "airflow_dag_run_id": "r1", "query": "q"}
    for client_id in ("sp-telemetry-rollup", "sp-nobody"):
        r = client.post("/v1/jobs/query", json=job | {"client_id": client_id})
        assert r.status_code == 401
        bodies.add(r.json()["detail"])
    assert bodies == {"Authentication failed."}, bodies


def test_a_job_is_checked_locally_before_the_identity_provider_is_asked():
    calls = []

    class Provider:
        name = "spy"

        def service_principal(self, client_id):
            return None

        def acquire_service_token(self, client_id, client_secret):
            calls.append(client_id)
            raise AssertionError("the provider must not be asked about an unregistered client")

    with pytest.raises(AuthError):
        authenticate_service("sp-nobody", "x", "d", "r", idp=Provider())
    assert calls == []
    with pytest.raises(ValidationError):
        main.JobQueryRequest(client_id="sp", client_secret="x" * 513, airflow_dag_id="d", airflow_dag_run_id="r", query="q")


def test_tools_refuse_oversized_input_before_doing_any_work(monkeypatch):
    import platform_tools

    ctx = _operator()
    monkeypatch.setattr(platform_tools, "note_hidden_tables", lambda *a, **k: (_ for _ in ()).throw(AssertionError("parsed an oversized query")))
    tools = PlatformTools(AgentDeps(question_scope="off"), RunLedger(query="q", ctx=ctx, trace_id="t"))
    assert tools.run_sql("SELECT 1 " + "-- x\n" * 5000).startswith("REFUSED") and "longer than 20000" in tools.run_sql("x" * 20_001)
    assert tools.find_tables("a " * 2001).startswith("REFUSED") and tools.search_manuals("a " * 2001).startswith("REFUSED")
    monkeypatch.undo()
    assert not PlatformTools(AgentDeps(question_scope="off"), RunLedger(query="q", ctx=ctx, trace_id="t")).find_tables("pump telemetry").startswith("REFUSED")


def test_runs_held_for_review_are_capped_per_caller_and_in_total(monkeypatch):
    monkeypatch.setattr(main, "STATE", MemoryStore())
    monkeypatch.setattr(main, "MAX_HOLDS_PER_PRINCIPAL", 2)
    monkeypatch.setattr(main, "MAX_HOLDS_TOTAL", 3)
    # These ids have no stored run behind them, so the check that drops such entries is set aside here
    # (tests/test_review_shared.py covers it): this test is about the counting alone.
    monkeypatch.setattr(main, "_reconcile_holds", lambda principal=None: None)
    assert main._hold("t1", "a") and main._hold("t2", "a") and not main._hold("t3", "a")
    assert main._hold("t4", "b") and not main._hold("t5", "c")          # the store's own limit
    main._release("t1")
    assert main._hold("t6", "a") and set(main._held()) == {"t2", "t4", "t6"}


def test_a_held_run_past_the_cap_is_refused_and_nothing_is_kept(monkeypatch):
    forgotten = []
    monkeypatch.setattr(main, "STATE", MemoryStore())
    monkeypatch.setattr(main, "MAX_HOLDS_PER_PRINCIPAL", 0)
    monkeypatch.setattr(main, "forget_thread", lambda checkpointer, thread_id: forgotten.append(thread_id))

    class Paused:
        def invoke(self, state, config=None):
            return {"__interrupt__": [object()], "gate_status": "HITL_REVIEW"}

    monkeypatch.setattr(main, "GRAPH", Paused())
    client = TestClient(main.app)
    token = client.post("/v1/dev/token", json={"upn": "dana.ops@contoso.com", "role": "Lakehouse.Operator"}).json()["access_token"]
    r = client.post("/v1/query", json={"query": "anything"}, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 429 and "Nothing was kept" in r.json()["detail"] and len(forgotten) == 1 and main._held() == {}


def test_start_up_counts_held_runs_in_a_store_on_disk_without_hanging(tmp_path):
    """The SQLite saver holds its lock while it lists; reading a run's state inside that loop never returned,
    so the API hung at start-up as soon as one run was waiting for review."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(main.__file__).resolve().parent
    env = {**os.environ, "APP_ENV": "test", "CHECKPOINT_BACKEND": "sqlite", "CHECKPOINT_SQLITE_PATH": str(tmp_path / "cp.sqlite")}
    hold = (
        "import main\n"
        "from fastapi.testclient import TestClient\n"
        "from graph import AgentDeps, build_graph\n"
        "from schemas import Citation\n"
        "def invented(query, passages):\n"
        "    return 'Pump is fine.', [Citation(passage_id=passages[0].passage_id, snippet='this snippet was invented, it is not in the source')]\n"
        "main.GRAPH = build_graph(AgentDeps(synthesizer=invented), checkpointer=main.CHECKPOINTER)\n"
        "c = TestClient(main.app)\n"
        "for name in ('Dana.Ops@contoso.com', 'dana.ops@contoso.com', 'lee.ops@contoso.com'):\n"
        "    t = c.post('/v1/dev/token', json={'upn': name, 'role': 'Lakehouse.Operator'}).json()['access_token']\n"
        "    r = c.post('/v1/query', json={'query': 'What is the bearing temperature alarm limit for pump P-101?'}, headers={'Authorization': 'Bearer ' + t})\n"
        "    assert r.json()['status'] == 'HITL_REVIEW', r.text\n"
        "print(len(main._held()))\n"
    )
    first = subprocess.run([sys.executable, "-c", hold], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert first.returncode == 0 and first.stdout.strip().endswith("3"), first.stderr[-600:]
    boot = "import main; print(sorted(main._held().values()))"
    second = subprocess.run([sys.executable, "-c", boot], cwd=root, env=env, capture_output=True, text=True, timeout=60)
    assert second.returncode == 0, second.stderr[-600:]
    assert second.stdout.strip().endswith("['dana.ops@contoso.com', 'dana.ops@contoso.com', 'lee.ops@contoso.com']"), second.stdout


def test_a_review_decision_frees_the_callers_slot(monkeypatch):
    monkeypatch.setattr(main, "STATE", MemoryStore())
    assert main._hold("t-held", "dana.ops@contoso.com")
    monkeypatch.setattr(main, "forget_thread", lambda checkpointer, thread_id: (_ for _ in ()).throw(RuntimeError("store is down")))

    class Decided:
        def get_state(self, config):
            class Snapshot:
                next, tasks, values = ("review",), [type("T", (), {"interrupts": [1]})()], {"principal": "dana.ops@contoso.com"}
            return Snapshot()

        def invoke(self, command, config=None):
            return {"gate_status": "REFUSED", "refusal_reason": "rejected"}

    monkeypatch.setattr(main, "GRAPH", Decided())
    client = TestClient(main.app, raise_server_exceptions=False)
    admin = client.post("/v1/dev/token", json={"upn": "avery.admin@contoso.com", "role": "Lakehouse.Admin"}).json()["access_token"]
    client.post("/v1/review/t-held", json={"approved": False}, headers={"Authorization": f"Bearer {admin}"})
    assert main._held() == {}   # freed even though dropping the stored state failed


# -- Claude Security, medium effort, 2026-12-10: three LOW findings -------------------------------------------------
#
# Each was a place where something outside the caller's role still shaped what the caller saw.


def _finance() -> AuthContext:
    return _operator().model_copy(update={
        "principal": "fay@contoso.com", "snowflake_role": "FIN_ANALYST",
        "allowed_domains": frozenset({DataDomain.FINANCE}), "scopes": ("Lakehouse.Finance",),
    })


def test_the_question_scope_verdict_is_the_same_whatever_tables_outside_the_role_hold():
    """CWE-203: the gate compared the question with every table, so whether it refused told a caller, one guess
    at a time, which words a hidden table uses. Rewording every hidden table must change nothing."""
    from quality_eval import build_eval_catalog
    from question_scope import question_scope_gate
    from schemas import Catalog

    ctx, real = _finance(), build_eval_catalog()
    reworded = Catalog(tables={
        fqn: spec if spec.domain in ctx.allowed_domains else spec.model_copy(update={"description": "zebra quince marmalade"})
        for fqn, spec in real.tables.items()
    })
    own = "SELECT l.amount FROM FIN.LEDGER_000 AS l WHERE l.posted_at >= '2026-01-01' LIMIT 5"
    questions = [
        "Show the 10 most recent readings from well pad 001.", "What is the bearing temperature on pump P-101?",
        "List open work orders for crew 004.", "What is the total spend in business unit 000 over the last 30 days?",
        "pressure", "vibration", "telemetry", "compressor", "zebra", "marmalade", "equipment register", "sensor readings",
    ]
    for question in questions:
        a, b = question_scope_gate(question, own, ctx, real), question_scope_gate(question, own, ctx, reworded)
        assert (a.status, a.details) == (b.status, b.details), question


def test_the_question_scope_gate_does_not_tell_a_hidden_table_from_a_missing_one():
    from quality_eval import build_eval_catalog
    from question_scope import question_scope_gate

    ctx, catalog = _finance(), build_eval_catalog()
    question = "What is the total spend in business unit 000 over the last 30 days?"
    for shape in ("SELECT COUNT(*) AS n FROM {t} AS x LIMIT 1",
                  "SELECT l.amount FROM FIN.LEDGER_000 AS l JOIN {t} AS x ON x.equipment_id = l.equipment_id WHERE l.posted_at >= '2026-01-01' LIMIT 5"):
        hidden = question_scope_gate(question, shape.format(t="MAINT.EQUIPMENT"), ctx, catalog)
        missing = question_scope_gate(question, shape.format(t="MAINT.EQUIPMENX"), ctx, catalog)
        assert (hidden.status, hidden.reasons, hidden.details) == (missing.status, missing.reasons, missing.details), shape


def test_a_table_description_leaves_out_a_foreign_key_to_a_table_outside_the_role():
    """CWE-200: FIN.LEDGER_000 has a key to MAINT.EQUIPMENT. A finance caller was shown that line, by the SQL
    model's prompt and by the `find_tables` tool (also over MCP): a hidden table's name and its key column."""
    from llm_agents import LLMSQLGenerator, describe_table

    ledger = DEFAULT_CATALOG.get("FIN.LEDGER_000")
    assert "MAINT.EQUIPMENT" in describe_table(ledger)   # no caller known: everything, as before
    visible = frozenset(DEFAULT_CATALOG.visible_to(_finance().allowed_domains).tables)
    line = describe_table(ledger, visible)
    assert "MAINT" not in line and "FIN.COST_CENTERS" in line and "FIN.LEDGER_000" in line

    from schemas import Route

    prompt = LLMSQLGenerator(lambda p: "SELECT 1", DEFAULT_CATALOG)._prompt(
        "What did business unit 000 spend on equipment last month?", Route.TEXT_TO_SQL, None, _finance().allowed_domains)
    assert "FIN.LEDGER_000" in prompt and "MAINT." not in prompt and "SCADA." not in prompt


def test_find_tables_names_no_table_outside_the_role():
    ctx = _finance()
    tools = PlatformTools(AgentDeps(), RunLedger(query="q", ctx=ctx, trace_id="t-1"))
    out = tools.find_tables("What did business unit 000 spend on equipment and maintenance last month?")
    assert "FIN.LEDGER" in out and "MAINT." not in out and "SCADA." not in out


def _passage(i: int, domain: DataDomain, text: str):
    from schemas import Passage

    return Passage(passage_id=f"p-{domain.value}-{i}", source=f"doc://{domain.value}/{i}", text=text, score=0.0, domain=domain)


def test_retrievers_rank_within_what_the_caller_may_read():
    """CWE-203: the retrievers kept the best few and the graph filtered afterwards, so documents in another domain
    pushed out the caller's own, and how many the caller got back showed how many of those there were."""
    from retrieval import BM25Index, HashingEmbedder, HybridRetriever, VectorIndex, VectorRetriever

    words = "bearing temperature alarm limit for the pump"
    mine = [_passage(0, DataDomain.FINANCE, f"Budget note: the {words} drives the spares budget.")]
    theirs = [_passage(i, DataDomain.MAINTENANCE, f"The {words} is {80 + i} degrees.") for i in range(12)]
    dense, sparse = VectorIndex(HashingEmbedder()), BM25Index()
    dense.add(theirs + mine)
    sparse.add(theirs + mine)
    allowed = frozenset({DataDomain.FINANCE})
    for retriever in (VectorRetriever(dense, top_k=4, min_score=0.0), HybridRetriever(dense, sparse, top_k=4, min_score=0.0)):
        assert not any(p.domain in allowed for p in retriever(words)), "the test needs the other domain to crowd this one out"
        found = retriever(words, allowed_domains=allowed)
        assert [p.passage_id for p in found] == ["p-FINANCE-0"]
        assert retriever(words, allowed_domains=frozenset()) == []
    # Rarity is counted within the caller's documents: the score must not move when the other domain's documents change.
    alone = BM25Index()
    alone.add(mine)
    assert sparse.search(words, 4, allowed) == alone.search(words, 4)


def test_the_graph_and_the_tools_pass_the_callers_domains_to_a_retriever_that_takes_them():
    from graph import retrieve_for

    asked: list[object] = []

    def takes(query: str, allowed_domains=None):
        asked.append(allowed_domains)
        return []

    def plain(query: str):
        asked.append("plain")
        return []

    allowed = frozenset({DataDomain.FINANCE})
    retrieve_for(takes, "q", allowed)
    retrieve_for(plain, "q", allowed)
    assert asked == [allowed, "plain"]

    ctx = _finance()
    tools = PlatformTools(AgentDeps(retriever=takes), RunLedger(query="q", ctx=ctx, trace_id="t-1"))
    tools.search_manuals("bearing temperature alarm limit")
    assert asked[-1] == ctx.allowed_domains


def test_the_snowflake_retriever_filters_on_domain_in_the_query():
    from retrieval import SnowflakeVectorRetriever

    ran: list[tuple[str, tuple]] = []

    class Cursor:
        def execute(self, sql, params):
            ran.append((sql, params))

        def fetchall(self):
            return []

        def close(self):
            pass

    class Conn:
        def cursor(self):
            return Cursor()

        def close(self):
            pass

    retriever = SnowflakeVectorRetriever(Conn, "DOCS.PASSAGES")
    retriever("alarm limit", allowed_domains=frozenset({DataDomain.SCADA, DataDomain.MAINTENANCE}))
    sql, params = ran[-1]
    assert "IN (%s, %s)" in sql and params[2:] == ("MAINTENANCE", "SCADA")   # bound, not written into the text
    assert retriever("alarm limit", allowed_domains=frozenset()) == [] and len(ran) == 1   # no domains: no query at all
    retriever("alarm limit")
    assert " IN (" not in ran[-1][0]


def test_the_graph_passes_the_callers_domains_to_the_retriever():
    """Found by review: the test above covered the tools and not the graph."""
    from graph import run_query

    asked: list[object] = []

    def takes(query: str, allowed_domains=None):
        asked.append(allowed_domains)
        return []

    ctx = _operator()
    graph = build_graph(AgentDeps(retriever=takes))
    for question in ("What is the bearing temperature alarm limit for pump P-101?", "Why is pump P-101 vibrating more than usual?"):
        before = len(asked)
        run_query(question, ctx, graph)
        assert asked[before:] and all(domains == ctx.allowed_domains for domains in asked[before:]), question


def test_retrieve_for_asks_each_kind_of_retriever_the_way_it_can_be_called():
    import functools

    from graph import retrieve_for

    allowed, got = frozenset({DataDomain.FINANCE}), []

    def aware(query: str, allowed_domains=None):
        got.append(("aware", allowed_domains))
        return []

    @functools.wraps(aware)
    def wrapper(query: str):          # looks like `aware` to a naive signature check, but takes one argument
        got.append(("wrapper", None))
        return []

    def open_ended(query: str, **options):
        got.append(("open", options.get("allowed_domains")))
        return []

    for retriever in (aware, wrapper, open_ended, functools.partial(aware)):
        retrieve_for(retriever, "q", allowed)
    assert got == [("aware", allowed), ("wrapper", None), ("open", allowed), ("aware", allowed)]


def test_one_common_word_in_a_callers_few_documents_is_not_evidence():
    """Found by review: counting rarity within the caller's documents made every word in a small set "rare",
    so two off-topic notes that each shared one word with the question cleared the thin-set gate."""
    from retrieval import BM25Index, HashingEmbedder, HybridRetriever, VectorIndex

    theirs = [_passage(i, DataDomain.MAINTENANCE, f"Replace the pump seal on unit {i} when it weeps.") for i in range(30)]
    mine = [_passage(0, DataDomain.FINANCE, "Quarterly budget covers one pump purchase."),
            _passage(1, DataDomain.FINANCE, "Invoices carry the supplier seal and signature.")]
    dense, sparse = VectorIndex(HashingEmbedder()), BM25Index()
    dense.add(theirs + mine)
    sparse.add(theirs + mine)
    allowed = frozenset({DataDomain.FINANCE})
    assert all(confidence == 0.0 for confidence, _ in sparse.search("pump seal", 4, allowed))
    # An identifier still counts on its own, however few documents there are.
    sparse.add([_passage(2, DataDomain.FINANCE, "Purchase order for compressor K-204 approved.")])
    hits = dict((p.passage_id, c) for c, p in sparse.search("K-204 status", 4, allowed))
    assert hits.get("p-FINANCE-2", 0) > 0
    del dense, HybridRetriever


OK_SQL = "SELECT t.sensor_id FROM SCADA.TELEMETRY_001 AS t WHERE t.reading_ts >= DATEADD(day, -7, CURRENT_TIMESTAMP()) LIMIT 2"


def _tools(**deps):
    ledger = RunLedger(query="q", ctx=_operator(), trace_id="t")
    return PlatformTools(AgentDeps(question_scope="off", **deps), ledger), ledger


def test_tools_refuse_a_control_character_in_any_text_argument_and_put_it_on_record(monkeypatch):
    """The agent's tools and the MCP server's tools are these three. Tab and line breaks are ordinary text. A
    question or search text is refused before anything reads it. Each refusal is on the run's record."""
    import platform_tools

    monkeypatch.setattr(platform_tools, "select_schema_context", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read text that must be refused")))
    for bad in ("\x00", "\x1b[31m", "\x7f", "\x85", "\x0b", "\ud800"):
        tools, ledger = _tools(retriever=lambda *a, **k: (_ for _ in ()).throw(AssertionError("searched")))
        assert tools.find_tables(f"pump{bad} telemetry") == "REFUSED: the question contains a control character."
        assert tools.search_manuals(f"alarm{bad} limit") == "REFUSED: the search text contains a control character."
        assert tools.run_sql(OK_SQL.replace(" FROM", f"{bad}FROM")) == "REFUSED: the query contains a control character."
        assert tools.run_sql(OK_SQL.replace("LIMIT 2", f"AND t.sensor_id <> '{bad}' LIMIT 2")) == "REFUSED: the query contains a control character."
        refused = [e for e in ledger.audit if e.node == "question_input"]
        assert len(refused) == 4 and all(e.status.value == "REFUSED" and e.message.startswith("Not taken: ") for e in refused) and not ledger.halted
        assert "<passage" in tools.run_sql(OK_SQL), "an input refusal is not a security halt: the run goes on"
    monkeypatch.undo()
    tools, ledger = _tools()
    assert tools.find_tables("a " * 2001).startswith("REFUSED") and tools.search_manuals("a " * 2001).startswith("REFUSED") and tools.run_sql("x" * 20_001).startswith("REFUSED")
    assert [e.message[:22] for e in ledger.audit] == ["Not taken: the questio", "Not taken: the search ", "Not taken: the query i"]
    assert not tools.find_tables("pump\ttelemetry\r\n").startswith("REFUSED")
    assert "<passage" in tools.run_sql(OK_SQL.replace(" FROM", "\r\n\tFROM"))


DROP, STACKED_DELETE = "DROP TABLE SCADA.TELEMETRY_001", OK_SQL + ";{} DELETE FROM SCADA.TELEMETRY_001"


@pytest.mark.parametrize("forbidden", [DROP, DROP + "\x00", DROP + "\x0c", STACKED_DELETE.format(""), STACKED_DELETE.format("\x0c")])
def test_a_forbidden_statement_is_a_security_halt_with_or_without_a_control_character_in_it(forbidden):
    """Found by review: the control-character check ran first and turned `DROP TABLE ...` plus a NUL into a
    plain refusal, with no halt and no security event, and the next call returned rows. The syntax gate now
    reads the query first, so each of these ends as it did before the check existed (compared with main)."""
    tools, ledger = _tools()
    reply = tools.run_sql(forbidden)
    assert reply.startswith("REFUSED: SECURITY: Forbidden") and "This run is over" in reply
    assert ledger.halted and [e.event_type for e in ledger.audit] == ["security"] and ledger.audit[0].detail.get("security_violation") is True
    assert tools.run_sql(OK_SQL).startswith("REFUSED: SECURITY"), "the run is over: a fair query after it is refused too"


@pytest.mark.parametrize("unreadable", [DROP + "\x1b[0m", STACKED_DELETE.format("\x00"), STACKED_DELETE.format("\x1b[0m")])
def test_a_statement_the_parser_cannot_read_for_its_control_character_is_refused_and_runs_nothing(unreadable):
    """These never were security halts: with the character where it is, the parser cannot tell what the statement
    is, on main as here. They are refused, nothing runs, and the refusal is on record."""
    ran = []
    tools, ledger = _tools(executor=lambda *a, **k: ran.append(a) or [])
    reply = tools.run_sql(unreadable)
    assert reply == "REFUSED: the query contains a control character." and not ran and not ledger.halted
    assert [e.node for e in ledger.audit if e.status and e.status.value == "REFUSED"] == ["sql_ast_parser", "question_input"]


def test_a_refusal_never_carries_terminal_escape_codes_or_the_query_back(monkeypatch):
    """Found by review: sqlglot underlines the token it could not parse with escape codes and quotes the query
    around it, and that went to the caller as the reason. The reason now says what and where, in plain text."""
    from gates import has_control_character, sql_ast_gate_node, without_control_characters
    from graph import run_query
    from schemas import new_state

    broken = "SELEC t.sensor_id FRM SCADA.TELEMETRY_028 WHERE (("
    reason = sql_ast_gate(broken, DEFAULT_CATALOG).reasons[0]
    assert reason.startswith("SQL failed to parse: ") and "Line 1" in reason and not has_control_character(reason) and "TELEMETRY_028" not in reason and "[4m" not in reason
    tools, _ = _tools()
    reply = tools.run_sql(broken)
    assert reply.startswith("REFUSED [sql_ast_parser]: SQL failed to parse") and not has_control_character(reply) and "TELEMETRY_028" not in reply
    out = run_query("sql: " + broken, _operator(), build_graph(AgentDeps()))
    assert "failed to parse" in out["refusal_reason"] and not has_control_character(out["refusal_reason"] + out["final_response"])
    # Whatever a gate says, by whatever route: control characters are taken out before it is a reason.
    import gates
    monkeypatch.setattr(gates, "sql_ast_gate", lambda sql, catalog: (_ for _ in ()).throw(ValueError("\x1b[4mhunter\x1b[0m\x00 2")))
    update = sql_ast_gate_node(new_state("q") | {"generated_sql": "SELECT 1"})
    assert update["refusal_reason"] == "[sql_ast_parser] Gate error (ValueError): hunter 2" and without_control_characters("a\tb\n") == "a\tb\n"
