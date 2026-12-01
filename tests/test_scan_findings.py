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
from auth import AuthContext, AuthError, AuthPath, authenticate_service, authorize_sql, loggable
from gates import DEFAULT_CATALOG, payload_safety_gate, sql_ast_gate
from graph import AgentDeps
from platform_tools import PlatformTools, RunLedger
from schemas import DataDomain

REAL_HIDDEN = "FIN.LEDGER_000"       # exists, but not for an operator
NOT_REAL = "FIN.PAYROLL_2026"        # does not exist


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
        text = " ".join(a.reasons)
        assert "POSTED_AT" not in text.upper().replace("P.POSTED_AT", "") and "FINANCE" not in text.upper()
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

    def ask(sql: str) -> str:
        deps = AgentDeps(question_scope="off")
        return PlatformTools(deps, RunLedger(query="how many rows are there", ctx=ctx, trace_id="t-1")).run_sql(sql)

    for real, fake in zip(_probes(REAL_HIDDEN), _probes(NOT_REAL), strict=True):
        assert ask(real).replace(REAL_HIDDEN, "T") == ask(fake).replace(NOT_REAL, "T")
        assert "REFUSED" in ask(real)


def test_the_api_says_the_same_thing_for_both():
    client = TestClient(main.app)
    token = client.post("/v1/dev/token", json={"upn": "dana.ops@contoso.com", "role": "Lakehouse.Operator"})
    assert token.status_code == 200, token.text
    headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
    for real, fake in zip(_probes(REAL_HIDDEN), _probes(NOT_REAL), strict=True):
        a = client.post("/v1/query", json={"query": f"sql: {real}"}, headers=headers).json()
        b = client.post("/v1/query", json={"query": f"sql: {fake}"}, headers=headers).json()
        assert a["status"] == b["status"] == "REFUSED"
        assert a["refusal_reason"].replace(REAL_HIDDEN, "T") == b["refusal_reason"].replace(NOT_REAL, "T")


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
    for field in ("client_id", "airflow_dag_id", "airflow_dag_run_id"):
        for bad in (FORGED, "a b", "a\tb", "", "x" * 201):
            with pytest.raises(ValidationError):
                main.JobQueryRequest(**(ok | {field: bad}))
    client = TestClient(main.app)
    assert client.post("/v1/jobs/query", json=ok | {"airflow_dag_id": FORGED}).status_code == 422
