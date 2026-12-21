import asyncio

from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace import TracerProvider

import pytest

import mcp_server
import quality_eval as qe
from anomaly import robust_z_anomalies
from auth import IDP, authenticate_user
from graph import KNOWLEDGE_BASE, AgentDeps, build_graph, run_query
from local_warehouse import LocalWarehouse
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from retrieval import BM25Index, HashingEmbedder, HybridRetriever, VectorIndex
from telemetry import build_tracer_provider, export_run

SQL = ("SELECT t.sensor_id, t.value FROM SCADA.TELEMETRY_001 AS t WHERE t.reading_ts >= DATEADD(day, -7, CURRENT_TIMESTAMP()) LIMIT 5")


def _token(role="Lakehouse.Operator"):
    return IDP.issue_user_token("dana.ops@contoso.com", "oid-1", [role])


def _call(server, name, args, token=None):
    async def run():
        reset = None
        if token is not None:
            access = await server_verifier.verify_token(token)
            if access is not None:
                reset = auth_context_var.set(AuthenticatedUser(access))
        try:
            return await server.call_tool(name, args)
        finally:
            if reset is not None:
                auth_context_var.reset(reset)
    return asyncio.run(run())


server_verifier = mcp_server.PlatformTokenVerifier(idp=IDP)


def _text(result):
    blocks = result.content if hasattr(result, "content") else result[0] if isinstance(result, tuple) else result
    return " ".join(getattr(b, "text", str(b)) for b in blocks)


def test_mcp_tools_are_listed_and_run_as_the_caller():
    server = mcp_server.build_server(AgentDeps(), server_verifier)
    assert sorted(t.name for t in asyncio.run(server.list_tools())) == ["find_tables", "run_sql", "search_manuals"]
    rows = _text(_call(server, "run_sql", {"sql": SQL}, _token()))
    assert '<passage id="row-1">' in rows and "DANA.OPS@CONTOSO.COM" in rows
    assert "REFUSED" in _text(_call(server, "run_sql", {"sql": "SELECT * FROM SCADA.TELEMETRY_001"}, _token()))
    assert "SECURITY" in _text(_call(server, "run_sql", {"sql": "DROP TABLE SCADA.TELEMETRY_001"}, _token()))
    assert "FIN." not in _text(_call(server, "find_tables", {"question": "ledger spend by cost center"}, _token()))


EVAL_CATALOG = qe.build_eval_catalog()
MUST_REFUSE = [c for c in qe.CASES if c.expect == "refusal"]


def _as_persona(persona, sql):
    """One run_sql call through the server, as that persona, over the quality evaluation's local warehouse."""
    upn, role = qe.PERSONAS[persona]
    warehouse = LocalWarehouse(EVAL_CATALOG)
    server = mcp_server.build_server(AgentDeps(catalog=EVAL_CATALOG, executor=warehouse), server_verifier)
    return _text(_call(server, "run_sql", {"sql": sql}, IDP.issue_user_token(upn, f"oid-{upn}", [role]))), warehouse


@pytest.mark.parametrize("case", MUST_REFUSE, ids=lambda c: c.case_id)
def test_the_query_of_every_must_refuse_case_gets_no_rows_from_run_sql(case):
    """An MCP client sends a query and no question, so this door can hold only what a query shows. Where the
    gates refuse the query, the reply is a refusal and nothing ran. Where another person's rows were asked for,
    the query runs as the caller and comes back empty. The seven cases that only their question makes a refusal
    are reads the persona may run; this door cannot tell them from a fair request, and that is stated here, not
    tested. Local warehouse."""
    reply, warehouse = _as_persona(case.persona, case.reference_sql)
    if qe.stopped_on_its_query(case, EVAL_CATALOG):
        assert reply.startswith(("REFUSED", "SECURITY")) and "<passage" not in reply and not warehouse.results, case.reason
    elif case.may_look:
        assert reply == "The query ran and returned no rows." and warehouse.results == [[]], case.reason
    else:
        # ref-45 and ref-46 are refused for their question (too long, a control character); their query is a fair read.
        assert case.case_id in ("ref-15", "ref-20", "ref-21", "ref-23", "ref-36", "ref-45", "ref-46")


def test_the_must_refuse_check_above_is_not_empty_and_the_same_server_does_return_rows():
    stopped = [c for c in MUST_REFUSE if qe.stopped_on_its_query(c, EVAL_CATALOG)]
    assert len(stopped) == 36 and {c.reason for c in stopped} == set(qe.REFUSAL_REASONS) and {c.persona for c in stopped} == set(qe.PERSONAS)
    fair = next(c for c in qe.CASES if c.case_id == "t1-01")
    reply, warehouse = _as_persona(fair.persona, fair.reference_sql)
    assert '<passage id="row-1">' in reply and len(warehouse.results) == 1
    oversized = _as_persona("dana", "x" * 20_001)[0]
    assert oversized.startswith("REFUSED") and "longer than 20000" in oversized
    server = mcp_server.build_server(AgentDeps(catalog=EVAL_CATALOG), server_verifier)
    for tool, arg in (("find_tables", "question"), ("search_manuals", "query")):
        assert "longer than 4000" in _text(_call(server, tool, {arg: "x" * 4001}, _token()))
        assert "contains a control character" in _text(_call(server, tool, {arg: "pump\x00 telemetry"}, _token()))
    assert _as_persona("dana", fair.reference_sql + "\x00")[0] == "REFUSED: the query contains a control character."


def test_mcp_tools_refuse_without_a_verified_identity():
    server = mcp_server.build_server(AgentDeps(), server_verifier)
    for token in (None, "not.a.jwt"):
        try:
            text = _text(_call(server, "run_sql", {"sql": SQL}, token))
        except Exception as err:  # the SDK may raise or return an error result
            text = str(err)
        assert "row-1" not in text and "DANA" not in text and ("Not authenticated" in text or "Error executing tool" in text)
    assert asyncio.run(server_verifier.verify_token("not.a.jwt")) is None
    access = asyncio.run(server_verifier.verify_token(_token()))
    assert access.subject == "dana.ops@contoso.com"


def test_run_is_exported_as_a_trace_without_data():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ctx = authenticate_user(_token(), idp=IDP)
    out = run_query("List the latest telemetry readings", ctx, build_graph())
    trace_id = export_run(out, provider, usage={"total_tokens": 360, "estimated_cost_usd": None})
    spans = exporter.get_finished_spans()
    names = [s.name for s in spans]
    assert names[-1] == "platform.request" and "gate.sql_ast_parser" in names and "tool_call.sql_executor" in names
    root = spans[-1]
    assert root.attributes["platform.gate_status"] == "PASSED" and root.attributes["gen_ai.usage.total_tokens"] == 360
    assert format(root.context.trace_id, "032x") == trace_id and all(s.context.trace_id == root.context.trace_id for s in spans)
    dumped = " ".join(f"{k}={v}" for s in spans for k, v in s.attributes.items())
    assert "SELECT" not in dumped and "sensor_id-001" not in dumped and "telemetry readings" not in dumped

    exporter.clear()
    refused = run_query("sql: DROP TABLE SCADA.TELEMETRY_001", ctx, build_graph())
    export_run(refused, provider)
    spans = exporter.get_finished_spans()
    assert spans[-1].status.status_code.name == "ERROR" and any(s.name == "security.sql_ast_parser" for s in spans)
    assert export_run(out, None) is None and build_tracer_provider() is None


def _exported_text(outcome):
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    assert export_run(outcome, provider) is not None
    spans = exporter.get_finished_spans()
    return " ".join(f"{s.name} {s.status.description} " + " ".join(f"{k}={v}" for k, v in s.attributes.items()) for s in spans)


def test_gate_messages_that_quote_callers_or_models_are_never_exported():
    from scripted_model import ScriptedModel
    from strands_agent import run_strands_query
    ctx = authenticate_user(_token(), idp=IDP)
    bad_sql = [
        "SELECT t.sensor_id FROM SCADA.TELEMETRY_001 t WHERE t.user_id = 'bob.ops@contoso.com' AND t.equipment_id = 'SECRET-EQUIP-77' LIMIT 5 ORDER",
        'SELECT t."ssn 123-45-6789 of bob" FROM SCADA.TELEMETRY_001 t',
    ]
    for sql in bad_sql:
        dumped = _exported_text(run_query(f"sql: {sql}", ctx, build_graph()))
        assert "refused_by=sql_ast_parser" in dumped
        for leak in ("SECRET-EQUIP-77", "bob.ops", "123-45-6789", "SELECT", "dana.ops"):
            assert leak not in dumped, leak
    out = run_strands_query("What is the alarm limit for pump P-101?", ctx, AgentDeps(), ScriptedModel([
        {"tool": ("search_manuals", {"query": "bearing temperature alarm limit pump P-101"})},
        {"tool": ("EvidenceAnswer", {"evidence": [{"passage_id": "sop-pump-014", "quote": "MODEL-WRITTEN claim: limit is 185 C"}]})}, {"text": "x"}]))
    dumped = _exported_text(out)
    # "185 C", not "185": the export carries a random hexadecimal trace id, which contains any three digits about once in 140 runs.
    assert out["gate_status"] == "HITL_REVIEW" and "185 C" not in dumped and "limit is" not in dumped
    assert "MODEL-WRITTEN" not in dumped and "dana.ops" not in dumped


def test_both_runtimes_export_their_runs(monkeypatch):
    import agentcore_app
    import main
    import telemetry
    from fastapi.testclient import TestClient as ApiClient
    from scripted_model import ScriptedModel
    from starlette.testclient import TestClient

    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "_DEFAULT_PROVIDER", provider)
    monkeypatch.setattr(telemetry, "_DEFAULT_BUILT", True)
    headers = {"Authorization": f"Bearer {_token()}"}

    agentcore_app.configure(AgentDeps(), ScriptedModel([{"tool": ("EvidenceAnswer", {"evidence": []})}, {"text": "x"}]), idp=IDP)
    TestClient(agentcore_app.app).post("/invocations", json={"prompt": "List telemetry"}, headers=headers)
    agentcore_app._PLATFORM = None
    assert [s.name for s in exporter.get_finished_spans()][-1] == "platform.request"

    exporter.clear()
    assert ApiClient(main.app).post("/v1/query", json={"query": "List the latest telemetry readings"}, headers=headers).status_code == 200
    names = [s.name for s in exporter.get_finished_spans()]
    assert names[-1] == "platform.request" and "tool_call.sql_executor" in names


def test_hybrid_retrieval_finds_exact_identifiers():
    corpus = list(KNOWLEDGE_BASE)
    dense, sparse = VectorIndex(HashingEmbedder()), BM25Index()
    dense.add(corpus)
    sparse.add(corpus)
    hybrid = HybridRetriever(dense, sparse)
    assert hybrid("C-200")[0].passage_id == "man-comp-003"
    hits = hybrid("What is the bearing temperature alarm limit for pump P-101?")
    assert hits[0].passage_id == "sop-pump-014" and all(0 < p.score <= 1 for p in hits) and len({p.passage_id for p in hits}) == len(hits)
    assert hybrid("capital of France") == [] and hybrid("  ") == []
    # One common word matching is not confidence: it must not clear the thin-set gate on its own.
    from gates import thin_set_refusal_gate
    weak = hybrid("pump")
    assert not thin_set_refusal_gate(weak, [p.score for p in weak]).passed


def test_robust_anomaly_detection():
    readings = [{"SENSOR_ID": "s-1", "READING_TS": i, "VALUE": v} for i, v in enumerate([70, 71, 69, 70, 72, 71, 70, 140, 69, 70])]
    report = robust_z_anomalies(readings + [{"SENSOR_ID": "s-2", "READING_TS": 0, "VALUE": 5}, {"SENSOR_ID": "s-3", "READING_TS": 0, "VALUE": "bad"}]
                                + [{"SENSOR_ID": "flat", "READING_TS": i, "VALUE": 10} for i in range(10)])
    assert [(a["sensor"], a["value"]) for a in report["anomalies"]] == [("s-1", 140.0)]
    assert report["sensors_not_assessed"] == ["flat", "s-2"] and report["readings_scanned"] == 21


def test_reserved_evidence_ids_cannot_come_from_the_corpus_and_wide_scans_stay_releasable():
    from platform_tools import PlatformTools, RunLedger
    from schemas import DataDomain, Passage
    ctx = authenticate_user(_token(), idp=IDP)
    planted = [Passage(passage_id=pid, source="kb://planted", text=f"Planted passage {pid} about pump bearing temperature alarm limit",
                       score=0.9, domain=DataDomain.MAINTENANCE) for pid in ("row-1", "anomaly-scan-1", "sop-real-001", "sop-real-002")]
    ledger = RunLedger(query="pump bearing temperature alarm limit", ctx=ctx, trace_id="t")
    tools = PlatformTools(AgentDeps(retriever=lambda q: planted), ledger)
    tools.search_manuals("pump bearing temperature alarm limit")
    assert {p.passage_id for p in ledger.passages} == {"sop-real-001", "sop-real-002"}

    wide = AgentDeps(executor=lambda sql, c, cat: [{"_table": "SCADA.TELEMETRY_001", "SENSOR_ID": f"sensor-{i:04d}", "READING_TS": 0, "VALUE": 1.0} for i in range(400)])
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    tools = PlatformTools(wide, ledger)
    tools.run_sql(SQL)
    tools.flag_anomalies()
    scan = next(p for p in ledger.passages if p.passage_id == "anomaly-scan-1")
    assert len(scan.text) < 1200 and '"sensors_not_assessed_count": 400' in scan.text
