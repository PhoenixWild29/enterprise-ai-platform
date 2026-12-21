import time
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from auth import *
from auth import IDP
from graph import *
from schemas import *
from gates import DEFAULT_CATALOG as CAT
import base64, json
import pytest
from gates import sql_ast_gate


def test_auth_and_graph():

    op = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]))
    fin = authenticate_user(IDP.issue_user_token("fay.fin@contoso.com", "oid-2", ["Lakehouse.Finance"]))
    svc = authenticate_service(TELEMETRY_SP_CLIENT_ID, TELEMETRY_SP_SECRET, "nightly_telemetry_rollup", "scheduled__2026-11-17T00:00:00+00:00")
    assert op.snowflake_user == "DANA.OPS@CONTOSO.COM" and op.snowflake_role == "OPS_ANALYST"
    assert svc.service_account_id and svc.airflow_dag_run_id and svc.snowflake_role == "SVC_TELEMETRY_ROLLUP_ROLE"
    print(svc.to_audit_event().detail)

    def denied(fn):
        try: fn()
        except AuthError as e: print("AUTH DENIED:", e); return True
        return False
    tok = IDP.issue_user_token("x@contoso.com", "o", ["Lakehouse.Operator"])
    h, p, s = tok.split(".")
    forged = base64.urlsafe_b64encode(json.dumps({"alg": "none"}).encode()).rstrip(b"=").decode() + "." + p + "."
    assert denied(lambda: authenticate_user(forged))
    assert denied(lambda: authenticate_user(tok[:-3] + "abc"))
    assert denied(lambda: authenticate_user(IDP.issue_user_token("x@c.com", "o", ["Lakehouse.Operator"], ttl=-5)))
    assert denied(lambda: authenticate_user(IDP.issue_user_token("x@c.com", "o", ["Nope"])))
    assert denied(lambda: authenticate_user(SimulatedEntraID().issue_user_token("x@c.com", "o", ["Lakehouse.Admin"])))
    assert denied(lambda: authenticate_service(TELEMETRY_SP_CLIENT_ID, "wrong", "nightly_telemetry_rollup", "r1"))
    assert denied(lambda: authenticate_service(TELEMETRY_SP_CLIENT_ID, TELEMETRY_SP_SECRET, "rogue_dag", "r1"))
    assert denied(lambda: authenticate_service(TELEMETRY_SP_CLIENT_ID, TELEMETRY_SP_SECRET, "nightly_telemetry_rollup", " "))
    # OBO token must not be accepted as a user token (audience)
    obo = IDP.acquire_token_on_behalf_of(tok, PLATFORM_CLIENT_ID, PLATFORM_CLIENT_SECRET, "session:role:OPS_ANALYST")
    assert denied(lambda: authenticate_user(obo))

    rls = apply_row_level_security("SELECT t.value FROM SCADA.TELEMETRY_001 t JOIN MAINT.EQUIPMENT e ON t.equipment_id = e.equipment_id WHERE t.reading_ts > '2026-01-01' LIMIT 5", op, CAT)
    print(rls); assert "T.USER_ID = CURRENT_USER()" in rls
    assert sql_ast_gate(rls).passed
    assert "CURRENT_USER" not in apply_row_level_security("SELECT value FROM SCADA.TELEMETRY_001 WHERE reading_ts > '2026-01-01' LIMIT 5", svc, CAT)

    app = build_graph()
    def run(q, ctx, g=app, **k):
        out = run_query(q, ctx, g, **k)
        path = [e.node for e in out["audit_telemetry"]]
        print(f"\n> {q!r}\n  [{out['gate_status']}] {' > '.join(path)}\n  {str(out['final_response'])[:230]}")
        return out

    o = run("What is the bearing temperature alarm limit for pump P-101?", op); assert o["gate_status"] == "PASSED" and o["route"] == Route.RAG
    o = run("List the latest telemetry readings", op); assert o["gate_status"] == "PASSED" and "CURRENT_USER()" in o["generated_sql"] and o["execution_results"]
    o = run("Why did the P-101 pump bearing fail?", op); assert o["gate_status"] == "PASSED" and o["route"] == Route.DIAGNOSTIC and o["execution_results"]
    o = run("sql: DROP TABLE SCADA.TELEMETRY_001", op); assert o["gate_status"] == "REFUSED" and any(e.event_type == "security" for e in o["audit_telemetry"]) and not o["execution_results"]
    o = run("sql: SELECT * FROM SCADA.TELEMETRY_001", op); assert o["gate_status"] == "REFUSED"
    o = run("sql: SELECT value FROM SCADA.TELEMETRY_001 WHERE reading_ts > '2026-01-01'", op); assert o["gate_status"] == "REFUSED" and "payload" in o["refusal_reason"]
    o = run("What is the capital of France?", op); assert o["gate_status"] == "REFUSED" and "thin_set" in o["refusal_reason"]
    o = run("total spend by cost center", op); assert o["gate_status"] == "REFUSED" and "SQL is empty" in o["refusal_reason"] and "FIN." not in o["refusal_reason"]
    o = run("total spend by cost center", fin); assert o["gate_status"] == "PASSED"
    o = run("", op); assert o["gate_status"] == "REFUSED"
    o = run("List the latest telemetry readings", None); assert o["gate_status"] == "REFUSED" and o["audit_telemetry"][0].event_type == "security"
    o = run("List the latest telemetry readings", svc); assert o["gate_status"] == "PASSED" and "CURRENT_USER" not in o["generated_sql"]
    assert o["audit_telemetry"][0].detail["airflow_dag_run_id"].startswith("scheduled__")
    o = run("list work orders", svc); assert o["gate_status"] == "REFUSED"
    exp_ctx = op.model_copy(update={"expires_at": op.expires_at.replace(year=2020)})
    o = run("list work orders", exp_ctx); assert o["gate_status"] == "REFUSED"

    # citation failure -> HITL (user), refusal (service)
    def bad_synth(q, passages):
        return "Pump is fine, trust me.", [Citation(passage_id=passages[0].passage_id, snippet="this text was fabricated by the model and is long")]
    bad = AgentDeps(synthesizer=bad_synth)
    o = run("What is the bearing temperature alarm limit for pump P-101?", op, build_graph(bad)); assert o["gate_status"] == "HITL_REVIEW"
    o = run("List the latest telemetry readings", svc, build_graph(bad)); assert o["gate_status"] == "REFUSED"

    # interrupt-based HITL
    g = build_graph(bad, checkpointer=InMemorySaver())
    for approved, reviewer, want in ((True, "lead@contoso.com", "PASSED"), (False, "lead@contoso.com", "REFUSED"), (True, "", "REFUSED")):
        tid = f"t-{approved}-{reviewer}"
        o = run_query("What is the bearing temperature alarm limit for pump P-101?", op, g, thread_id=tid)
        assert "__interrupt__" in o, o.keys()
        print("\nINTERRUPT:", o["__interrupt__"][0].value["ticket"], o["__interrupt__"][0].value["reason"][:80])
        o = g.invoke(Command(resume={"approved": approved, "reviewer": reviewer}), config={"configurable": {"thread_id": tid}})
        print("  resumed ->", o["gate_status"], "|", str(o["final_response"])[:90]); assert o["gate_status"] == want
    print("\nALL OK")


NOT_A_QUESTION = [("x" * 4001, "longer than 4000 characters"), ("readings\x00 at pad 001", "control character"), ("readings \x1b[31m at pad 001", "control character"),
                    ("readings\x7f at pad 001", "control character"), ("readings\x85 at pad 001", "control character"), ("readings\ud800 at pad 001", "control character")]


def _never(what):
    def called(*args, **kwargs):
        raise AssertionError(f"the {what} was given a question that must be refused on entry")
    return called


@pytest.mark.parametrize("question, why", NOT_A_QUESTION)
def test_an_oversized_question_or_one_with_a_control_character_is_refused_before_anything_reads_it(question, why):
    """Held in the workflow's first node, below every door, so an entry point that calls the workflow directly is
    held too. No router, model, retriever, gate or warehouse is reached, and the reason does not repeat the text."""
    deps = AgentDeps(router=_never("router"), sql_generator=_never("SQL model"), retriever=_never("retriever"), executor=_never("warehouse"),
                     synthesizer=_never("synthesizer"))
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]))
    for run in (lambda: run_query(question, ctx, build_graph(deps)),
                lambda: build_graph(deps).invoke(new_state(question) | {"auth_context": ctx.model_dump(mode="json")}, config={"configurable": {"thread_id": "t"}})):
        out = run()
        assert out["gate_status"] is GateStatus.REFUSED and out["refusal_reason"].startswith("[question_input] ") and why in out["refusal_reason"]
        assert [(e.node, e.event_type) for e in out["audit_telemetry"]] == [("auth_gate", "auth"), ("question_input", "security"), ("refusal", "output")]
        assert not out["execution_results"]
        assert "pad 001" not in out["final_response"] and "xxxx" not in out["final_response"]


@pytest.mark.parametrize("tail", ["\x00", "\x0c", " -- " + "x" * 4000])
def test_a_forbidden_statement_refused_on_entry_is_still_on_record_as_a_security_event(tail):
    """Found by review: `sql: DROP TABLE ...` was a security event from the syntax gate. With a control character
    or padding added it is now refused earlier, and the record must not be weaker for that."""
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]))
    plain = run_query("sql: DROP TABLE SCADA.TELEMETRY_001", ctx, build_graph(AgentDeps()))
    early = run_query("sql: DROP TABLE SCADA.TELEMETRY_001" + tail, ctx, build_graph(AgentDeps()))
    for out in (plain, early):
        assert out["gate_status"] is GateStatus.REFUSED and not out["execution_results"]
        security = [e for e in out["audit_telemetry"] if e.event_type == "security"]
        assert len(security) == 1 and security[0].status is GateStatus.REFUSED and security[0].detail.get("security_violation") is True
    assert "SECURITY" in plain["refusal_reason"] and early["refusal_reason"].startswith("[question_input] ")


def test_a_question_that_is_not_text_is_refused_and_nothing_raises():
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]))
    for not_text in (None, 5, b"readings", ["readings"]):
        out = run_query(not_text, ctx, build_graph(AgentDeps(router=_never("router"))))
        assert out["refusal_reason"] == "[question_input] The question is not text."


def test_a_question_at_the_limit_or_with_ordinary_line_breaks_is_read_and_sign_in_is_still_checked_first():
    routed = []
    deps = AgentDeps(router=lambda query: routed.append(query) or Route.REFUSE)
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]))
    for fair in ("x" * 4000, "readings\tat pad 001\r\nfor the last day\n", "caf\u00e9 \u65e5\u672c pad 001"):
        assert "question_input" not in str(run_query(fair, ctx, build_graph(deps))["refusal_reason"])
    assert len(routed) == 3
    unsigned = run_query("readings\x00", None, build_graph(deps))
    assert unsigned["refusal_reason"].startswith("[auth_gate]") and len(routed) == 3


def test_every_entry_point_shares_the_one_question_limit():
    import a2a_agent
    import agentcore_app
    import gates
    import main
    import platform_tools

    limit = gates.MAX_QUESTION_CHARS
    assert limit == 4000 == a2a_agent.MAX_QUESTION == platform_tools.MAX_TEXT_CHARS
    for model, field in ((main.QueryRequest, "query"), (main.JobQueryRequest, "query"), (agentcore_app.Invocation, "prompt")):
        assert [m.max_length for m in model.model_fields[field].metadata if hasattr(m, "max_length")] == [limit]
    assert gates.question_input_problem(None) and gates.question_input_problem("pad 001") is None
