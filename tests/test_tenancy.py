"""Partners on the MCP server. Simulated: the development identity provider and the local warehouse.

The property at the end is the one that matters: whatever one partner does, including using up every
allowance it has, nothing another partner is sent changes."""
import asyncio
import hashlib
import json

import pytest
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser

import mcp_server
from auth import IDP
from graph import AgentDeps
from schemas import DataDomain
from tenancy import Partner, PartnerLimits, PartnerRegistry, Tenancy

TELEMETRY = "SELECT t.sensor_id, t.value FROM SCADA.TELEMETRY_001 AS t WHERE t.reading_ts >= DATEADD(day, -7, CURRENT_TIMESTAMP()) LIMIT 5"
WORK_ORDERS = "SELECT w.work_order_id FROM MAINT.WORK_ORDERS_001 AS w WHERE w.opened_at >= DATEADD(day, -30, CURRENT_TIMESTAMP()) LIMIT 5"
DANA, FAY, EVE = "dana.ops@contoso.com", "fay.fin@contoso.com", "eve@elsewhere.example"
ROLES = {DANA: "Lakehouse.Operator", FAY: "Lakehouse.Finance", EVE: "Lakehouse.Operator"}


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


def acme(**over):
    return Partner(**({"partner_id": "acme", "principals": frozenset({DANA}), "tools": frozenset({"find_tables", "run_sql", "search_manuals"}),
                       "domains": frozenset({DataDomain.SCADA}), "calls_per_minute": 3, "calls_per_day": 10, "rows_per_day": 1000} | over))


def globex(**over):
    return Partner(**({"partner_id": "globex", "principals": frozenset({FAY}), "tools": frozenset({"find_tables", "run_sql"}),
                       "domains": frozenset({DataDomain.FINANCE, DataDomain.MAINTENANCE}), "calls_per_minute": 50, "calls_per_day": 500,
                       "rows_per_day": 10_000} | over))


def platform(partners, clock=None):
    records = []
    tenancy = Tenancy(PartnerRegistry(partners), PartnerLimits(clock or Clock()), records.append)
    verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    return mcp_server.build_server(AgentDeps(), verifier, tenancy), verifier, tenancy, records


def call(server, verifier, who, tool, **args):
    token = IDP.issue_user_token(who, f"oid-{who}", [ROLES[who]])

    async def run():
        access = await verifier.verify_token(token)
        reset = auth_context_var.set(AuthenticatedUser(access))
        try:
            result = await server.call_tool(tool, args)
        finally:
            auth_context_var.reset(reset)
        blocks = result.content if hasattr(result, "content") else result[0] if isinstance(result, tuple) else result
        return " ".join(getattr(b, "text", str(b)) for b in blocks)
    return asyncio.run(run())


def test_a_caller_with_a_valid_token_but_no_partner_gets_nothing():
    server, verifier, tenancy, records = platform([acme(), globex()])
    for tool, args in (("run_sql", {"sql": TELEMETRY}), ("find_tables", {"question": "pump telemetry"}), ("search_manuals", {"query": "bearing limit"})):
        reply = call(server, verifier, EVE, tool, **args)
        assert reply.startswith("REFUSED") and "passage" not in reply and "acme" not in reply and "globex" not in reply
    assert [r["outcome"] for r in records] == ["unregistered"] * 3 and {r["partner"] for r in records} == {"none"}
    # The same person on a server with no tenancy is an ordinary internal caller: nothing changed there.
    internal = mcp_server.build_server(AgentDeps(), verifier)
    assert '<passage id="row-1">' in call(internal, verifier, EVE, "run_sql", sql=TELEMETRY)


def test_a_grant_narrows_the_callers_role_and_never_widens_it():
    server, verifier, _, _ = platform([acme(), globex()])
    # Dana's role reads telemetry and maintenance. Acme was granted telemetry only.
    assert '<passage id="row-1">' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    hidden = call(server, verifier, DANA, "run_sql", sql=WORK_ORDERS)
    missing = call(server, verifier, DANA, "run_sql", sql=WORK_ORDERS.replace("WORK_ORDERS_001", "NO_SUCH_TABLE"))
    assert "REFUSED" in hidden and "passage" not in hidden
    assert hidden.replace("WORK_ORDERS_001", "X") == missing.replace("NO_SUCH_TABLE", "X"), "a table outside the grant must read like one that does not exist"
    assert "MAINT." not in call(server, verifier, DANA, "find_tables", question="open work orders by pump")
    # Globex was granted finance and maintenance, but telemetry is not in Fay's role or in the grant.
    assert "REFUSED" in call(server, verifier, FAY, "run_sql", sql=TELEMETRY)
    # A grant wider than the role gives nothing extra: finance is in no operator's role.
    wide, wide_verifier, _, _ = platform([acme(domains=frozenset(DataDomain))])
    assert "REFUSED" in call(wide, wide_verifier, DANA, "run_sql", sql="SELECT i.invoice_id FROM FIN.INVOICES_001 AS i LIMIT 5")
    assert "FIN." not in call(wide, wide_verifier, DANA, "find_tables", question="invoices by cost center")


def test_a_tool_that_was_not_granted_is_refused_and_costs_nothing():
    server, verifier, tenancy, records = platform([acme(), globex()])
    reply = call(server, verifier, FAY, "search_manuals", query="bearing temperature limit")
    assert reply.startswith("REFUSED") and "passage" not in reply
    assert records[-1]["outcome"] == "tool_not_granted" and tenancy.limits.usage(globex())["calls_today"] == 0


def test_calls_per_minute_and_per_day_are_held_and_recover_with_time():
    clock = Clock()
    server, verifier, tenancy, records = platform([acme(), globex()], clock)
    assert all('passage id="row-1"' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY) for _ in range(3))
    limited = call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    assert limited.startswith("REFUSED") and "try again in 60 seconds" in limited and "passage" not in limited
    for _ in range(20):                                       # knocking while refused must not extend the wait
        clock.now += 1
        call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    clock.now += 40
    assert 'passage id="row-1"' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    for _ in range(4):                                        # day allowance: 10 admitted calls in all
        clock.now += 61
        for _ in range(3):
            call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    assert tenancy.limits.usage(acme())["calls_today"] == 10
    clock.now += 120
    assert "daily call allowance" in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    clock.now += 86400
    assert 'passage id="row-1"' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)


def test_rows_are_metered_and_the_allowance_stops_further_calls():
    probe, probe_verifier, _, probed = platform([acme()])
    call(probe, probe_verifier, DANA, "run_sql", sql=TELEMETRY)
    each = probed[-1]["rows"]
    assert each >= 1
    server, verifier, tenancy, records = platform([acme(rows_per_day=each + 1, calls_per_minute=50)])
    assert 'passage id="row-1"' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    assert 'passage id="row-1"' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)      # over now, but it was under when it began
    assert tenancy.limits.usage(acme())["rows_today"] == 2 * each
    assert "daily row allowance" in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    assert [r.get("rows") for r in records if r["outcome"] == "ok"] == [each, each]


def test_the_record_of_a_call_says_who_and_what_and_never_the_request_itself():
    server, verifier, _, records = platform([acme()])
    call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    call(server, verifier, DANA, "run_sql", sql="DROP TABLE SCADA.TELEMETRY_001")
    assert [(r["partner"], r["tool"], r["outcome"]) for r in records] == [("acme", "run_sql", "ok"), ("acme", "run_sql", "refused")]
    written = json.dumps(records)
    assert "TELEMETRY_001" not in written and "DROP" not in written and DANA not in written
    assert all(len(r["trace_id"]) == 32 and r["caller"] for r in records)


def test_the_registry_refuses_ambiguous_or_malformed_partners():
    with pytest.raises(ValueError):
        PartnerRegistry([acme(), globex(principals=frozenset({FAY, DANA.upper()}))])    # one identity, two partners
    with pytest.raises(ValueError):
        PartnerRegistry([acme(), acme(principals=frozenset({FAY}))])
    for bad in ({"tools": frozenset({"run_sql", "drop_everything"})}, {"principals": frozenset()}, {"calls_per_day": -1}, {"partner_id": " "}):
        with pytest.raises(ValueError):
            acme(**bad)


SCRIPT = [("find_tables", {"question": "invoices by cost center"}), ("run_sql", {"sql": WORK_ORDERS}), ("run_sql", {"sql": TELEMETRY}),
          ("search_manuals", {"query": "bearing limit"}), ("run_sql", {"sql": "SELECT 1"}), ("find_tables", {"question": "work orders"})]
NOISE = [("run_sql", {"sql": TELEMETRY}), ("find_tables", {"question": "work orders and invoices"}), ("run_sql", {"sql": WORK_ORDERS}),
         ("run_sql", {"sql": "DROP TABLE FIN.INVOICES_001"}), ("search_manuals", {"query": "globex finance"})]


@pytest.mark.parametrize("noise_each_step", [0, 1, 7])
@pytest.mark.parametrize("noisy", [DANA, EVE])
def test_nothing_one_partner_does_changes_what_another_partner_is_sent(noise_each_step, noisy):
    """Globex runs the same calls on a quiet server and on one where another caller interleaves traffic, far past
    its own limits. Every reply Globex gets, and Globex's own usage, must be identical."""
    def run(noise):
        clock = Clock()
        server, verifier, tenancy, records = platform([acme(), globex()], clock)
        replies = []
        for tool, args in SCRIPT:
            for i in range(noise):
                n_tool, n_args = NOISE[i % len(NOISE)]
                call(server, verifier, noisy, n_tool, **n_args)
            replies.append(call(server, verifier, FAY, tool, **args))
            clock.now += 1
        mine = [(r["tool"], r["outcome"], r.get("rows")) for r in records if r["partner"] == "globex"]
        return replies, tenancy.limits.usage(globex()), mine

    quiet, busy = run(0), run(noise_each_step)
    assert quiet == busy
    assert any("passage" in reply for reply in quiet[0]) and any(reply.startswith("REFUSED") for reply in quiet[0])   # not vacuous
    assert not any("acme" in reply.lower() for reply in busy[0])


def test_the_tools_a_partner_reads_are_pinned_to_a_contract_version():
    """The names, parameters and descriptions are what a partner's agent is built against. If this fails you have
    changed that interface: decide whether partners need notice, then update the version and this fingerprint."""
    server = mcp_server.build_server(AgentDeps(), mcp_server.PlatformTokenVerifier(idp=IDP))
    tools = sorted(asyncio.run(server.list_tools()), key=lambda t: t.name)
    contract = [(t.name, t.description, {k: v.get("type") for k, v in t.input_schema["properties"].items()}, sorted(t.input_schema.get("required", []))) for t in tools]
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:16]
    assert (mcp_server.TOOL_CONTRACT_VERSION, fingerprint) == ("2026-12-15", "fc1904f23c81c801"), fingerprint


def test_partners_load_from_a_file_and_a_bad_file_stops_the_server(tmp_path):
    from tenancy import load_partners

    good = [{"partner_id": "acme", "principals": [DANA], "tools": ["run_sql"], "domains": [DataDomain.SCADA.value], "calls_per_minute": 2}]
    path = tmp_path / "partners.json"
    path.write_text(json.dumps(good))
    registry = load_partners(str(path))
    server = mcp_server.build_server(AgentDeps(), mcp_server.PlatformTokenVerifier(idp=IDP), Tenancy(registry, PartnerLimits(Clock()), lambda r: None))
    verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    assert 'passage id="row-1"' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    assert call(server, verifier, DANA, "find_tables", question="pumps").startswith("REFUSED")
    for bad in ([], {"partner_id": "acme"}, [good[0] | {"domains": ["EVERYTHING"]}], [good[0] | {"admin": True}],
                [{k: v for k, v in good[0].items() if k != "tools"}], good + good):
        path.write_text(json.dumps(bad))
        with pytest.raises((ValueError, KeyError, TypeError)):
            load_partners(str(path))
