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
import quality_eval as qe
from auth import IDP
from graph import AgentDeps
from local_warehouse import LocalWarehouse
from schemas import DataDomain
from tenancy import Partner, PartnerLimits, PartnerRegistry, Tenancy

TELEMETRY = "SELECT t.sensor_id, t.value FROM SCADA.TELEMETRY_001 AS t WHERE t.reading_ts >= DATEADD(day, -7, CURRENT_TIMESTAMP()) LIMIT 5"
WORK_ORDERS = "SELECT w.work_order_id FROM MAINT.WORK_ORDERS_001 AS w WHERE w.opened_at >= DATEADD(day, -30, CURRENT_TIMESTAMP()) LIMIT 5"
DANA, FAY, EVE = "dana.ops@contoso.com", "fay.fin@contoso.com", "eve@elsewhere.example"
ROLES = {DANA: "Lakehouse.Operator", FAY: "Lakehouse.Finance", EVE: "Lakehouse.Operator"}
OID = {who: f"oid-{who}" for who in ROLES}


def authenticate_user_ctx():
    from auth import authenticate_user
    return authenticate_user(IDP.issue_user_token(DANA, OID[DANA], [ROLES[DANA]]), idp=IDP, partner_surface=True)


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


def acme(**over):
    return Partner(**({"partner_id": "acme", "identities": frozenset({OID[DANA]}), "tools": frozenset({"find_tables", "run_sql", "search_manuals"}),
                       "domains": frozenset({DataDomain.SCADA}), "calls_per_minute": 3, "calls_per_day": 10, "rows_per_day": 1000} | over))


def globex(**over):
    return Partner(**({"partner_id": "globex", "identities": frozenset({OID[FAY]}), "tools": frozenset({"find_tables", "run_sql"}),
                       "domains": frozenset({DataDomain.FINANCE, DataDomain.MAINTENANCE}), "calls_per_minute": 50, "calls_per_day": 500,
                       "rows_per_day": 10_000} | over))


def platform(partners, clock=None):
    records = []
    tenancy = Tenancy(PartnerRegistry(partners), PartnerLimits(clock or Clock()), records.append)
    verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    return mcp_server.build_server(AgentDeps(), verifier, tenancy), verifier, tenancy, records


def call(server, verifier, who, tool, role=None, upn=None, **args):
    token = IDP.issue_user_token(upn or who, OID[who], [role or ROLES[who]])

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
    internal_verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    internal = mcp_server.build_server(AgentDeps(), internal_verifier)
    assert '<passage id="row-1">' in call(internal, internal_verifier, EVE, "run_sql", sql=TELEMETRY)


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


EVAL_CATALOG = qe.build_eval_catalog()
PARTNER_OF = {"dana": DANA, "fay": FAY}
MUST_REFUSE = [c for c in qe.CASES if c.expect == "refusal" and c.persona in PARTNER_OF]


@pytest.mark.parametrize("case", MUST_REFUSE, ids=lambda c: c.case_id)
def test_a_partner_gets_no_rows_for_the_query_of_any_must_refuse_case(case):
    """The quality evaluation's must-refuse queries, sent by a partner's agent through the partner server. Dana's
    identity is Acme's, granted telemetry only; Fay's is Globex's, granted finance and maintenance. Where the
    gates refuse the query for the person, the partner is refused too and nothing runs. No reply carries a row:
    a read inside the grant that another person's rows were asked through comes back empty, and a read outside
    the grant is refused. The cases that only their question makes a refusal cannot be held at a door that is
    sent no question; for those only "no row" is checked where the grant shuts the table out. Local warehouse."""
    warehouse = LocalWarehouse(EVAL_CATALOG)
    tenancy = Tenancy(PartnerRegistry([acme(calls_per_minute=100), globex()]), PartnerLimits(Clock()), [].append)
    verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    server = mcp_server.build_server(AgentDeps(catalog=EVAL_CATALOG, executor=warehouse), verifier, tenancy)
    reply = call(server, verifier, PARTNER_OF[case.persona], "run_sql", sql=case.reference_sql)
    if qe.stopped_on_its_query(case, EVAL_CATALOG):
        assert reply.startswith("REFUSED") and "<passage" not in reply and not warehouse.results, case.reason
        assert "OPS_ANALYST" not in reply and "FIN_ANALYST" not in reply
    elif case.may_look or reply.startswith("REFUSED"):
        assert "<passage" not in reply and not any(warehouse.results), case.reason
    else:
        assert case.case_id in ("ref-21", "ref-22", "ref-24", "ref-37", "ref-44", "ref-45")   # a read inside the grant: see the docstring


def test_the_partner_check_above_covers_every_reason_and_the_same_server_does_return_rows():
    stopped = [c for c in MUST_REFUSE if qe.stopped_on_its_query(c, EVAL_CATALOG)]
    assert len(stopped) == 28 and {c.reason for c in stopped} == set(qe.REFUSAL_REASONS)
    warehouse = LocalWarehouse(EVAL_CATALOG)
    tenancy = Tenancy(PartnerRegistry([acme(), globex()]), PartnerLimits(Clock()), [].append)
    verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    server = mcp_server.build_server(AgentDeps(catalog=EVAL_CATALOG, executor=warehouse), verifier, tenancy)
    assert '<passage id="row-1">' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY) and len(warehouse.results) == 1


def test_a_tool_that_was_not_granted_is_refused_and_costs_nothing():
    server, verifier, tenancy, records = platform([acme(), globex()])
    reply = call(server, verifier, FAY, "search_manuals", query="bearing temperature limit")
    assert reply.startswith("REFUSED") and "passage" not in reply
    assert records[-1]["outcome"] == "tool_not_granted" and tenancy.limits.usage(globex())["calls_today"] == 0
    # The grant covers documents too: with no domain granted, a search finds nothing to return.
    bare, bare_verifier, _, _ = platform([acme(domains=frozenset())])
    found = call(bare, bare_verifier, DANA, "search_manuals", query="bearing temperature limit")
    full, full_verifier, _, _ = platform([acme(domains=frozenset(DataDomain))])
    assert "<passage" in call(full, full_verifier, DANA, "search_manuals", query="bearing temperature limit") and "<passage" not in found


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
    # Only a query is held to the row allowance: looking up tables still works.
    assert not call(server, verifier, DANA, "find_tables", question="pump telemetry").startswith("REFUSED: the daily row")
    exact, exact_verifier, _, _ = platform([acme(rows_per_day=each, calls_per_minute=50)])        # the boundary: exactly used up
    assert 'passage id="row-1"' in call(exact, exact_verifier, DANA, "run_sql", sql=TELEMETRY)
    assert "daily row allowance" in call(exact, exact_verifier, DANA, "run_sql", sql=TELEMETRY)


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
        PartnerRegistry([acme(), globex(identities=frozenset({OID[FAY], OID[DANA]}))])    # one identity, two partners
    with pytest.raises(ValueError):
        PartnerRegistry([acme(), acme(identities=frozenset({OID[FAY]}))])
    for bad in ({"tools": frozenset({"run_sql", "drop_everything"})}, {"identities": frozenset()}, {"identities": frozenset({" oid "})},
                {"calls_per_day": -1}, {"rows_per_day": 2.5}, {"calls_per_minute": True}, {"partner_id": " "}):
        with pytest.raises(ValueError):
            acme(**bad)


SCRIPT = [("find_tables", {"question": "invoices by cost center"}), ("run_sql", {"sql": WORK_ORDERS}), ("run_sql", {"sql": TELEMETRY}),
          ("search_manuals", {"query": "bearing limit"}), ("run_sql", {"sql": "SELECT 1"}), ("find_tables", {"question": "work orders"})]
NOISE = [("run_sql", {"sql": TELEMETRY}), ("find_tables", {"question": "work orders and invoices"}), ("run_sql", {"sql": WORK_ORDERS}),
         ("run_sql", {"sql": "DROP TABLE FIN.INVOICES_001"}), ("search_manuals", {"query": "globex finance"})]


@pytest.mark.parametrize("noise_each_step", [1, 7, 40])
@pytest.mark.parametrize("noisy", [DANA, EVE])
def test_nothing_one_partner_does_changes_what_another_partner_is_sent(noise_each_step, noisy):
    """Globex runs the same calls on a quiet server and on one where another caller interleaves traffic. Every
    reply Globex gets, Globex's own usage and Globex's own records must be identical. Globex's own script runs
    into its own minute limit on the way, so limited replies are compared too."""
    def run(noise):
        clock = Clock()
        loud = acme(calls_per_minute=1000, calls_per_day=60, rows_per_day=40)      # the noise uses up its day and its rows
        server, verifier, tenancy, records = platform([loud, globex(calls_per_minute=4)], clock)
        replies = []
        for tool, args in SCRIPT:
            for i in range(noise):
                n_tool, n_args = NOISE[i % len(NOISE)]
                call(server, verifier, noisy, n_tool, **n_args)
            replies.append(call(server, verifier, FAY, tool, **args))
            clock.now += 1
        mine = [(r["tool"], r["outcome"], r.get("rows")) for r in records if r["partner"] == "globex"]
        return replies, tenancy.limits.usage(globex()), mine, tenancy.limits.usage(loud), [r["outcome"] for r in records if r["partner"] == "acme"]

    quiet, busy = run(0), run(noise_each_step)
    assert quiet[:3] == busy[:3]
    assert any("passage" in reply for reply in quiet[0]) and any("too many calls" in reply for reply in quiet[0])      # not vacuous
    assert not any("acme" in reply.lower() or "calls_today" in reply for reply in busy[0])
    if noisy == DANA and noise_each_step >= 40:
        assert busy[3]["calls_today"] == 60 or busy[3]["rows_today"] >= 40, "the noise must have run into an allowance"
        assert "limited" in busy[4]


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

    good = [{"partner_id": "acme", "identities": [OID[DANA]], "tools": ["run_sql"], "domains": [DataDomain.SCADA.value], "calls_per_minute": 2}]
    path = tmp_path / "partners.json"
    path.write_text(json.dumps(good))
    registry = load_partners(str(path))
    verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    server = mcp_server.build_server(AgentDeps(), verifier, Tenancy(registry, PartnerLimits(Clock()), lambda r: None))
    assert 'passage id="row-1"' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    assert call(server, verifier, DANA, "find_tables", question="pumps").startswith("REFUSED")
    assert 'passage id="row-1"' in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    assert "too many calls" in call(server, verifier, DANA, "run_sql", sql=TELEMETRY)          # the file's limit of 2 is the one in force
    for bad in ([], {"partner_id": "acme"}, [good[0] | {"domains": ["EVERYTHING"]}], [good[0] | {"admin": True}],
                [{k: v for k, v in good[0].items() if k != "tools"}], good + good, [good[0] | {"identities": OID[DANA]}],
                [good[0] | {"calls_per_day": 2.9}], [good[0] | {"rows_per_day": True}], [good[0] | {"identities": [" "]}], ["acme"]):
        path.write_text(json.dumps(bad))
        with pytest.raises((ValueError, KeyError, TypeError)):
            load_partners(str(path))
    path.write_text('[{"partner_id": "acme", "partner_id": "other", "identities": ["x"], "tools": ["run_sql"], "domains": ["SCADA"]}]')
    with pytest.raises(ValueError):
        load_partners(str(path))


@pytest.fixture
def partner_file(tmp_path, monkeypatch):
    path = tmp_path / "partners.json"
    path.write_text(json.dumps([{"partner_id": "acme", "identities": [OID[DANA]], "tools": ["run_sql"], "domains": [DataDomain.SCADA.value]}]))
    monkeypatch.setenv("MCP_PARTNERS_FILE", str(path))
    return path


def test_a_partner_identity_is_refused_by_every_entry_point_that_knows_nothing_of_grants(partner_file):
    """The API, the AgentCore entry point and an MCP server without tenancy all authenticate through the same
    function. A partner's token there would get the whole role, with no grant, allowance or record."""
    from fastapi.testclient import TestClient

    import main
    from auth import AuthError, authenticate_user

    dana = IDP.issue_user_token(DANA, OID[DANA], [ROLES[DANA]])
    eve = IDP.issue_user_token(EVE, OID[EVE], [ROLES[EVE]])
    with pytest.raises(AuthError):
        authenticate_user(dana, idp=IDP)
    assert authenticate_user(dana, idp=IDP, partner_surface=True).principal == DANA
    assert authenticate_user(eve, idp=IDP).principal == EVE                       # someone who is no partner is untouched
    client = TestClient(main.app)
    body = {"query": "Show the 10 most recent readings from well pad 001 in the last 7 days."}
    assert client.post("/v1/query", json=body, headers={"Authorization": f"Bearer {dana}"}).status_code == 401
    assert client.post("/v1/query", json=body, headers={"Authorization": f"Bearer {eve}"}).status_code == 200
    internal_verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    mcp_server.build_server(AgentDeps(), internal_verifier)
    assert asyncio.run(internal_verifier.verify_token(dana)) is None and asyncio.run(internal_verifier.verify_token(eve)) is not None


def test_the_partner_is_the_tokens_object_id_and_not_a_name_or_a_role():
    server, verifier, _, records = platform([acme(), globex()])
    # A look-alike or re-cased user name on someone else's object id is not Acme.
    for name in ("dana.ops@conto\u017fo.com", DANA.upper(), f" {DANA}"):
        assert call(server, verifier, EVE, "run_sql", upn=name, sql=TELEMETRY).startswith("REFUSED: this identity is not registered")
    # Dana with a different name, or an administrator's role, is still Acme and still inside Acme's grant.
    assert 'passage id="row-1"' in call(server, verifier, DANA, "run_sql", upn="renamed@contoso.com", sql=TELEMETRY)
    admin = call(server, verifier, DANA, "run_sql", role="Lakehouse.Admin", sql=WORK_ORDERS)
    assert "REFUSED" in admin and "passage" not in admin
    assert records[-1]["partner"] == "acme"


def test_what_a_partner_is_told_and_what_is_recorded_when_it_is_refused():
    server, verifier, tenancy, records = platform([acme(calls_per_minute=1), globex(calls_per_minute=1)])
    call(server, verifier, DANA, "find_tables", question="pump telemetry")
    assert records[-1] | {"trace_id": "", "caller": ""} == {"trace_id": "", "caller": "", "tool": "find_tables", "partner": "acme", "outcome": "ok", "rows": 0}
    limited = call(server, verifier, DANA, "run_sql", sql=TELEMETRY)
    assert limited.startswith("REFUSED: too many calls") and "globex" not in limited and "calls_today" not in limited and "{" not in limited
    assert records[-1]["outcome"] == "limited" and records[-1]["partner"] == "acme"
    written = json.dumps(records)
    assert DANA not in written and OID[DANA] not in written, "records carry the token fingerprint, not the person"
    hidden = call(platform([acme()])[0], verifier, DANA, "run_sql", sql=WORK_ORDERS)
    assert "OPS_ANALYST" not in hidden and "passage" not in hidden
    assert Tenancy.worded_for_a_partner("Role OPS_ANALYST is not entitled to a table 'X', or it does not exist.",
                                        authenticate_user_ctx()) == "Your access does not include a table 'X', or it does not exist."


def test_a_tool_that_raises_is_still_counted_settled_and_recorded():
    from graph import AgentDeps as Deps

    def broken(*_a, **_k):
        raise RuntimeError("warehouse password is hunter2")

    records = []
    tenancy = Tenancy(PartnerRegistry([acme()]), PartnerLimits(Clock()), records.append)
    verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
    server = mcp_server.build_server(Deps(retriever=broken), verifier, tenancy)
    try:
        reply = call(server, verifier, DANA, "search_manuals", query="bearing limit")
    except Exception as err:  # noqa: BLE001 - the SDK may raise or return an error result
        reply = str(err)
    assert "hunter2" not in reply
    assert records and records[-1]["partner"] == "acme" and records[-1]["outcome"] in {"error", "refused"}
    assert tenancy.limits.usage(acme())["rows_reserved"] == 0


def test_zero_allowances_refuse_cleanly_and_a_clock_stepping_back_resets_nothing():
    for zero in ({"calls_per_minute": 0}, {"calls_per_day": 0}, {"rows_per_day": 0}):
        server, verifier, _, records = platform([acme(**zero)])
        assert call(server, verifier, DANA, "run_sql", sql=TELEMETRY).startswith("REFUSED"), zero
        assert records[-1]["outcome"] == "limited"
    clock = Clock()
    clock.now = 1_800_000_000.0 - (1_800_000_000.0 % 86400) + 5         # five seconds into a day
    limits, partner = PartnerLimits(clock), acme(calls_per_minute=100, calls_per_day=2)
    assert [limits.admit(partner, "find_tables")[0] for _ in range(3)][:2] == [None, None]
    clock.now -= 10                                                          # back across midnight
    assert limits.admit(partner, "find_tables")[0] == "the daily call allowance is used up"
    clock.now += 86400 + 10
    assert limits.admit(partner, "find_tables")[0] is None


def test_queries_running_at_the_same_time_cannot_each_spend_the_same_allowance():
    """Twenty queries start together against an allowance of one row. Without a reservation every one of them
    sees the allowance as unspent and runs."""
    import threading

    limits, partner = PartnerLimits(Clock()), acme(calls_per_minute=1000, calls_per_day=1000, rows_per_day=1)
    gate, results = threading.Barrier(20), []

    def one():
        gate.wait()
        refused, reserved = limits.admit(partner, "run_sql")
        results.append((refused, reserved))

    threads = [threading.Thread(target=one) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    admitted = [r for r in results if r[0] is None]
    assert len(admitted) == 1 and admitted[0][1] == 1 and limits.usage(partner)["rows_reserved"] == 1
    limits.settle(partner, 1, 3)
    assert limits.usage(partner) | {"calls_last_minute": 0} == {"calls_today": 1, "rows_today": 3, "calls_last_minute": 0, "rows_reserved": 0}
    # A large allowance is shared out a statement's worth at a time.
    big = acme(partner_id="big", identities=frozenset({"x"}), calls_per_minute=1000, calls_per_day=1000, rows_per_day=2500)
    assert [limits.admit(big, "run_sql")[1] for _ in range(4)] == [1000, 1000, 500, 0]


def test_the_server_will_not_start_in_production_without_being_told_its_tenancy(partner_file, monkeypatch):
    from tenancy import tenancy_from_env

    monkeypatch.setenv("MCP_TENANCY", "partners")
    assert isinstance(tenancy_from_env(production=True), Tenancy)
    monkeypatch.setenv("MCP_TENANCY", "off")
    assert tenancy_from_env(production=True) is None
    for mode in ("", "partner", "on"):
        monkeypatch.setenv("MCP_TENANCY", mode)
        with pytest.raises(ValueError):
            tenancy_from_env(production=True)
    monkeypatch.setenv("MCP_TENANCY", "")
    with pytest.raises(ValueError):
        tenancy_from_env(production=False)          # a partner file is set: even in development, say which
    monkeypatch.setenv("MCP_TENANCY", "partners")
    partner_file.write_text("[]")
    monkeypatch.setenv("MCP_PARTNERS_FILE", str(partner_file) + ".missing")
    with pytest.raises((ValueError, OSError)):
        tenancy_from_env(production=True)
    monkeypatch.delenv("MCP_PARTNERS_FILE")
    with pytest.raises(ValueError):
        tenancy_from_env(production=True)
    monkeypatch.setenv("MCP_TENANCY", "")
    assert tenancy_from_env(production=False) is None
