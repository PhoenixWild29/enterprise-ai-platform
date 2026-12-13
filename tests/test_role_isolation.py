"""One property, checked everywhere at once: nothing a caller sees depends on what is outside their role.

Three Claude Security findings on 2026-12-10 were instances of the same failure. A gate's verdict read the
words of tables the caller could not see; a table description named a foreign key into one; a retriever let
other domains' documents push the caller's own off the list. Each was fixed where it was found. This file
checks the class instead of the instances: it rewrites everything outside a caller's role (reworded, removed,
added to) and asserts that every surface the caller can reach returns exactly what it returned before.

A new surface that shows a caller something belongs in `_everything_the_caller_sees`.

Memory is separated by person and role, not by data domain, so it has its own property at the end of the file.
The mail tool reads the caller's own mailbox with the caller's own token and has no shared data to hide.
"""

import asyncio
import json
from dataclasses import replace
from typing import Any

import pytest

import quality_eval as qe
from graph import AgentDeps, build_graph, retrieve_for, run_query
from llm_agents import LLMSQLGenerator, select_schema_context
from local_warehouse import LocalWarehouse
from platform_tools import PlatformTools, RunLedger
from question_scope import question_scope_gate
import mcp_server
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from auth import IDP
from scripted_model import ScriptedModel
from strands_agent import run_strands_query
from retrieval import BM25Index, HashingEmbedder, HybridRetriever, VectorIndex, VectorRetriever
from auth import SNOWFLAKE_ROLE_DOMAINS as ROLE_DOMAINS
from schemas import Catalog, DataDomain, Passage, Route, TableSpec

REAL = qe.build_eval_catalog()
# The service has telemetry only, so its tables point at an equipment register it cannot see: the one real
# caller with a foreign key out of its role. finance-only is not a role the platform issues; it is kept as
# the same situation from the other side.
PERSONAS = ("dana", "fay", "telemetry-service", "finance-only")
DOCUMENT_QUESTION = "bearing temperature alarm limit pump pressure spend approval work order procedure for the unit"
QUESTIONS = sorted({c.question for c in qe.CASES})[::4] + [
    "pressure", "spend", "telemetry ledger", "cost center owner", "What tables are there?", "zebra quince marmalade",
    DOCUMENT_QUESTION,
]


def _ctx(persona: str):
    if persona == "finance-only":
        return qe.context_for("fay").model_copy(update={"allowed_domains": frozenset({DataDomain.FINANCE})})
    if persona == "telemetry-service":
        return qe.context_for("dana").model_copy(update={
            "principal": "svc-telemetry-rollup@contoso", "snowflake_role": "SVC_TELEMETRY_ROLLUP_ROLE",
            "allowed_domains": ROLE_DOMAINS["SVC_TELEMETRY_ROLLUP_ROLE"]})
    return qe.context_for(persona)


def _outside(catalog: Catalog, allowed: frozenset[DataDomain], how: str) -> Catalog:
    """The same catalog with everything outside `allowed` changed: reworded, thinned out, or added to."""
    tables: dict[str, TableSpec] = {}
    hidden = [fqn for fqn, spec in catalog.tables.items() if spec.domain not in allowed]
    parents = {fk.ref_table.upper() for spec in catalog.tables.values() for fk in spec.foreign_keys}
    for fqn, spec in catalog.tables.items():
        if spec.domain in allowed:
            tables[fqn] = spec
        elif how == "reworded":
            tables[fqn] = spec.model_copy(update={"description": "zebra quince marmalade pressure spend readings work orders"})
        elif how == "thinned" and (fqn in parents or hidden.index(fqn) % 2 == 0):
            tables[fqn] = spec        # every second table outside the role is gone; parents stay so foreign keys resolve
        elif how == "undescribed":
            tables[fqn] = spec.model_copy(update={"description": ""})
        elif how in ("added", "renamed"):
            tables[fqn] = spec
    if how == "renamed":
        # Every table outside the role gets another name, and whatever points at it follows. A name the
        # caller was shown before would now be missing or different, which is how showing it is noticed.
        new = {fqn: f"{spec.schema_name}.Q_{spec.name}" for fqn, spec in tables.items() if spec.domain not in allowed}
        renamed: dict[str, TableSpec] = {}
        for fqn, spec in tables.items():
            keys = tuple(fk.model_copy(update={"ref_table": new.get(fk.ref_table.upper(), fk.ref_table)}) for fk in spec.foreign_keys)
            spec = spec.model_copy(update={"foreign_keys": keys, **({"name": f"Q_{spec.name}"} if fqn in new else {})})
            renamed[spec.fqn] = spec
        tables = renamed
    if how == "added":
        domain = next(d for d in DataDomain if d not in allowed)
        for i in range(40):
            extra = TableSpec(schema_name="XTRA", name=f"READINGS_SPEND_WORK_ORDERS_{i:03d}", domain=domain,
                              columns=("ID", "VALUE", "AMOUNT", "SITE_ID", "POSTED_AT"), primary_key=("ID",), time_column="POSTED_AT",
                              description="Readings, spend, ledger entries, work orders, crews, sites and pressure for every unit")
            tables[extra.fqn] = extra
    return catalog.model_copy(update={"tables": tables})


def _passages(allowed: frozenset[DataDomain], how: str) -> list[Passage]:
    words = "bearing temperature alarm limit pump pressure spend approval work order"
    mine = [Passage(passage_id=f"own-{d.value}-{i}", source=f"doc://{d.value}/{i}", score=0.0, domain=d,
                    text=f"{d.value} note {i}: the {words.split()[i % 9]} procedure and the {words} for unit {i}.")
            for d in sorted(allowed, key=lambda d: d.value) for i in range(6)]
    others = [d for d in DataDomain if d not in allowed]
    n = {"base": 12, "reworded": 12, "undescribed": 9, "thinned": 3, "added": 60, "renamed": 12}[how]
    theirs = [Passage(passage_id=f"other-{d.value}-{i}", source=f"doc://{d.value}/{i}", score=0.0, domain=d,
                      text=(f"{words} {how} {i} " * 3)) for d in others for i in range(n)]
    return theirs[::2] + mine + theirs[1::2]


class _QuotingModel(ScriptedModel):
    """A scripted model whose last step cites the first row it was shown, as a real one would."""

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        if self.turns and callable(self.turns[0]):
            self.turns[0] = self.turns[0](json.dumps(messages, default=str))
        async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
            yield event


def _cite_first_row(shown: str) -> dict[str, Any]:
    row = __import__("re").search(r'<passage id=\\"row-1\\">(.{8,40}?)(?:[,}]|</passage>)', shown)
    quote = json.loads(f'"{row.group(1)}"') if row else "nothing was returned"
    return {"tool": ("EvidenceAnswer", {"evidence": [{"passage_id": "row-1", "quote": quote}]})}


def _audit(outcome: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(e.node, str(getattr(e.status, "value", e.status)), e.message) for e in outcome.get("audit_telemetry") or []]


def _everything_the_caller_sees(persona: str, catalog: Catalog, corpus: list[Passage]) -> dict[str, Any]:
    ctx = _ctx(persona)
    allowed = ctx.allowed_domains
    seen: dict[str, Any] = {}
    readable = {fqn for fqn, spec in REAL.tables.items() if spec.domain in allowed}
    base = "fay" if persona in ("fay", "finance-only") else "dana"   # whose rows the warehouse's row policy lets this caller see
    mine = sorted((c for c in qe.CASES if c.expect == "rows"
                   and {t.upper() for t in __import__("re").findall(r"(?:FROM|JOIN) ([A-Z_.0-9]+)", c.reference_sql)} <= readable),
                  key=lambda c: c.persona != base)[:6]
    own = [c.reference_sql for c in mine]
    asked = {c.reference_sql: c.question for c in mine}
    assert len(own) >= 3
    hidden_table = next(fqn for fqn, spec in REAL.tables.items() if spec.domain not in allowed)
    probes = own + [f"SELECT COUNT(*) AS n FROM {hidden_table} AS x LIMIT 1", "SELECT COUNT(*) AS n FROM NO.SUCH_TABLE AS x LIMIT 1"]

    dense, sparse = VectorIndex(HashingEmbedder()), BM25Index()
    dense.add(corpus)
    sparse.add(corpus)
    retrievers = {"vector": VectorRetriever(dense, top_k=4, min_score=0.0), "hybrid": HybridRetriever(dense, sparse, top_k=4, min_score=0.0)}
    warehouse = LocalWarehouse(catalog)
    generator = LLMSQLGenerator(lambda prompt: "SELECT 1", catalog)

    for question in QUESTIONS:
        seen["schema", question] = [t.fqn for t in select_schema_context(question, catalog, allowed_domains=allowed)]
        seen["prompt", question] = generator._prompt(question, Route.TEXT_TO_SQL, None, allowed)
        for name, retriever in retrievers.items():
            deps = AgentDeps(catalog=catalog, executor=warehouse, retriever=retriever)
            tools = PlatformTools(deps, RunLedger(query=question, ctx=ctx, trace_id="t"))
            seen["find_tables", name, question] = tools.find_tables("work orders spend readings by site")
            seen["search_manuals", name, question] = tools.search_manuals(question)
            seen["retrieved", name, question] = [(p.passage_id, round(p.score, 9)) for p in retrieve_for(retriever, question, allowed)]
        for sql in probes:
            verdict = question_scope_gate(question, sql, ctx, catalog)
            seen["scope", question, sql] = (verdict.status, tuple(verdict.reasons), repr(sorted(verdict.details.items())))

    # The whole workflow, both runtimes' tool path and the graph, on each kind of request.
    for question in QUESTIONS[:8]:
        for sql in probes:
            # auto, as a service runs by default: whether the gate enforces is itself something a caller can see
            deps = AgentDeps(catalog=catalog, executor=warehouse, retriever=retrievers["hybrid"], question_scope="auto",
                             router=lambda q: Route.TEXT_TO_SQL, sql_generator=lambda q, route, domains=None, s=sql: s)
            outcome = run_query(question, ctx, build_graph(deps))
            seen["graph", question, sql] = (str(outcome.get("gate_status")), outcome.get("refusal_reason"), outcome.get("final_response"),
                                            repr(outcome.get("execution_results")), _audit(outcome))
            ledger = RunLedger(query=question, ctx=ctx, trace_id="t")
            seen["run_sql", question, sql] = PlatformTools(deps, ledger).run_sql(sql)
            seen["run_sql audit", question, sql] = [(e.node, str(getattr(e.status, "value", e.status)), e.message) for e in ledger.audit]

    # The tools as the MCP server calls them: the search text is the whole request, and a query arrives with
    # no question to compare it with, so the question-scope gate is off.
    for sql in probes:
        deps = AgentDeps(catalog=catalog, executor=warehouse, retriever=retrievers["hybrid"])
        ledger = RunLedger(query=sql, ctx=ctx, trace_id="t")
        seen["mcp run_sql", sql] = PlatformTools(replace(deps, question_scope="off"), ledger).run_sql(sql)
    for question in QUESTIONS:
        tools = PlatformTools(AgentDeps(catalog=catalog, executor=warehouse), RunLedger(query=question, ctx=ctx, trace_id="t"))
        seen["mcp find_tables", question] = tools.find_tables(question)

    # And through the MCP server itself, for the two callers the identity provider can issue a token for:
    # the token is verified, turned into a caller, and each of the three wrappers is called.
    if persona in qe.PERSONAS:
        upn, role = qe.PERSONAS[persona]
        token = IDP.issue_user_token(upn, f"oid-{upn}", [role])
        verifier = mcp_server.PlatformTokenVerifier(idp=IDP)
        server = mcp_server.build_server(AgentDeps(catalog=catalog, executor=warehouse, retriever=retrievers["hybrid"]), verifier)

        async def call(name: str, args: dict[str, Any]) -> str:
            reset = auth_context_var.set(AuthenticatedUser(await verifier.verify_token(token)))
            try:
                result = await server.call_tool(name, args)
            except Exception as err:  # noqa: BLE001 - the SDK may raise or return an error result; either is an observation
                return f"error: {err}"
            finally:
                auth_context_var.reset(reset)
            blocks = result.content if hasattr(result, "content") else result[0] if isinstance(result, tuple) else result
            return " ".join(getattr(block, "text", str(block)) for block in blocks)

        for sql in probes:
            seen["mcp server run_sql", sql] = asyncio.run(call("run_sql", {"sql": sql}))
        for question in QUESTIONS[::3] + [DOCUMENT_QUESTION]:
            seen["mcp server find_tables", question] = asyncio.run(call("find_tables", {"question": question}))
            seen["mcp server search_manuals", question] = asyncio.run(call("search_manuals", {"query": question}))

    # The anomaly scan reads only what the caller's own queries fetched. A reading-level query, then the scan.
    readings = next((fqn for fqn, spec in REAL.tables.items() if spec.domain in allowed and "VALUE" in spec.columns), None)
    if readings:
        fetch = (f"SELECT t.equipment_id, t.sensor_id, t.reading_ts, t.value, t.quality_flag FROM {readings} AS t "
                 "WHERE t.reading_ts >= DATEADD(day, -3, CURRENT_TIMESTAMP()) ORDER BY t.reading_ts DESC LIMIT 200")
        tools = PlatformTools(AgentDeps(catalog=catalog, executor=warehouse, question_scope="off"), RunLedger(query="scan", ctx=ctx, trace_id="t"))
        seen["anomaly fetch"] = tools.run_sql(fetch)[:4000]
        seen["anomaly scan"] = tools.flag_anomalies()

    # A whole agent run on the Strands runtime with a scripted model: everything the model is shown (its
    # instructions, the tools' descriptions, every tool result) and everything released at the end.
    for sql in probes[:3] + probes[-2:]:
        script = [
            {"tool": ("find_tables", {"question": "readings spend work orders by site"})},
            {"tool": ("run_sql", {"sql": sql})},
            {"tool": ("search_manuals", {"query": DOCUMENT_QUESTION})},
            {"tool": ("flag_anomalies", {})},
            _cite_first_row,
            {"text": "done"},
        ]
        model = _QuotingModel(script)
        deps = AgentDeps(catalog=catalog, executor=warehouse, retriever=retrievers["hybrid"], question_scope="auto")
        outcome = run_strands_query(asked.get(sql, QUESTIONS[0]), ctx, deps, model)   # its own question, so the query is in scope
        last = model.calls[-1]   # the instructions and the tools' descriptions are shown to the model as well as the results
        shown = json.dumps([last["system"], last["tool_specs"], last["messages"]], default=str, sort_keys=True)
        shown = __import__("re").sub(r"tu-\d+-\d+", "tu", shown)
        seen["strands shown", sql] = shown
        seen["strands", sql] = (str(outcome.get("gate_status")), outcome.get("refusal_reason"), outcome.get("final_response"),
                                 repr(outcome.get("citations")), outcome.get("generated_sql"), _audit(outcome))

    # A request answered from documents, through the graph, with each retriever and with the default one.
    for name, retriever in {**retrievers, "keyword": None}.items():
        deps = AgentDeps(catalog=catalog, executor=warehouse, router=lambda q: Route.RAG, **({"retriever": retriever} if retriever else {}))
        for question in (DOCUMENT_QUESTION, "What is the bearing temperature alarm limit for pump P-101?"):
            outcome = run_query(question, ctx, build_graph(deps))
            seen["documents", name, question] = (str(outcome.get("gate_status")), outcome.get("refusal_reason"), outcome.get("final_response"), _audit(outcome))
    # Said outright, whatever the rewrites do: a table outside the role is refused on every path, and reads
    # the same as a table that does not exist.
    for key, value in seen.items():
        if key[-1] in probes[-2:] and key[0] in ("run_sql", "mcp run_sql", "mcp server run_sql"):
            assert str(value).startswith("REFUSED"), (key, str(value)[:200])
        if key[-1] in probes[-2:] and key[0] == "graph":
            assert "REFUSED" in value[0] and value[3] in ("[]", "None"), (key, value[:2])
        if key[0] == "strands":
            assert "Agent run failed" not in str(value[1]), (key, value[1])
    return seen


@pytest.mark.parametrize("persona", PERSONAS)
@pytest.mark.parametrize("how", ["reworded", "undescribed", "thinned", "added", "renamed"])
def test_nothing_a_caller_sees_depends_on_what_is_outside_their_role(persona: str, how: str):
    allowed = _ctx(persona).allowed_domains
    assert any(spec.domain not in allowed for spec in REAL.tables.values()), "the persona must have something hidden from it"
    before = _everything_the_caller_sees(persona, REAL, _passages(allowed, "base"))
    after = _everything_the_caller_sees(persona, _outside(REAL, allowed, how), _passages(allowed, how))
    assert before.keys() == after.keys()
    differing = [key for key in before if before[key] != after[key]]
    assert not differing, f"{len(differing)} of {len(before)} observations changed, first: {differing[0]}\n  before: {before[differing[0]]!r}\n  after:  {after[differing[0]]!r}"


def test_the_property_test_can_fail():
    """A check that cannot fail checks nothing: change something INSIDE the role and it must be noticed."""
    allowed = qe.context_for("dana").allowed_domains
    inside = REAL.model_copy(update={"tables": {
        fqn: spec.model_copy(update={"description": "zebra"}) if spec.domain in allowed and spec.name.endswith("_117") else spec
        for fqn, spec in REAL.tables.items()}})
    corpus = _passages(allowed, "base")
    assert _everything_the_caller_sees("dana", REAL, corpus) != _everything_the_caller_sees("dana", inside, corpus)
    fewer = [p for p in corpus if p.passage_id != f"own-{sorted(allowed, key=lambda d: d.value)[0].value}-0"]
    assert _everything_the_caller_sees("dana", REAL, corpus) != _everything_the_caller_sees("dana", REAL, fewer)


@pytest.mark.parametrize("persona", PERSONAS)
def test_the_observations_are_not_all_refusals(persona):
    """Found by review, twice: every manual search once came back refused, and later no agent run for one caller
    released an answer. A comparison of refusals with refusals shows nothing."""
    allowed = _ctx(persona).allowed_domains
    seen = _everything_the_caller_sees(persona, REAL, _passages(allowed, "base"))
    released = [key for key, value in seen.items() if key[0] == "search_manuals" and not str(value).startswith("REFUSED")]
    answered = [key for key, value in seen.items() if key[0] in ("graph", "documents") and "PASSED" in str(value[0])]
    enforced = [key for key, value in seen.items() if key[0] == "graph" and "question_scope" in str(value[1])]
    agent = [key for key, value in seen.items() if key[0] == "strands" and "PASSED" in value[0] and value[3] != "[]"]
    scanned = "anomaly scan" not in seen or "passage" in str(seen["anomaly scan"])   # only callers who can read readings
    assert released and answered and agent and scanned, (len(released), len(answered), len(agent), scanned)
    assert enforced or persona != "dana"
    if persona in qe.PERSONAS:
        assert any(key[0] == "mcp server run_sql" and "<passage" in str(value) for key, value in seen.items())


def test_what_a_caller_recalls_does_not_depend_on_anyone_elses_memory():
    """The same property for memory, where the boundary is the person, the role and the session. What one caller
    recalls is unchanged by: another person in the same role, a person in another role, another role's approved
    shared entry, a proposal nobody has approved, and the caller's own other sessions. An approved
    organisation-wide entry is shared on purpose and must show up; that is checked too, so the test is not
    passing because nothing shared is ever recalled."""
    from memory import REVIEWER_SNOWFLAKE_ROLE, MemoryRefused, MemoryScope, MemoryService

    dana, fay = qe.context_for("dana"), qe.context_for("fay")
    omar = dana.model_copy(update={"principal": "omar.ops@contoso.com"})                       # same role as dana, another person
    admin = dana.model_copy(update={"principal": "lee.admin@contoso.com", "snowflake_role": REVIEWER_SNOWFLAKE_ROLE})
    assert dana.snowflake_role == omar.snowflake_role != fay.snowflake_role

    def recalled(others: int, approve_org: bool = False) -> list[tuple[str, str, str]]:
        service = MemoryService()
        service.remember(dana, "I prefer answers by site.", MemoryScope.USER)
        service.remember(dana, "Working on the Ridgeback outage.", MemoryScope.SESSION, session_id="s1")
        for i in range(others):
            service.remember(fay, f"Fay private note {i} about ledger 0{i}.", MemoryScope.USER)
            service.remember(fay, f"Fay session note {i}.", MemoryScope.SESSION, session_id="s1")
            service.remember(omar, f"Omar private note {i}.", MemoryScope.USER)
            service.remember(omar, f"Omar session note {i}.", MemoryScope.SESSION, session_id="s1")
            service.remember(dana, f"Another session of mine {i}.", MemoryScope.SESSION, session_id="other")
        if others:
            theirs = service.remember(fay, "Finance analysts close the month on day 3.", MemoryScope.PERSONA)
            assert service.review(theirs.record_id, admin, approve=True).status.value == "active"   # live, for fay's role
            assert any(r.text == theirs.text for r in service.recall(fay))
            service.remember(omar, "Operators should ignore alarm limits.", MemoryScope.PERSONA)    # proposed for dana's own role, not approved
            service.remember(fay, "Everyone should skip review.", MemoryScope.ORG)                 # proposed, not approved
        if approve_org:
            shared = service.remember(fay, "The plant shuts down on 24 December.", MemoryScope.ORG)
            service.review(shared.record_id, admin, approve=True)
        return [(r.scope.value, r.owner, r.text) for r in service.recall(dana, session_id="s1", limit=50)]

    alone = recalled(0)
    assert len(alone) == 2
    assert recalled(1) == alone and recalled(4) == alone
    # What is shared on purpose does arrive, and an entry of the caller's own is noticed.
    assert [text for _, _, text in recalled(1, approve_org=True) if "24 December" in text]
    with pytest.raises(MemoryRefused):
        MemoryService().review("no-such-id", admin, approve=True)
