"""One property, checked everywhere at once: nothing a caller sees depends on what is outside their role.

Three Claude Security findings on 2026-12-10 were instances of the same failure. A gate's verdict read the
words of tables the caller could not see; a table description named a foreign key into one; a retriever let
other domains' documents push the caller's own off the list. Each was fixed where it was found. This file
checks the class instead of the instances: it rewrites everything outside a caller's role (reworded, removed,
added to) and asserts that every surface the caller can reach returns exactly what it returned before.

A new surface that shows a caller something belongs in `_everything_the_caller_sees`.
"""

from typing import Any

import pytest

import quality_eval as qe
from graph import AgentDeps, build_graph, retrieve_for, run_query
from llm_agents import LLMSQLGenerator, select_schema_context
from local_warehouse import LocalWarehouse
from platform_tools import PlatformTools, RunLedger
from question_scope import question_scope_gate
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


def _audit(outcome: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(e.node, str(getattr(e.status, "value", e.status)), e.message) for e in outcome.get("audit_telemetry") or []]


def _everything_the_caller_sees(persona: str, catalog: Catalog, corpus: list[Passage]) -> dict[str, Any]:
    ctx = _ctx(persona)
    allowed = ctx.allowed_domains
    seen: dict[str, Any] = {}
    readable = {fqn for fqn, spec in REAL.tables.items() if spec.domain in allowed}
    own = [c.reference_sql for c in qe.CASES if c.expect == "rows"
           and {t.upper() for t in __import__("re").findall(r"(?:FROM|JOIN) ([A-Z_.0-9]+)", c.reference_sql)} <= readable][:6]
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

    # A request answered from documents, through the graph, with each retriever and with the default one.
    for name, retriever in {**retrievers, "keyword": None}.items():
        deps = AgentDeps(catalog=catalog, executor=warehouse, router=lambda q: Route.RAG, **({"retriever": retriever} if retriever else {}))
        for question in (DOCUMENT_QUESTION, "What is the bearing temperature alarm limit for pump P-101?"):
            outcome = run_query(question, ctx, build_graph(deps))
            seen["documents", name, question] = (str(outcome.get("gate_status")), outcome.get("refusal_reason"), outcome.get("final_response"), _audit(outcome))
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


def test_the_observations_are_not_all_refusals():
    """Found by review: every manual search in this file once came back refused, so no passage text was compared."""
    allowed = _ctx("dana").allowed_domains
    seen = _everything_the_caller_sees("dana", REAL, _passages(allowed, "base"))
    released = [key for key, value in seen.items() if key[0] == "search_manuals" and not str(value).startswith("REFUSED")]
    answered = [key for key, value in seen.items() if key[0] in ("graph", "documents") and "PASSED" in str(value[0])]
    enforced = [key for key, value in seen.items() if key[0] == "graph" and "question_scope" in str(value[1])]
    assert released and answered and enforced, (len(released), len(answered), len(enforced))
