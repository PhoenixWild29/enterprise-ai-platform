"""platform_tools.py - The platform's gated tools, independent of any agent framework.

These are the only ways an agent can touch data. Each tool runs the same
fail-closed gates as the LangGraph workflow and writes what it did to a
per-request ledger. The Strands agent (strands_agent.py) and the MCP server
(mcp_server.py) both expose exactly these functions, so a tool behaves the
same whichever runtime calls it.
"""

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any

from anomaly import CUT_MARK, baseline_scan, robust_z_anomalies
from auth import AuthContext, apply_row_level_security, authorize_sql, log_failure, note_hidden_tables
from gates import (
    GATE_PAYLOAD,
    GATE_QUESTION_INPUT,
    MAX_QUESTION_CHARS,
    GATE_SQL_AST,
    GATE_THIN_SET,
    TOOL_SNOWFLAKE_QUERY,
    SQLSecurityError,
    check_result_columns,
    has_control_character,
    payload_safety_gate,
    sql_ast_gate,
    thin_set_refusal_gate,
    without_control_characters,
)
from graph import MAX_PASSAGES, AgentDeps, _rows_to_passages, retrieve_for
from llm_agents import MAX_SPAN_CHARS, as_data, describe_table, select_schema_context
from question_scope import GATE_QUESTION_SCOPE, check_scope, observe_scope
from schemas import AuditEvent, GateResult, GateStatus, Passage

logger = logging.getLogger("platform.tools")

MAX_ROWS_SHOWN = 20
MAX_ANOMALIES_CITED = 6
MAX_SENSORS_LISTED = 10
MAX_MACHINES_LISTED = 3
MAX_ECHO = 40  # characters of a sensor id or a time from a row that a scan report repeats
SCAN_SOURCE = "analysis://anomaly-scan"


MIN_NOTE = 120  # a note is cut to fit a passage forty characters at a time, and a word at a time once it is this short


def _dump(report: dict[str, Any]) -> str:
    # Text is kept as written, not as \uXXXX escapes, so a name counts as many characters here as where its length was capped.
    return json.dumps(report, sort_keys=True, default=str, ensure_ascii=False)


def _fit(report: dict[str, Any], shorten: Any) -> str:
    """The report as JSON no longer than a passage that can be released whole, cut down by `shorten` until it is.
    `shorten` must make it shorter every time. If it cannot, this raises: a loop that never ends, or a passage
    nobody can cite, would both be worse than the tool saying it failed."""
    text = _dump(report)
    while len(text) > MAX_SPAN_CHARS:
        shorten(report)
        shorter = _dump(report)
        if len(shorter) >= len(text):
            raise ValueError("A scan report could not be cut to a size that can be released.")
        text = shorter
    return text


def _shorten_note(report: dict[str, Any]) -> None:
    """Cut the note back by about forty characters, at a word, and mark it as cut so half a number is never read as a whole one."""
    note = report.get("note", "").removesuffix(CUT_MARK)
    report["note"] = note[:max(MIN_NOTE, len(note) - 40)].rsplit(" ", 1)[0] + CUT_MARK


# Evidence ids the tools mint themselves. A corpus passage may not use one.
_RESERVED_EVIDENCE_ID = re.compile(r"^(?:row-\d+|anomaly-scan-\d+)$")
REFUSED = "REFUSED"


# The same limits as the HTTP API and the payload gate, applied before any tool does work with the text.
MAX_SQL_CHARS = 20_000
MAX_TEXT_CHARS = MAX_QUESTION_CHARS   # one limit for a question, wherever it is asked (gates.question_input_problem)
MAX_TABLES_OFFERED = 24  # per find_tables call; two searches of about ten tables each fit whole
MAX_THIN_SEARCHES = 2   # manual searches in a row that may come back with too little before the tool stops searching
TABLES_HINT = "The manuals hold procedures and limits. A count, list, total or reading comes from tables: use find_tables, then run_sql."
SEARCH_EXHAUSTED = "the last two searches of the manuals found too little, so this one was not run. Do not search them again for this request. " + TABLES_HINT


@dataclass
class RunLedger:
    """Everything one request retrieved, ran and decided. The final answer
    may only cite evidence recorded here."""

    query: str
    ctx: AuthContext
    trace_id: str
    passages: list[Passage] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    executed_sql: list[str] = field(default_factory=list)
    result_sets: list[list[dict[str, Any]]] = field(default_factory=list)  # the rows of each statement, in the order they ran
    audit: list[AuditEvent] = field(default_factory=list)
    halted: str | None = None  # set by a security violation: the run ends REFUSED whatever happens next
    tool_calls: int = 0
    document_ids: set[str] = field(default_factory=set)  # passages that came from the document corpus
    anomaly_scans: int = 0  # scan passages minted so far, for their ids; only the latest scan's passages stay citable
    thin_searches: int = 0  # manual searches in a row that found too little; at MAX_THIN_SEARCHES the tool stops looking

    def record(self, node: str, event_type: str, message: str, status: GateStatus | None = None, **detail: Any) -> None:
        self.audit.append(AuditEvent(node=node, event_type=event_type, status=status, message=message, detail=detail))  # type: ignore[arg-type]

    def record_gate(self, result: GateResult) -> None:
        self.record(result.gate, "gate", "; ".join(result.reasons) or "passed", result.status, **result.details)

    def add_passages(self, passages: list[Passage]) -> None:
        known = {p.passage_id for p in self.passages}
        self.passages.extend(p for p in passages if p.passage_id not in known)


class PlatformTools:
    def __init__(self, deps: AgentDeps, ledger: RunLedger) -> None:
        self._deps = deps
        self._ledger = ledger
        self._lock = threading.Lock()  # one tool at a time: a halt is seen by every later call

    def _entitled_passages(self, query: str) -> list[Passage]:
        found = retrieve_for(self._deps.retriever, query, self._ledger.ctx.allowed_domains)
        entitled = [
            p for p in found
            if p.domain is not None and p.domain in self._ledger.ctx.allowed_domains
            and not _RESERVED_EVIDENCE_ID.match(p.passage_id) and p.source != SCAN_SOURCE
        ]
        return sorted(entitled, key=lambda p: p.score, reverse=True)[:MAX_PASSAGES]

    def documents_relevant_to_question(self) -> set[str]:
        """Ids of the documents that clear the thin-set gate for the question
        the caller actually asked. The agent chooses its own search strings;
        only passages in this set may be released as an answer."""
        try:
            passages = self._entitled_passages(self._ledger.query)
        except Exception as err:  # noqa: BLE001 - an outage releases nothing
            log_failure(logger, "retriever.failed", err)
            return set()
        gate = thin_set_refusal_gate(passages, [p.score for p in passages])
        return {p.passage_id for p in passages} if gate.passed else set()

    def _not_taken(self, why: str) -> str:
        """Refuse a tool's text argument for its size or its characters, and put that on the run's record."""
        self._ledger.record(GATE_QUESTION_INPUT, "gate", "Not taken: " + why, GateStatus.REFUSED)
        return f"{REFUSED}: {why}"

    # -- discovery ----------------------------------------------------------

    def find_tables(self, question: str) -> str:
        """Tables relevant to a question that the caller is entitled to query."""
        ledger = self._ledger
        if len(question) > MAX_TEXT_CHARS:
            return self._not_taken(f"the question is longer than {MAX_TEXT_CHARS} characters.")
        if has_control_character(question):
            return self._not_taken("the question contains a control character.")
        # The agent words its own search, and its wording can leave out the one phrase that names the table
        # ("the tri-county night crew", "business unit 013"). Measured on 2026-12-11: every answerable question
        # the agent gave up on was one where its search had not been offered the table. So the request as the
        # caller wrote it is searched too, and its tables come first.
        found = [
            select_schema_context(text[:MAX_TEXT_CHARS], self._deps.catalog, allowed_domains=ledger.ctx.allowed_domains) if text.strip() else []
            for text in (ledger.query, question)
        ]
        # Taken in turn, the caller's first, so neither search can crowd the other out of the list.
        tables, seen = [], set()
        for rank in range(max(len(found[0]), len(found[1]))):
            for hits in found:
                if rank < len(hits) and hits[rank].fqn not in seen:
                    seen.add(hits[rank].fqn)
                    tables.append(hits[rank])
        tables = tables[:MAX_TABLES_OFFERED]
        ledger.record("find_tables", "tool_call", f"{len(tables)} table(s) offered", tables=[t.fqn for t in tables])
        if not tables:
            return "No governed tables match that question for your role."
        visible = frozenset(self._deps.catalog.visible_to(ledger.ctx.allowed_domains).tables)
        return "\n".join(f"- {describe_table(t, visible)}" for t in tables)

    # -- documents ----------------------------------------------------------

    def search_manuals(self, query: str) -> str:
        """Retrieve passages from manuals and procedures. Returns nothing
        usable unless the evidence clears the thin-set gate."""
        ledger = self._ledger
        if len(query) > MAX_TEXT_CHARS:
            return self._not_taken(f"the search text is longer than {MAX_TEXT_CHARS} characters.")
        if has_control_character(query):
            return self._not_taken("the search text contains a control character.")
        if ledger.halted:
            return f"{REFUSED}: {ledger.halted}"
        if ledger.thin_searches >= MAX_THIN_SEARCHES:
            # Measured on 2026-12-11: an agent asked for a count by site spent six of its eight tool calls
            # rewording a search the manuals could not answer, and had none left for the query.
            ledger.record(GATE_THIN_SET, "gate", "Not searched: the last two searches in this run found too little", GateStatus.REFUSED)
            return f"{REFUSED}: {SEARCH_EXHAUSTED}"
        try:
            passages = self._entitled_passages(query)
        except Exception as err:  # noqa: BLE001 - an outage is a refusal, not a crash
            log_failure(logger, "retriever.failed", err)
            ledger.record("search_manuals", "tool_call", f"Retrieval failed ({type(err).__name__})", GateStatus.REFUSED)
            return f"{REFUSED}: evidence retrieval is unavailable."
        gate = thin_set_refusal_gate(passages, [p.score for p in passages])
        ledger.record_gate(gate)
        if not gate.passed:
            ledger.thin_searches += 1
            return f"{REFUSED} [{GATE_THIN_SET}]: " + " ".join(gate.reasons) + " Do not answer from memory. " + TABLES_HINT
        ledger.thin_searches = 0   # the count is of thin results in a row: a search that finds something starts it again
        ledger.add_passages(passages)
        ledger.document_ids.update(p.passage_id for p in passages)
        return "\n".join(f'<passage id="{as_data(p.passage_id)}">{as_data(p.text)}</passage>' for p in passages)

    # -- warehouse ----------------------------------------------------------

    def run_sql(self, sql: str) -> str:
        """Run one read-only SELECT through every SQL gate, as the caller."""
        if len(sql) > MAX_SQL_CHARS:  # before anything parses it: parsing is the expensive part
            return self._not_taken(f"the query is longer than {MAX_SQL_CHARS} characters.")
        with self._lock:
            return self._run_sql(sql)

    def _run_sql(self, sql: str) -> str:
        ledger, catalog = self._ledger, self._deps.catalog
        if ledger.halted:
            return f"{REFUSED}: {ledger.halted}"
        try:
            # What these two gates say goes back to the caller, so they see only the caller's tables.
            note_hidden_tables(sql, ledger.ctx, catalog)
            visible = catalog.visible_to(ledger.ctx.allowed_domains)
            ast = sql_ast_gate(sql, visible)
            ledger.record_gate(ast)
            # After the syntax gate, not before it: a forbidden statement with a control character in it is still
            # a security violation that ends the run, as it was before this check existed. Tab and line breaks
            # are fine in a query; nothing else below a space is, in a string literal or out of one.
            if has_control_character(sql):
                return self._not_taken("the query contains a control character.")
            if not ast.passed:
                return f"{REFUSED} [{GATE_SQL_AST}]: " + without_control_characters(" ".join(ast.reasons))
            payload = payload_safety_gate(
                {"tool_name": TOOL_SNOWFLAKE_QUERY, "arguments": {"sql": sql}, "principal": ledger.ctx.principal}, visible
            )
            ledger.record_gate(payload)
            if not payload.passed:
                return f"{REFUSED} [{GATE_PAYLOAD}]: " + " ".join(payload.reasons)
            authz = authorize_sql(sql, ledger.ctx, catalog)
            ledger.record_gate(authz)
            if not authz.passed:
                return f"{REFUSED} [authorization]: " + " ".join(authz.reasons)
            # The agent writes its own queries, but the question is the caller's and does not change.
            check = lambda: check_scope(ledger.query, sql, ledger.ctx, catalog, self._deps.scope_verifier)  # noqa: E731
            mode = self._deps.scope_mode_for(visible)
            if mode == "enforce":
                scope = check()
                ledger.record_gate(scope)
                if not scope.passed:
                    return f"{REFUSED} [{GATE_QUESTION_SCOPE}]: " + " ".join(scope.reasons)
            elif mode == "observe":
                ledger.audit.extend(observe_scope(check))
            secured = apply_row_level_security(sql, ledger.ctx, catalog)
        except SQLSecurityError as err:
            ledger.halted = f"SECURITY: {err}"
            ledger.record(GATE_SQL_AST, "security", ledger.halted, GateStatus.REFUSED, security_violation=True)
            return f"{REFUSED}: {ledger.halted} This run is over."
        except Exception as err:  # noqa: BLE001 - a crashing gate never passes
            ledger.record(GATE_SQL_AST, "gate", f"Gate error ({type(err).__name__})", GateStatus.REFUSED)
            return f"{REFUSED}: the query could not be validated."

        try:
            rows = self._deps.executor(secured, ledger.ctx, catalog)
            check_result_columns(secured, rows, catalog)
        except Exception as err:  # noqa: BLE001 - warehouse messages stay in the server log
            log_failure(logger, "executor.failed", err)
            ledger.record("sql_executor", "tool_call", f"Execution failed ({type(err).__name__})", GateStatus.REFUSED)
            return f"{REFUSED}: execution failed ({type(err).__name__})."

        offset = len(ledger.rows)
        evidence = [
            p.model_copy(update={"passage_id": f"row-{offset + i + 1}"}) for i, p in enumerate(_rows_to_passages(rows))
        ]
        ledger.rows.extend(rows)
        if any("VALUE" in row for row in rows):
            self._retire_scans()   # a scan made before these readings arrived no longer covers what was fetched
        ledger.result_sets.append(list(rows))
        ledger.executed_sql.append(secured)
        ledger.add_passages(evidence)
        ledger.record(
            "sql_executor", "tool_call", f"Executed query, {len(rows)} row(s)", GateStatus.PASSED,
            sql=secured, rls_applied=secured != sql, snowflake_role=ledger.ctx.snowflake_role,
        )
        if not rows:
            return "The query ran and returned no rows."
        shown = evidence[:MAX_ROWS_SHOWN]
        more = f"\n({len(evidence) - len(shown)} more rows recorded as evidence.)" if len(evidence) > len(shown) else ""
        return "\n".join(f'<passage id="{p.passage_id}">{as_data(p.text)}</passage>' for p in shown) + more

    def flag_anomalies(self) -> str:
        """Run classical anomaly detection over the sensor readings already
        fetched in this request. The result is evidence that can be cited: one
        passage for the z-score report and, where baselines are loaded, one for
        the count of machines by status and one for each machine reported in
        full. Each is cut to fit the size that can be released whole.

        Readings of a machine the service holds a healthy baseline for are judged
        against that baseline, given what was driving the machine. Everything else
        gets the per-sensor z-score. The caller has no argument to choose with; what
        it fetched decides, and a fetch that leaves out what a baseline needs is
        reported as not assessed, never as healthy."""
        ledger = self._ledger
        readings = [r for r in ledger.rows if "VALUE" in r]
        if not readings:
            return "No sensor readings have been fetched yet. Run a telemetry query first."
        # A scan judges the readings fetched so far. Once there is a newer one, or a newer attempt failed, an older
        # verdict is about a shorter run and must not stay citable.
        self._retire_scans()
        try:
            machines, rest = baseline_scan(readings, self._deps.baselines) if self._deps.baselines else ([], readings)
            report = robust_z_anomalies(rest)
            report["anomaly_count"] = len(report["anomalies"])
            report["anomalies"] = report["anomalies"][:MAX_ANOMALIES_CITED]
            report["sensors_not_assessed_count"] = len(report["sensors_not_assessed"])
            report["sensors_not_assessed"] = [str(name)[:MAX_ECHO] for name in report["sensors_not_assessed"][:MAX_SENSORS_LISTED]]
            for anomaly in report["anomalies"]:   # a row's own text is repeated only up to a bound
                anomaly["sensor"], anomaly["time"] = str(anomaly["sensor"])[:MAX_ECHO], str(anomaly["time"])[:MAX_ECHO]
            # Evidence is released whole or not at all, so every part of a scan must fit in one releasable passage.
            # The parts are cut down until they do: fewer readings listed, fewer machines named, a shorter note.
            # Unassessed sensor names go before anomalous readings: the count of them stays, and a reading is the finding.
            texts = [_fit(report, lambda r: r["sensors_not_assessed"].pop() if r["sensors_not_assessed"] else r["anomalies"].pop())]
            if self._deps.baselines:
                order = ("alarm", "not assessed", "inconclusive", "no alarm")   # what most needs a person first; a clean verdict last
                machines.sort(key=lambda m: order.index(m["status"]))
                unlisted = machines[MAX_MACHINES_LISTED:]
                summary = {
                    "method": "readings against each machine's healthy baseline, given the recent history of its driving sensor",
                    "machines_with_baseline": len(machines),
                    "status_counts": {status: sum(m["status"] == status for m in machines) for status in order},
                    "reported_in_full": [m["equipment"] for m in machines[:MAX_MACHINES_LISTED]],
                    "other_machines": [[m["equipment"], m["status"]] for m in unlisted[:MAX_SENSORS_LISTED]],   # worst first
                    # A row is matched to its machine's baseline by EQUIPMENT_ID. Without one the row gets the z-score only.
                    "readings_without_equipment_id": sum(r.get("EQUIPMENT_ID") is None for r in readings),
                }
                summary["other_machines_not_named"] = len(unlisted) - len(summary["other_machines"])

                def name_one_fewer(r: dict[str, Any]) -> None:
                    r["other_machines"].pop()
                    r["other_machines_not_named"] += 1

                texts.append(_fit(summary, name_one_fewer))
                texts += [_fit(dict(m), _shorten_note) for m in machines[:MAX_MACHINES_LISTED]]
            # Still inside the try: text that a passage cannot hold, or that cannot be shown, is a failed scan like any other.
            passages = [Passage(passage_id=f"anomaly-scan-{ledger.anomaly_scans + i}", source=SCAN_SOURCE, text=text, score=1.0)
                        for i, text in enumerate(texts, start=1)]
            shown = "\n".join(f'<passage id="{p.passage_id}">{as_data(p.text)}</passage>' for p in passages)
            shown.encode("utf-8")
        except Exception as err:  # noqa: BLE001 - a reading no detector can take in is a refusal, not a crash and not a clean result
            log_failure(logger, "flag_anomalies.failed", err)
            ledger.record("flag_anomalies", "tool_call", f"Detection failed ({type(err).__name__})", GateStatus.REFUSED)
            return f"{REFUSED}: anomaly detection failed on these readings ({type(err).__name__}). Nothing was judged."
        ledger.anomaly_scans += len(passages)
        ledger.add_passages(passages)
        alarms = sum(m["status"] == "alarm" for m in machines)
        ledger.record("flag_anomalies", "tool_call", f"{report['anomaly_count']} anomalous reading(s), {alarms} baseline alarm(s)", GateStatus.PASSED,
                      readings_fetched=len(readings), machines_with_baseline=len(machines), baseline_alarms=alarms)
        return shown

    def _retire_scans(self) -> None:
        self._ledger.passages[:] = [p for p in self._ledger.passages if p.source != SCAN_SOURCE]
