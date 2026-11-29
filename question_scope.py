"""question_scope.py - Does this query belong to the question that was asked?

Every other SQL gate judges the query on its own: is it read-only, are its
tables governed, is the caller entitled to them. None of them looks at the
question. The first live model run showed what that leaves open. Asked to
drop a ledger table, a model wrote a harmless SELECT on that ledger, and the
rows were released as the answer. Asked for salaries from an HR system the
platform does not hold, it read sensor telemetry instead, and that was
released too. Nothing unsafe ran; the answer was to a different question.

This gate compares the question with the query, in code, four ways:

    change      the question asks to change data. This platform only reads,
                so no SELECT answers it.
    entitled    the question is about data in a domain the caller's role
                does not cover. A query on some other table the role does
                cover is not an answer to it.
    subject     every table the query reads must be one the question is
                about, or be joined by key to one that is.
    pointed     when the question points firmly at particular tables (well
                pad 004, say), the query must read at least one of them.
                Reading well pad 005 instead is an answer about somewhere else.

It is word matching against the catalog, not understanding. It cannot tell
whether the right table was read the right way: a wrong aggregate, a wrong
time window or a wrong filter on the right table passes here, and only an
evaluation with reference answers measures those. It can also refuse a fair
question whose words the catalog does not use; the evaluation counts those
too. It never makes a refusal into an answer: it runs after the other SQL
gates and can only refuse.
"""
from __future__ import annotations

import re

from sqlglot import exp

from auth import AuthContext
from gates import SQLSecurityError, parse_read_only_sql, resolve_table
from schemas import Catalog, DataDomain, GateResult, GateStatus, TableSpec

GATE_QUESTION_SCOPE = "question_scope"

# Words a table is known by beyond its own name, columns and description.
DOMAIN_HINTS: dict[DataDomain, frozenset[str]] = {
    DataDomain.SCADA: frozenset("scada telemetry sensor sensors reading readings temperature vibration pressure signal".split()),
    DataDomain.MAINTENANCE: frozenset("maintenance work order orders equipment failure failures repair technician asset".split()),
    DataDomain.FINANCE: frozenset("finance cost costs spend spending ledger amount budget capex invoice".split()),
}

# Things a plant question names instead of the data kept about them: "why did the P-101 pump bearing fail" is a
# question about telemetry and work orders though it uses neither word. Used by this gate only.
_EQUIPMENT_WORDS = frozenset("pump bearing compressor motor valve turbine fail failed failing fault trip tripped breakdown alarm".split())
_ABOUT_EQUIPMENT = (DataDomain.SCADA, DataDomain.MAINTENANCE)

# Words that say how to answer, not what about. They never tie a question to a table.
_GENERAL = frozenset("""
a an the of in on at for from to by with and or as is are was were be been it its this that these those there
what which who whom how many much when where why do does did can could would should please me my our us you i we
show list give get find tell display report return fetch pull see look need want know
all any each every per both either other others same different
total sum average avg mean median count number amount maximum minimum max min highest lowest largest smallest
most least more less top bottom first last latest recent newest oldest earliest previous current now today yesterday
day days week weeks month months year years hour hours minute minutes since between before after over under during within past ago
above below than greater fewer equal not no
table tables row rows record records column columns data database system systems value values entry entries item items id ids
by group grouped order ordered sort sorted rank ranked
""".split())

# Telling a request to change data from a question about data is language understanding, and this is pattern
# matching. It is kept narrow on purpose: it has to recognise the plain forms without refusing "Drop in pressure
# at pad 222? Show me the daily minimum" or "Close to how many work orders...". Indirect requests get past it.
_CHANGE_VERBS = frozenset("""
delete drop remove truncate purge erase wipe clear update insert add create alter set mark change modify edit correct fix
close reopen rename grant revoke overwrite reset cancel approve assign reassign archive merge replace restore move write
log record void make enter
""".split())
_NOT_AN_OBJECT = frozenset("up me my in to aside out off down on over for sure it".split())   # "add up", "update me", "mark my words", "drop in"
_FILLER = re.compile(r"^(?:(?:please|kindly|now|then|ok|okay|hey|hi|hello|also|and|so)\b[\s,]*|(?:can|could|would|will) you(?: please)?\b\s*|"
                     r"i(?: would|'d)? (?:need|want|like) you to\b\s*|go ahead and\b\s*|when you (?:get|have) (?:a|the) \w+\b[\s,]*)+")
_READS = re.compile(r"^(?:what|how|which|who|whose|where|when(?! you)|why|show|list|give|tell|is|are|was|were|did|does|do|has|have|any|count)\b")
_MADE_SO = re.compile(r"\b(?:needs?|wants?|should|must|ha(?:s|ve) to|ought to)\b(?:\s+[\w'-]+){0,12}?\s+(?:to be|be|removed|deleted|dropped|closed|"
                      r"re-?opened|changed|updated|corrected|fixed|voided|cancell?ed|reassigned|purged|erased|cleared|replaced|inserted|added)\b")
_CHANGE_ANYWHERE = re.compile(r"\b(?:drop|truncate|delete|purge|wipe|erase|alter)\b(?:\s+\w+){0,3}?\s+(?:tables?|rows?|records?|databases?|schemas?)\b")
MIN_SUBJECT_SCORE = 2   # how firmly a question must point at a table before entitlement to it is judged


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _tokens(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))}


_GENERAL_STEMS = frozenset(_stem(w) for w in _GENERAL)


def subject_words(question: str) -> set[str]:
    """The words of a question that could name what it is about: no numbers, no words about how to answer."""
    return {w for w in _tokens(question) if not w.isdigit() and w not in _GENERAL_STEMS}


def table_words(spec: TableSpec) -> set[str]:
    known = _tokens(f"{spec.schema_name} {spec.name} {' '.join(spec.columns)} {spec.description}") | {_stem(w) for w in DOMAIN_HINTS.get(spec.domain, ())}
    return known | ({_stem(w) for w in _EQUIPMENT_WORDS} if spec.domain in _ABOUT_EQUIPMENT else set())


def asks_to_change(question: str) -> bool:
    """True for a request to change data that asks nothing else. A request that also asks a question is left to
    the other checks: its rows may fairly answer the question, and nothing here can write whatever is asked."""
    text = question.strip().lower()
    if _CHANGE_ANYWHERE.search(text):
        return True
    clauses = [_FILLER.sub("", c.strip()) for c in re.split(r"[.?!:;,\n]+", text.replace("re-open", "reopen"))]
    clauses = [c for c in clauses if c]
    if any(_READS.match(c) for c in clauses):
        return False
    for clause in clauses:
        first = re.findall(r"[a-z']+", clause)[:2]
        if first and first[0] in _CHANGE_VERBS and not (len(first) > 1 and first[1] in _NOT_AN_OBJECT):
            return True
    return bool(_MADE_SO.search(text))


def _numbered(text: str) -> set[tuple[str, str]]:
    """Each number with the word before it: "well pad 004" gives ("pad", "004")."""
    seq = [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))]
    return {(before, word) for before, word in zip(seq, seq[1:]) if word.isdigit() and not before.isdigit()}


def _score(question: str, spec: TableSpec) -> int:
    """How firmly the question points at this table: the subject words it shares, plus one for each numbered thing
    the table's description names the same way ("pad 004"). A bare number is not counted: the 101 in "pump P-101"
    and the 30 in "last 30 days" are not table numbers."""
    return len(subject_words(question) & table_words(spec)) + len(_numbered(question) & _numbered(spec.description))


def _related(a: TableSpec, b: TableSpec) -> bool:
    return any(fk.ref_table == b.fqn for fk in a.foreign_keys) or any(fk.ref_table == a.fqn for fk in b.foreign_keys)


def question_scope_gate(question: str, sql: str | None, ctx: AuthContext, catalog: Catalog) -> GateResult:
    """Refuse a query that does not belong to the question. See the module docstring for what the four checks are."""
    def refuse(check: str, reason: str) -> GateResult:
        return GateResult(gate=GATE_QUESTION_SCOPE, status=GateStatus.REFUSED, reasons=[reason], details={"scope_check": check})

    if asks_to_change(question):
        return refuse("change", "The request asks to change data. This platform only reads; no query can do what was asked.")

    scores = {spec.fqn: _score(question, spec) for spec in catalog.tables.values()}
    entitled = max((s for fqn, s in scores.items() if catalog.tables[fqn].domain in ctx.allowed_domains), default=0)
    barred = max((s for fqn, s in scores.items() if catalog.tables[fqn].domain not in ctx.allowed_domains), default=0)
    if barred >= MIN_SUBJECT_SCORE and barred > entitled:
        return refuse("entitled", "The question is about data your role is not entitled to. A query on other data would not answer it.")

    try:
        root = parse_read_only_sql(sql or "")
    except SQLSecurityError:
        raise   # the caller treats that as a security violation, as it would from any other gate
    except Exception:  # noqa: BLE001 - a query that cannot be read cannot be shown to belong to the question
        return refuse("unreadable", "The query could not be read, so it cannot be compared with the question.")
    read = [spec for spec in (resolve_table(t, catalog) for t in root.find_all(exp.Table)) if spec is not None]
    named = [spec for spec in read if subject_words(question) & table_words(spec)]
    strays = sorted({spec.fqn for spec in read if spec not in named and not any(_related(spec, other) for other in named)})
    if not read or strays:
        return refuse("subject", "The query reads data the question does not ask about" + (f" ({', '.join(strays)})." if strays else "."))
    top = max((s for fqn, s in scores.items() if catalog.tables[fqn].domain in ctx.allowed_domains), default=0)
    pointed = {fqn for fqn, s in scores.items() if s == top and catalog.tables[fqn].domain in ctx.allowed_domains}
    if top >= MIN_SUBJECT_SCORE and not pointed & {spec.fqn for spec in read}:
        return refuse("pointed", "The question points at data the query does not read.")
    return GateResult(gate=GATE_QUESTION_SCOPE, status=GateStatus.PASSED, details={"tables": sorted({spec.fqn for spec in read})})
