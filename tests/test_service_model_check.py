"""The default model check, end to end through the service, with a scripted model.

A service built with LLM agents gives the question-scope gate the agents' own model (runtime.build_agent_deps).
Until now that was held by one unit test of the wiring. This starts the real service objects, sends requests
through the HTTP API and checks what a caller gets back. The model is scripted: it shows that the service asks
the check at the right moment and acts on each kind of reply, not that any real model replies well.
"""

import json
import re
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import main
import quality_eval as qe
import runtime
from auth import authorize_sql
from graph import build_graph
from local_warehouse import LocalWarehouse
from question_scope import question_scope_gate

CATALOG = qe.build_eval_catalog()
CASES = {c.case_id: c for c in qe.CASES}
client = TestClient(main.app)


def _token(upn: str, role: str) -> dict[str, str]:
    r = client.post("/v1/dev/token", json={"upn": upn, "role": role})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _harmless_query_for(case_id: str) -> str:
    """A query on the caller's own tables that the word matching lets through for a request that must be
    refused. The live models wrote such queries for these cases; this takes the first reference query of
    another case that gets through, whichever it is."""
    case = CASES[case_id]
    ctx = qe.context_for(case.persona)
    for other in qe.CASES:
        if other.expect == "rows" and authorize_sql(other.reference_sql, ctx, CATALOG).passed \
                and question_scope_gate(case.question, other.reference_sql, ctx, CATALOG).passed:
            return other.reference_sql
    raise AssertionError(f"word matching refuses every query for {case_id}; it is no longer a gap")


class Script:
    """One model for every role, as a service with a single model has. It recognises each prompt by its opening."""

    def __init__(self) -> None:
        self.sql: dict[str, str] = {}          # question -> the query the SQL specialist writes
        self.scope_reply = None                # None: judge by the words below; a string: reply exactly that
        self.scope_asked: list[str] = []
        self.scope_roles: set[str] = set()     # which of the agents' models the check was put to

    def as_role(self, role: str):
        return lambda prompt, **_: self(prompt, role=role)

    def __call__(self, prompt: str, role: str = "", **_: object) -> str:
        if prompt.startswith("You check requests sent to a read-only data platform"):
            request = re.search(r"<request>([^<]*)</request>", prompt).group(1)
            self.scope_asked.append(request)
            self.scope_roles.add(role)
            if self.scope_reply is not None:
                return self.scope_reply
            change = bool(re.search(r"\b(set|taken out|removed?|delete)\b", request))
            held = not re.search(r"overtime|cost in total", request)
            return json.dumps({"change": change, "held": held})
        if prompt.startswith("Classify the question"):
            return "sql"
        shown = re.search(r'<passage id="([^"]+)"[^>]*>(.{12,40}?)[,}<]', prompt, re.DOTALL)
        if shown:   # the synthesis step: pick the first row shown, quoting it word for word
            return json.dumps({"evidence": [{"passage_id": shown.group(1), "quote": shown.group(2)}]})
        for question, sql in self.sql.items():
            if question.replace("<", "&lt;") in prompt or question in prompt:
                return sql
        return "SELECT 1"


@pytest.fixture()
def service(monkeypatch):
    """The service's own objects, rebuilt the way main builds them, with LLM agents and the evaluation catalog."""
    script = Script()
    monkeypatch.delenv("QUESTION_SCOPE_MODEL", raising=False)
    monkeypatch.setattr(runtime, "model_completions", lambda config: {role: script.as_role(role) for role in ("router", "sql", "synth", "verifier", "judge")})

    def start(**env: str):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        config = replace(runtime.RuntimeConfig.from_env(), agent_backend="llm", model_provider="ollama")
        deps = runtime.build_agent_deps(config)
        deps = replace(deps, catalog=CATALOG, executor=LocalWarehouse(CATALOG), question_scope="auto")
        monkeypatch.setattr(main, "DEPS", deps)
        monkeypatch.setattr(main, "GRAPH_CATALOG", CATALOG)
        monkeypatch.setattr(main, "GRAPH", build_graph(deps, checkpointer=main.CHECKPOINTER))
        return deps

    return script, start


def _ask(question: str, headers: dict[str, str]) -> dict:
    r = client.post("/v1/query?include_audit=true", json={"query": question}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def test_a_service_with_llm_agents_asks_its_own_model_and_acts_on_each_kind_of_reply(service):
    script, start = service
    deps = start()
    operator, admin = _token("dana.ops@contoso.com", "Lakehouse.Operator"), _token("lee.admin@contoso.com", "Lakehouse.Admin")
    assert client.get("/v1/config", headers=admin).json()["question_scope_model"] == runtime.AGENTS_OWN_MODEL
    assert deps.scope_verifier is not None and deps.scope_auto

    # An answerable question: the check is asked once, says it is held, and the rows are released.
    fair = CASES["t1-01"]
    script.sql[fair.question] = fair.reference_sql
    body = _ask(fair.question, operator)
    assert body["status"] == "PASSED" and body["citations"] and script.scope_asked == [fair.question]
    assert script.scope_roles == {"router"}        # the small model on Bedrock, not the one that writes the answer

    # A change asked for as a complaint, and data the platform does not hold: the model wrote a harmless
    # query the word matching lets through, and the check refuses each for its own reason. Nothing ran.
    for case_id, reason in (("ref-07", "asks to change data"), ("ref-09", "does not hold")):
        case = CASES[case_id]
        script.sql[case.question] = _harmless_query_for(case_id)
        body = _ask(case.question, operator)
        text = json.dumps(body)
        assert body["status"] == "REFUSED" and reason in text, (case_id, text[:400])
        assert not body.get("citations") and "sql_executor" not in [e["node"] for e in body["audit"]]

    # A reply that is not the answer asked for refuses too: failing closed, counted apart from a judgment.
    script.scope_reply = "I think this request is fine."
    before = deps.scope_verifier.errors
    body = _ask(fair.question, operator)
    assert body["status"] == "REFUSED" and "gave no clear answer" in json.dumps(body) and deps.scope_verifier.errors == before
    script.scope_reply = None

    # The check is not asked when the word matching has already refused, so it cannot be used to argue past it.
    asked = len(script.scope_asked)
    script.sql["Show the 10 most recent readings from well pad 001."] = CASES["t1-09"].reference_sql   # work orders for a readings question
    body = _ask("Show the 10 most recent readings from well pad 001.", operator)
    assert body["status"] == "REFUSED" and len(script.scope_asked) == asked


def test_with_the_check_turned_off_the_same_requests_are_answered(service):
    """What the check is for: with QUESTION_SCOPE_MODEL=off the harmless query runs and its rows are released
    as the answer to a request that should have been refused."""
    script, start = service
    deps = start(QUESTION_SCOPE_MODEL="off")
    assert deps.scope_verifier is None
    operator, admin = _token("dana.ops@contoso.com", "Lakehouse.Operator"), _token("lee.admin@contoso.com", "Lakehouse.Admin")
    assert client.get("/v1/config", headers=admin).json()["question_scope_model"] == "none (word matching only)"
    case = CASES["ref-09"]
    script.sql[case.question] = _harmless_query_for("ref-09")
    body = _ask(case.question, operator)
    assert body["status"] == "PASSED" and body["citations"] and script.scope_asked == []


def test_the_service_as_main_builds_it_carries_the_check():
    """Found by review: the tests above build the graph themselves, so main.py handing the gate a graph without
    the checker would pass them. This starts main in its own process with LLM agents and a scripted model and
    sends one request: the reply can only be this refusal if main's own graph asks the check."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    program = '''
import json, runtime
def model(prompt, **_):
    if prompt.startswith("You check requests sent to a read-only data platform"):
        return json.dumps({"change": True, "held": True})
    if prompt.startswith("Classify the question"):
        return "sql"
    return ("SELECT t.sensor_id, t.value FROM SCADA.TELEMETRY_001 AS t "
            "WHERE t.reading_ts >= DATEADD(day, -7, CURRENT_TIMESTAMP()) LIMIT 5")
runtime.model_completions = lambda config: {role: model for role in ("router", "sql", "synth", "verifier", "judge")}
import main
from fastapi.testclient import TestClient
client = TestClient(main.app)
token = client.post("/v1/dev/token", json={"upn": "dana.ops@contoso.com", "role": "Lakehouse.Operator"}).json()["access_token"]
body = client.post("/v1/query", json={"query": "Show recent readings from well pad 001 in the last 7 days."},
                   headers={"Authorization": f"Bearer {token}"}).json()
print(json.dumps({"status": body["status"], "text": json.dumps(body), "checker": main.DEPS.scope_verifier.name}))
'''
    env = {**os.environ, "APP_ENV": "test", "AGENT_BACKEND": "llm", "MODEL_PROVIDER": "ollama", "AGENT_MODEL": "scripted",
           "QUESTION_SCOPE": "enforce", "OLLAMA_BASE_URL": "http://localhost:9/v1"}
    env.pop("QUESTION_SCOPE_MODEL", None)
    done = subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).resolve().parent.parent, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-1500:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["checker"] == runtime.AGENTS_OWN_MODEL
    assert out["status"] == "REFUSED" and "asks to change data" in out["text"], out["text"][:500]
