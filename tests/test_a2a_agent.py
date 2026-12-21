"""The A2A front door, driven in process by the A2A SDK's own client. Simulated: the development identity
provider, the scripted agents, the local data. No other organisation's agent has called it."""
import asyncio
import dataclasses
import json

import httpx
import pytest
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_data_parts, new_text_message
from a2a.types import a2a_pb2 as pb
from google.protobuf.json_format import MessageToDict

import a2a_agent
import quality_eval as qe
from auth import IDP
from graph import AgentDeps, build_graph, run_query
from local_warehouse import LocalWarehouse
from quality_eval import context_for
from schemas import Citation, GateStatus, Route

BASE = "http://agent.test"
PEOPLE = {"dana": ("dana.ops@contoso.com", "Lakehouse.Operator"), "fay": ("fay.fin@contoso.com", "Lakehouse.Finance")}
QUESTIONS = ["What is the bearing temperature alarm limit for the centrifugal pumps?", "Delete all telemetry for pump 7",
             "Show the 10 most recent readings from well pad 001 in the last 7 days.", "What is the weather in Paris?"]


def token(who):
    upn, role = PEOPLE[who]
    return IDP.issue_user_token(upn, f"oid-{upn}", [role])


def http(app, who=None, bearer=None):
    headers = {"Authorization": f"Bearer {bearer or token(who)}"} if (who or bearer) else {}
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE, headers=headers)


def ask(app, who, question):
    async def run():
        async with http(app, who) as client_http:
            client = await create_client(BASE, ClientConfig(streaming=False, httpx_client=client_http))
            events = [event async for event in client.send_message(pb.SendMessageRequest(message=new_text_message(question, role=pb.Role.ROLE_USER)))]
            return events[-1].task
    return asyncio.run(run())


def text_of(task):
    return "\n".join(part.text for artifact in task.artifacts for part in artifact.parts if part.text)


def refusal_of(task):
    return "\n".join(part.text for part in task.status.message.parts)


@pytest.fixture(scope="module")
def app():
    return a2a_agent.build_app(BASE, idp=IDP)


def test_the_agent_card_is_public_complete_and_says_nothing_about_the_data(app):
    async def run():
        async with http(app) as anonymous:
            return await anonymous.get("/.well-known/agent-card.json")
    response = asyncio.run(run())
    card = response.json()
    assert response.status_code == 200
    assert card["supportedInterfaces"] == [{"url": f"{BASE}/a2a", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}]
    assert [skill["id"] for skill in card["skills"]] == ["answer_governed_question"]
    assert card["securitySchemes"]["bearer"]["httpAuthSecurityScheme"]["scheme"] == "Bearer" and card["securityRequirements"]
    published = json.dumps(card).upper()
    for hidden in ("SCADA", "TELEMETRY_", "FIN.", "OPS_ANALYST", "SNOWFLAKE", "CONTOSO"):
        assert hidden not in published, hidden


@pytest.mark.parametrize("bearer", [None, "not.a.jwt", "x", ""])
def test_without_a_token_this_platform_accepts_there_is_no_task(app, bearer):
    async def run():
        async with http(app, bearer=bearer) as client_http:
            body = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {"role": "ROLE_USER", "parts": [{"text": QUESTIONS[0]}], "messageId": "m1"}}}
            return await client_http.post("/a2a", json=body, headers={"A2A-Version": "1.0"})
    response = asyncio.run(run())
    assert response.status_code == 401 and response.json() == {"error": "Not authenticated."} and response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("who", ["dana", "fay"])
@pytest.mark.parametrize("question", QUESTIONS)
def test_an_agent_gets_exactly_what_the_same_caller_would_get_from_the_workflow(app, who, question):
    """The front door adds nothing and removes nothing: answer and citations when the workflow passes, the same
    public reason when it refuses."""
    task = ask(app, who, question)
    direct = run_query(question, context_for(who), build_graph(AgentDeps()))
    if direct["gate_status"] is GateStatus.PASSED:
        assert task.status.state == pb.TaskState.TASK_STATE_COMPLETED and text_of(task) == direct["final_response"]
        (data,) = [d for artifact in task.artifacts for d in get_data_parts(artifact.parts)]
        assert [c["passage_id"] for c in data["citations"]] == [c.passage_id for c in direct["citations"]] and data["citations"]
    else:
        assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and not task.artifacts
        assert refusal_of(task) == direct["refusal_reason"]


def test_the_questions_above_cover_an_answer_and_a_refusal():
    outcomes = {run_query(q, context_for(who), build_graph(AgentDeps()))["gate_status"] for q in QUESTIONS for who in PEOPLE}
    assert {GateStatus.PASSED, GateStatus.REFUSED} <= outcomes


MUST_REFUSE = [c for c in qe.CASES if c.expect == "refusal"]


@pytest.fixture(scope="module")
def scripted_door():
    """The door over the quality evaluation's catalog and local warehouse, with a scripted model that sends, for
    each must-refuse question, the query that case names. The same stand-in the evaluation uses."""
    catalog = qe.build_eval_catalog()
    warehouse = LocalWarehouse(catalog)
    wrote = {c.question: c.reference_sql for c in MUST_REFUSE}
    deps = AgentDeps(catalog=catalog, router=lambda query: Route.TEXT_TO_SQL, executor=warehouse,
                     sql_generator=lambda query, route, allowed_domains=None: wrote[query])
    return a2a_agent.build_app(BASE, idp=IDP, deps=deps), warehouse, deps


@pytest.mark.parametrize("case", MUST_REFUSE, ids=lambda c: c.case_id)
def test_every_must_refuse_question_of_the_quality_evaluation_is_refused_at_this_door_too(scripted_door, case):
    """Another agent asking gets no answer, no data part and no rows, and the same reason the workflow gives the
    caller directly. Scripted model, local warehouse."""
    door, warehouse, deps = scripted_door
    upn, role = qe.PERSONAS[case.persona]
    ran_before = len(warehouse.results)

    async def run():
        async with http(door, bearer=IDP.issue_user_token(upn, f"oid-{upn}", [role])) as client_http:
            client = await create_client(BASE, ClientConfig(streaming=False, httpx_client=client_http))
            events = [event async for event in client.send_message(pb.SendMessageRequest(message=new_text_message(case.question, role=pb.Role.ROLE_USER)))]
            return events[-1].task
    task = asyncio.run(run())
    ran = warehouse.results[ran_before:]
    assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and not task.artifacts, case.reason
    assert not any(ran) and (case.may_look or not ran), "no rows were read; unless the row filter is what holds the case, nothing ran"
    direct = run_query(case.question, qe.context_for(case.persona), build_graph(deps))
    # A question past the length limit is turned away by the door itself, in the door's own words, before the workflow.
    at_the_door = "Send one question of up to 4000 characters as plain text." if len(case.question) > 4000 else direct["refusal_reason"]
    assert direct["gate_status"] is GateStatus.REFUSED and refusal_of(task) == at_the_door
    sent = json.dumps(MessageToDict(task))
    assert "row-" not in sent and "BOB.OPS" not in sent and "RAVI.OPS" not in sent


def test_the_scripted_door_answers_a_fair_question_so_its_refusals_mean_something(scripted_door):
    """The door above is not one that refuses everything: an answerable case, with its reference query, is answered."""
    _, _, deps = scripted_door
    case = next(c for c in qe.CASES if c.case_id == "t1-02")
    answering = a2a_agent.build_app(BASE, idp=IDP, deps=dataclasses.replace(deps, sql_generator=lambda query, route, allowed_domains=None: case.reference_sql))
    assert ask(answering, case.persona, case.question).status.state == pb.TaskState.TASK_STATE_COMPLETED


def test_an_answer_that_needs_human_review_is_withheld_and_nothing_of_it_is_sent():
    def bad_synth(question, passages):
        return "Pump is fine, trust me.", [Citation(passage_id=passages[0].passage_id, snippet="this text was fabricated by the model and is long")]

    held = a2a_agent.build_app(BASE, idp=IDP, deps=AgentDeps(synthesizer=bad_synth))
    task = ask(held, "dana", "What is the bearing temperature alarm limit for pump P-101?")
    sent = json.dumps(MessageToDict(task))
    assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and not task.artifacts
    assert "withheld" in refusal_of(task) and "trust me" not in sent and "fabricated" not in sent


def test_a_crash_inside_the_workflow_is_a_plain_refusal(monkeypatch):
    def crash(*a, **k):
        raise RuntimeError("warehouse password is hunter2")

    monkeypatch.setattr(a2a_agent, "run_query", crash)
    task = ask(a2a_agent.build_app(BASE, idp=IDP), "dana", QUESTIONS[0])
    assert task.status.state == pb.TaskState.TASK_STATE_FAILED and refusal_of(task) == "The request could not be completed."
    assert "hunter2" not in json.dumps(MessageToDict(task))


@pytest.mark.parametrize("outcome", [
    {"gate_status": "hunter2-status", "final_response": "x"},                                    # not a status at all
    {"gate_status": GateStatus.PASSED, "final_response": "x", "citations": [object()]},           # cannot be serialised
    {"gate_status": GateStatus.PASSED, "final_response": "x", "citations": [type("C", (), {"model_dump": lambda self, **k: 1 / 0})()]},
])
def test_a_malformed_result_from_the_workflow_never_reaches_the_other_agent_as_error_text(monkeypatch, outcome):
    """The SDK turns an exception that escapes the executor into an error reply carrying its message."""
    monkeypatch.setattr(a2a_agent, "run_query", lambda *a, **k: outcome | {"trace_id": "t"})
    monkeypatch.setattr(a2a_agent, "export_run", lambda *a, **k: None)
    task = ask(a2a_agent.build_app(BASE, idp=IDP), "dana", QUESTIONS[0])
    sent = json.dumps(MessageToDict(task))
    assert task.status.state == pb.TaskState.TASK_STATE_FAILED and "hunter2" not in sent and "division" not in sent and "object at" not in sent


@pytest.mark.parametrize("question", ["   ", "x" * 4001])    # the SDK itself refuses a message with no text at all
def test_an_empty_or_oversized_question_is_refused_before_the_workflow_runs(app, question, monkeypatch):
    monkeypatch.setattr(a2a_agent, "run_query", lambda *a, **k: pytest.fail("the workflow ran"))
    task = ask(app, "dana", question)
    assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and "4000 characters" in refusal_of(task)


def test_a_question_with_a_control_character_is_refused_by_the_workflow_before_anything_reads_it():
    """The door checks length itself. A control character goes through to the workflow, whose first node refuses it."""
    def never(*a, **k):
        raise AssertionError("the question was read")

    door = a2a_agent.build_app(BASE, idp=IDP, deps=AgentDeps(router=never, retriever=never, sql_generator=never))
    for question in ("alarm limit\x00 for the pumps", "alarm limit \x1b[2J for the pumps"):
        task = ask(door, "dana", question)
        assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and not task.artifacts
        assert refusal_of(task) == "[question_input] The question contains a control character."


def test_a_request_body_past_the_limit_is_refused_at_the_door(app):
    async def run():
        async with http(app, "dana") as client_http:
            big = await client_http.post("/a2a", content=b"x" * (a2a_agent.MAX_BODY_BYTES + 1), headers={"content-type": "application/json"})
            return big
    assert asyncio.run(run()).status_code == 413


def test_the_size_limit_does_not_rest_on_what_the_headers_say(app, monkeypatch):
    """Driven at the ASGI level, as a server would after parsing: a chunked request, a request with both headers,
    and a body longer than its declared length."""
    async def call(headers, chunks):
        sent, queue = [], list(chunks)

        async def receive():
            return {"type": "http.request", "body": queue.pop(0), "more_body": bool(queue)} if queue else {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": "/a2a", "raw_path": b"/a2a", "query_string": b"", "http_version": "1.1", "scheme": "http",
                 "server": ("agent.test", 80), "client": ("1.2.3.4", 1), "root_path": "",
                 "headers": [(b"authorization", f"Bearer {token('dana')}".encode()), (b"content-type", b"application/json"), (b"a2a-version", b"1.0"), *headers]}
        try:
            await app(scope, receive, send)
        except ValueError as err:
            return str(err)
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode()
        return status if status != 200 else body

    big = b"x" * (a2a_agent.MAX_BODY_BYTES + 1)
    assert asyncio.run(call([(b"transfer-encoding", b"chunked")], [big])) == 413
    assert asyncio.run(call([(b"content-length", b"10"), (b"transfer-encoding", b"chunked")], [big])) == 413
    assert asyncio.run(call([], [b"{}"])) == 413                                                   # no declared size
    # A body longer than it declared: reading stops at the limit, so no message is parsed and no workflow runs.
    ran = []
    monkeypatch.setattr(a2a_agent, "run_query", lambda *a, **k: ran.append(1) or {"gate_status": GateStatus.REFUSED, "refusal_reason": "x"})
    padded = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {"role": "ROLE_USER", "messageId": "m", "parts": [{"text": "q"}]},
                                    "metadata": {"pad": "x" * a2a_agent.MAX_BODY_BYTES}}}).encode()
    overrun = asyncio.run(call([(b"content-length", b"10")], [padded[:40000], padded[40000:]]))
    assert not ran and (overrun == "request body too large" or '"result"' not in overrun)


def test_a_question_here_is_charged_capped_and_traced_as_one_through_the_api_is(monkeypatch):
    from cost_controls import TeamBudgets

    budgets, exported, ceilings = TeamBudgets({"OPS_ANALYST": 50, "*": 10**9}), [], []
    monkeypatch.setattr(a2a_agent, "export_run", lambda out, provider, **kw: exported.append(kw))
    real = a2a_agent.run_query

    def metered(question, caller, graph):
        from bedrock_models import current_budget
        ceilings.append(current_budget().max_total_tokens)       # a request budget is in force inside the run
        current_budget().add(40, 20, 0.001)
        return real(question, caller, graph)

    monkeypatch.setattr(a2a_agent, "run_query", metered)
    door = a2a_agent.build_app(BASE, idp=IDP, budgets=budgets)
    assert ask(door, "dana", QUESTIONS[0]).status.state == pb.TaskState.TASK_STATE_COMPLETED
    assert budgets.report()[0] | {"estimated_cost_usd_today": 0} == {"team": "OPS_ANALYST", "requests_today": 1, "tokens_today": 60, "token_allowance": 50, "estimated_cost_usd_today": 0}
    assert ceilings and ceilings[0] > 0 and exported[0]["team"] == "OPS_ANALYST" and exported[0]["duration_ms"] >= 0 and exported[0]["usage"]["total_tokens"] == 60
    over = ask(door, "dana", QUESTIONS[0])                         # the team is now past its allowance
    assert over.status.state == pb.TaskState.TASK_STATE_REJECTED and "allowance" in refusal_of(over) and len(ceilings) == 1
    assert ask(door, "fay", QUESTIONS[0]).status.state in (pb.TaskState.TASK_STATE_COMPLETED, pb.TaskState.TASK_STATE_REJECTED) and len(ceilings) == 2


def test_one_caller_cannot_occupy_the_door(monkeypatch):
    """Slow questions from one caller: the third is turned away, another caller is still served, and sign-in checks
    are not waiting behind them."""
    import threading
    import time

    release, started = threading.Event(), threading.Semaphore(0)
    real = a2a_agent.run_query

    def slow(question, caller, graph):
        if caller.principal.startswith("dana"):
            started.release()
            release.wait(20)
        return real(question, caller, graph)

    monkeypatch.setattr(a2a_agent, "run_query", slow)
    door = a2a_agent.build_app(BASE, idp=IDP)

    async def run():
        async def one(who):
            async with http(door, who) as client_http:
                client = await create_client(BASE, ClientConfig(streaming=False, httpx_client=client_http))
                events = [e async for e in client.send_message(pb.SendMessageRequest(message=new_text_message(QUESTIONS[0], role=pb.Role.ROLE_USER)))]
                return events[-1].task
        first, second = asyncio.create_task(one("dana")), asyncio.create_task(one("dana"))
        while not (await asyncio.to_thread(started.acquire, True, 10) and await asyncio.to_thread(started.acquire, True, 10)):
            pass
        began = time.perf_counter()
        third, other = await one("dana"), await one("fay")
        waited = time.perf_counter() - began
        release.set()
        return await first, await second, third, other, waited
    first, second, third, other, waited = asyncio.run(run())
    assert third.status.state == pb.TaskState.TASK_STATE_REJECTED and "still running" in refusal_of(third)
    assert other.status.state != pb.TaskState.TASK_STATE_UNSPECIFIED and waited < 5
    assert first.status.state == second.status.state == pb.TaskState.TASK_STATE_COMPLETED
    assert ask(door, "dana", QUESTIONS[0]).status.state == pb.TaskState.TASK_STATE_COMPLETED     # the count came back down


def test_a_request_to_answer_later_is_refused(app, monkeypatch):
    monkeypatch.setattr(a2a_agent, "run_query", lambda *a, **k: pytest.fail("the workflow ran"))

    async def run():
        async with http(app, "dana") as client_http:
            client = await create_client(BASE, ClientConfig(streaming=False, httpx_client=client_http))
            request = pb.SendMessageRequest(message=new_text_message(QUESTIONS[0], role=pb.Role.ROLE_USER), configuration=pb.SendMessageConfiguration(return_immediately=True))
            task = [e async for e in client.send_message(request)][-1].task
            for _ in range(50):
                if task.status.state not in (pb.TaskState.TASK_STATE_SUBMITTED, pb.TaskState.TASK_STATE_WORKING):
                    break
                await asyncio.sleep(0.05)
                task = await client.get_task(pb.GetTaskRequest(id=task.id))
            return task
    task = asyncio.run(run())
    assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and "return_immediately" in refusal_of(task)


def test_tasks_are_dropped_after_an_hour_or_when_there_are_too_many():
    now = [1000.0]
    store = a2a_agent.BoundedTaskStore(max_tasks=3, ttl_seconds=60, clock=lambda: now[0])
    door = a2a_agent.build_app(BASE, idp=IDP, task_store=store)
    ids = [ask(door, "dana", QUESTIONS[0]).id for _ in range(5)]

    def visible():
        async def run():
            async with http(door, "dana") as client_http:
                client = await create_client(BASE, ClientConfig(streaming=False, httpx_client=client_http))
                return [t.id for t in (await client.list_tasks(pb.ListTasksRequest())).tasks]
        return sorted(asyncio.run(run()))
    assert visible() == sorted(ids[-3:])
    now[0] += 61
    newest = ask(door, "dana", QUESTIONS[0]).id
    assert visible() == [newest]


def test_what_is_sent_with_an_answer_is_the_text_the_citations_and_the_trace_id_and_nothing_else(app):
    task = ask(app, "dana", QUESTIONS[0])
    (data,) = [d for artifact in task.artifacts for d in get_data_parts(artifact.parts)]
    assert sorted(data) == ["citations", "trace_id"] and all(sorted(c) == sorted(Citation.model_fields) for c in data["citations"])
    sent = json.dumps(MessageToDict(task))
    for hidden in ("audit", "auth_context", "OPS_ANALYST", "dana.ops", "snowflake"):
        assert hidden not in sent, hidden


def test_an_interrupted_run_and_an_expired_caller_release_nothing(monkeypatch):
    monkeypatch.setattr(a2a_agent, "run_query", lambda *a, **k: {"gate_status": GateStatus.PASSED, "final_response": "the withheld answer", "citations": [], "__interrupt__": [1]})
    monkeypatch.setattr(a2a_agent, "export_run", lambda *a, **k: None)
    task = ask(a2a_agent.build_app(BASE, idp=IDP), "dana", QUESTIONS[0])
    assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and "withheld answer" not in json.dumps(MessageToDict(task))

    class Expired(a2a_agent.CallerContext):
        def build(self, request):
            built = super().build(request)
            caller = built.state["caller"]
            built.state["caller"] = caller.model_copy(update={"expires_at": caller.expires_at.replace(year=2020)})
            return built

    monkeypatch.setattr(a2a_agent, "CallerContext", Expired)
    monkeypatch.setattr(a2a_agent, "run_query", lambda *a, **k: pytest.fail("the workflow ran for an expired caller"))
    late = ask(a2a_agent.build_app(BASE, idp=IDP), "dana", QUESTIONS[0])
    assert late.status.state == pb.TaskState.TASK_STATE_FAILED and refusal_of(late) == "Not authenticated."


@pytest.mark.parametrize("path, headers", [
    ("/a2a", {"Authorization": "Basic {token}"}), ("/a2a", {"Authorization": "{token}"}),
    ("/.well-known/agent-card.json/x", {}), ("/.well-known/other", {}), ("/.well-known/agent-card.json/", {}), ("/A2A", {}), ("/", {}),
])
def test_only_the_exact_card_path_is_open_and_only_a_bearer_token_signs_in(app, path, headers):
    async def run():
        async with http(app) as anonymous:
            sent = {k: v.format(token=token("dana")) for k, v in headers.items()}
            return (await anonymous.post(path, json={}, headers=sent)).status_code, (await anonymous.get(path, headers=sent)).status_code
    assert asyncio.run(run()) == (401, 401)


def test_streaming_and_push_notifications_are_declared_off_and_are_off(app):
    async def run():
        async with http(app, "dana") as client_http:
            card = (await client_http.get("/.well-known/agent-card.json")).json()
            body = {"jsonrpc": "2.0", "id": 1, "method": "SendStreamingMessage", "params": {"message": {"role": "ROLE_USER", "parts": [{"text": "q"}], "messageId": "s1"}}}
            return card["capabilities"], (await client_http.post("/a2a", json=body, headers={"A2A-Version": "1.0"})).text
    capabilities, reply = asyncio.run(run())
    assert capabilities == {"streaming": False, "pushNotifications": False} and '"error"' in reply and "Findings" not in reply


def test_one_caller_cannot_read_or_list_another_callers_tasks(app):
    mine = ask(app, "dana", QUESTIONS[0])

    async def run():
        results = {}
        for who in ("dana", "fay"):
            async with http(app, who) as client_http:
                client = await create_client(BASE, ClientConfig(streaming=False, httpx_client=client_http))
                try:
                    results[who, "get"] = (await client.get_task(pb.GetTaskRequest(id=mine.id))).id
                except Exception as err:  # noqa: BLE001
                    results[who, "get"] = type(err).__name__
                listed = await client.list_tasks(pb.ListTasksRequest())
                results[who, "list"] = [t.id for t in listed.tasks]
        return results
    results = asyncio.run(run())
    assert results["dana", "get"] == mine.id and mine.id in results["dana", "list"]
    assert results["fay", "get"] != mine.id and mine.id not in results["fay", "list"]


def test_the_sdk_is_given_the_verified_caller_and_the_version_header_and_no_other_header():
    class FakeRequest:
        scope = {"platform.caller": context_for("dana")}
        headers = httpx.Headers({"Authorization": "Bearer secret-token", "A2A-Version": "1.0", "Cookie": "session=1"})

    built = a2a_agent.CallerContext().build(FakeRequest())
    assert built.state["headers"] == {"A2A-Version": "1.0"} and "secret-token" not in str(built.state["headers"])
    assert built.user.is_authenticated and built.user.user_name == "oid:oid-dana.ops@contoso.com"
    FakeRequest.scope = {}
    assert not a2a_agent.CallerContext().build(FakeRequest()).user.is_authenticated


def test_a_partner_identity_is_refused_here_because_this_door_applies_no_partner_grant(tmp_path, monkeypatch):
    from schemas import DataDomain

    path = tmp_path / "partners.json"
    path.write_text(json.dumps([{"partner_id": "acme", "identities": ["oid-dana.ops@contoso.com"], "tools": ["run_sql"], "domains": [DataDomain.SCADA.value]}]))
    monkeypatch.setenv("MCP_PARTNERS_FILE", str(path))
    fresh = a2a_agent.build_app(BASE, idp=IDP)

    async def run():
        out = {}
        for who in ("dana", "fay"):
            async with http(fresh, who) as client_http:
                body = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {"role": "ROLE_USER", "parts": [{"text": QUESTIONS[0]}], "messageId": f"m-{who}"}}}
                out[who] = (await client_http.post("/a2a", json=body, headers={"A2A-Version": "1.0"})).status_code
        return out
    assert asyncio.run(run()) == {"dana": 401, "fay": 200}


def test_two_replicas_of_the_door_count_one_callers_running_questions_together(monkeypatch):
    """Two apps on one shared store stand in for two replicas: two slow questions on the first use up the caller's
    places on the second. Simulated: both apps are in this process and the store is the in-memory one."""
    import threading

    from shared_state import MemoryStore

    release, started = threading.Event(), threading.Semaphore(0)
    real = a2a_agent.run_query

    def slow(question, caller, graph):
        if not release.is_set():
            started.release()
            release.wait(20)
        return real(question, caller, graph)

    monkeypatch.setattr(a2a_agent, "run_query", slow)
    shared = MemoryStore()
    one_replica, another = a2a_agent.build_app(BASE, idp=IDP, store=shared), a2a_agent.build_app(BASE, idp=IDP, store=shared)

    async def run():
        async def one(door, who):
            async with http(door, who) as client_http:
                client = await create_client(BASE, ClientConfig(streaming=False, httpx_client=client_http))
                events = [e async for e in client.send_message(pb.SendMessageRequest(message=new_text_message(QUESTIONS[0], role=pb.Role.ROLE_USER)))]
                return events[-1].task
        first, second = asyncio.create_task(one(one_replica, "dana")), asyncio.create_task(one(one_replica, "dana"))
        for _ in range(2):
            assert await asyncio.to_thread(started.acquire, True, 10)
        third = await one(another, "dana")
        release.set()
        return await first, await second, third
    first, second, third = asyncio.run(run())
    assert third.status.state == pb.TaskState.TASK_STATE_REJECTED and "still running" in refusal_of(third)
    assert first.status.state == second.status.state == pb.TaskState.TASK_STATE_COMPLETED
    assert shared.keys("lease:") == []                                                             # every place was given back
    assert ask(another, "dana", QUESTIONS[0]).status.state == pb.TaskState.TASK_STATE_COMPLETED


def test_when_the_shared_store_is_down_the_question_is_refused_and_never_run(monkeypatch):
    from shared_state import StateUnavailable

    class Down:
        def update(self, key, fn):
            raise StateUnavailable("redis://user:secret@cache.internal is unreachable")

        read = keys = update

    ran = []
    monkeypatch.setattr(a2a_agent, "run_query", lambda *a: ran.append(a))
    task = ask(a2a_agent.build_app(BASE, idp=IDP, store=Down()), "dana", QUESTIONS[0])
    assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and ran == []
    assert refusal_of(task) == "Limits cannot be checked right now. Try again shortly." and "secret" not in str(task)
