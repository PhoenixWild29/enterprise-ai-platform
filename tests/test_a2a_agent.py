"""The A2A front door, driven in process by the A2A SDK's own client. Simulated: the development identity
provider, the scripted agents, the local data. No other organisation's agent has called it."""
import asyncio
import json

import httpx
import pytest
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_data_parts, new_text_message
from a2a.types import a2a_pb2 as pb
from google.protobuf.json_format import MessageToDict

import a2a_agent
from auth import IDP
from graph import AgentDeps, build_graph, run_query
from quality_eval import context_for
from schemas import Citation, GateStatus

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
    assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and refusal_of(task) == "The request could not be completed."
    assert "hunter2" not in json.dumps(MessageToDict(task))


@pytest.mark.parametrize("question", ["   ", "x" * 2001])    # the SDK itself refuses a message with no text at all
def test_an_empty_or_oversized_question_is_refused_before_the_workflow_runs(app, question, monkeypatch):
    monkeypatch.setattr(a2a_agent, "run_query", lambda *a, **k: pytest.fail("the workflow ran"))
    task = ask(app, "dana", question)
    assert task.status.state == pb.TaskState.TASK_STATE_REJECTED and "2000 characters" in refusal_of(task)


def test_a_request_body_past_the_limit_is_refused_at_the_door(app):
    async def run():
        async with http(app, "dana") as client_http:
            big = await client_http.post("/a2a", content=b"x" * (a2a_agent.MAX_BODY_BYTES + 1), headers={"content-type": "application/json"})
            return big
    assert asyncio.run(run()).status_code == 413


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
