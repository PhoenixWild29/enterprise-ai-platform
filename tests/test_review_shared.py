"""The review path's shared state, in one process: what happens at the edges that two replicas rarely reach.
tests/test_replicas.py shows the same code working between real processes."""
import pytest
from fastapi.testclient import TestClient

import main
from auth import IDP
from graph import AgentDeps, build_graph
from schemas import Citation
from shared_state import Leases, MemoryStore, StateUnavailable

QUESTION = {"query": "What is the bearing temperature alarm limit for pump P-101?"}


class Down:
    def update(self, key, fn):
        raise StateUnavailable("redis://user:secret@cache.internal is unreachable")

    read = keys = update


def bearer(upn, role):
    return {"Authorization": "Bearer " + IDP.issue_user_token(upn, f"oid-rs-{upn.lower()}", [role])}


@pytest.fixture
def api(monkeypatch):
    """The API with every answer held for review, and a store of this test's own."""
    def invented(query, passages):
        return "Pump is fine.", [Citation(passage_id=passages[0].passage_id, snippet="this snippet was invented, it is not in the source")]

    store = MemoryStore()
    monkeypatch.setattr(main, "GRAPH", build_graph(AgentDeps(synthesizer=invented), checkpointer=main.CHECKPOINTER))
    monkeypatch.setattr(main, "STATE", store)
    monkeypatch.setattr(main, "_REVIEWS", Leases(store, 1, main.REVIEW_LEASE_SECONDS))
    monkeypatch.setattr(main, "_last_reconcile", [0.0])
    monkeypatch.setattr(main, "REVIEW_WAIT_SECONDS", 0.3)
    return TestClient(main.app)


DANA, LEE = bearer("dana.ops@contoso.com", "Lakehouse.Operator"), bearer("lee.admin@contoso.com", "Lakehouse.Admin")


def test_a_second_reviewer_is_told_to_try_again_while_the_first_is_deciding(api):
    held = api.post("/v1/query", json=QUESTION, headers=DANA).json()
    lease = main._REVIEWS.acquire(f"review:{held['thread_id']}")           # another replica is deciding this run
    busy = api.post(f"/v1/review/{held['thread_id']}", json={"approved": True}, headers=LEE)
    assert busy.status_code == 409 and busy.json() == {"detail": "Another reviewer is deciding this run. Try again shortly."}
    assert set(main._held()) == {held["thread_id"]}                        # nothing was decided or dropped
    main._REVIEWS.release(f"review:{held['thread_id']}", lease)
    assert api.post(f"/v1/review/{held['thread_id']}", json={"approved": True}, headers=LEE).status_code == 200
    assert main._held() == {} and main.STATE.keys("lease:") == []


def test_a_run_that_is_not_waiting_is_a_404_and_leaves_nothing_in_the_store(api):
    for thread_id in ("no-such-run", "x" * 5000):
        assert api.post(f"/v1/review/{thread_id}", json={"approved": True}, headers=LEE).status_code == 404
    assert main.STATE.keys("") == []


def test_reviews_answer_503_and_decide_nothing_when_the_store_is_down(api, monkeypatch):
    held = api.post("/v1/query", json=QUESTION, headers=DANA).json()
    working = main._REVIEWS
    monkeypatch.setattr(main, "_REVIEWS", Leases(Down(), 1))
    down = api.post(f"/v1/review/{held['thread_id']}", json={"approved": True}, headers=LEE)
    assert down.status_code == 503 and "secret" not in down.text and "redis" not in down.text
    monkeypatch.setattr(main, "_REVIEWS", working)
    assert api.post(f"/v1/review/{held['thread_id']}", json={"approved": False}, headers=LEE).status_code == 200   # still there


def test_an_answer_that_cannot_be_counted_is_not_kept_and_the_caller_is_told_why(api, monkeypatch):
    forgotten, real = [], main.forget_thread
    monkeypatch.setattr(main, "forget_thread", lambda checkpointer, thread_id: (forgotten.append(thread_id), real(checkpointer, thread_id)))
    monkeypatch.setattr(main, "STATE", Down())
    refused = api.post("/v1/query", json=QUESTION, headers=DANA)
    assert refused.status_code == 503 and "cannot be held" in refused.json()["detail"] and "Nothing was kept" in refused.json()["detail"]
    assert "Pump is fine" not in refused.text and "secret" not in refused.text and len(forgotten) == 1
    assert not main._is_waiting(forgotten[0])                              # the draft is gone from the checkpoint store


def test_runs_whose_checkpoints_are_gone_stop_counting_when_the_cap_is_reached(api, monkeypatch):
    """The count used to be rebuilt at every start. In a shared store it outlives the process, so entries for runs
    that no longer exist (a lost checkpoint store, a release that never reached the store, a starting replica
    that counted a run being decided) have to be taken out, or the caller is locked out for good."""
    monkeypatch.setattr(main, "MAX_HOLDS_PER_PRINCIPAL", 2)
    first, second = (api.post("/v1/query", json=QUESTION, headers=DANA).json() for _ in range(2))
    assert api.post("/v1/query", json=QUESTION, headers=DANA).status_code == 429          # truly at the cap: both are waiting
    for held in (first, second):
        main.forget_thread(main.CHECKPOINTER, held["thread_id"])                           # the checkpoint store was lost
    assert api.post("/v1/query", json=QUESTION, headers=DANA).status_code == 429          # checked a moment ago: not again yet
    monkeypatch.setattr(main, "_last_reconcile", [0.0])
    third = api.post("/v1/query", json=QUESTION, headers=DANA)
    assert third.status_code == 200 and third.json()["status"] == "HITL_REVIEW"
    assert set(main._held()) == {third.json()["thread_id"]}                                # the two lost runs are no longer counted
    # A run that is still waiting is never dropped by this, whoever asks.
    monkeypatch.setattr(main, "_last_reconcile", [0.0])
    main._reconcile_holds()
    assert set(main._held()) == {third.json()["thread_id"]}


def test_a_failed_release_is_cleaned_up_later(api, monkeypatch):
    monkeypatch.setattr(main, "MAX_HOLDS_PER_PRINCIPAL", 1)
    held = api.post("/v1/query", json=QUESTION, headers=DANA).json()
    monkeypatch.setattr(main, "_release", lambda thread_id: None)                          # the release never reached the store
    assert api.post(f"/v1/review/{held['thread_id']}", json={"approved": True}, headers=LEE).status_code == 200
    assert set(main._held()) == {held["thread_id"]}
    assert api.post("/v1/query", json=QUESTION, headers=DANA).json()["status"] == "HITL_REVIEW"   # not locked out by the stale entry


def test_a_requester_cannot_approve_their_own_run_under_another_spelling_of_their_name(api):
    asked = bearer("Avery.Admin@contoso.com", "Lakehouse.Admin")
    held = api.post("/v1/query", json=QUESTION, headers=asked).json()
    same_person = {"Authorization": "Bearer " + IDP.issue_user_token("avery.admin@contoso.com", "oid-rs-avery.admin@contoso.com", ["Lakehouse.Admin"])}
    assert api.post(f"/v1/review/{held['thread_id']}", json={"approved": True}, headers=same_person).status_code == 403
    assert api.post(f"/v1/review/{held['thread_id']}", json={"approved": True}, headers=LEE).status_code == 200


def test_the_total_cap_is_one_cap_and_is_checked_before_the_callers_own(api, monkeypatch):
    monkeypatch.setattr(main, "MAX_HOLDS_TOTAL", 2)
    fay = bearer("fay.fin@contoso.com", "Lakehouse.Finance")
    assert api.post("/v1/query", json=QUESTION, headers=DANA).json()["status"] == "HITL_REVIEW"
    assert api.post("/v1/query", json=QUESTION, headers=LEE).json()["status"] == "HITL_REVIEW"
    assert api.post("/v1/query", json=QUESTION, headers=fay).status_code in (200, 429)     # fay may be refused earlier for her role
    assert len(main._held()) == 2 and api.post("/v1/query", json=QUESTION, headers=DANA).status_code == 429


def test_liveness_does_not_wait_for_a_worker_thread():
    import inspect

    assert inspect.iscoroutinefunction(main.healthz)
