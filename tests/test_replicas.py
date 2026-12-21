"""Two replicas of a service, as two real processes, sharing what a deployment would share.

Real here: separate operating-system processes, real HTTP between the test and each of them, one SQLite state
store and one SQLite checkpoint file on this machine's disk. Simulated: the identity provider, the warehouse and
the agents; no load balancer (the test picks the replica for each request); no Postgres and no Redis, which are
what replicas on different hosts would need."""
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from auth import IDP

ROOT = Path(__file__).resolve().parents[1]
QUESTION = {"query": "What is the bearing temperature alarm limit for pump P-101?"}


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def replicas(tmp_path, monkeypatch):
    """start(kind, n, **env) -> base URLs of n running replicas. Tokens issued in the test are accepted by all."""
    key = secrets.token_hex(32)
    monkeypatch.setattr(IDP, "_key", bytes.fromhex(key))
    running, logs = [], []

    def start(kind, n, **extra):
        env = {**os.environ, "APP_ENV": "test", "TEST_SIGNING_KEY": key, "STATE_STORE": f"sqlite:///{tmp_path / 'state.db'}",
               "CHECKPOINT_BACKEND": "sqlite", "CHECKPOINT_SQLITE_PATH": str(tmp_path / "checkpoints.sqlite"), **extra}
        urls = []
        for _ in range(n):
            port = free_port()
            log = open(tmp_path / f"{kind}-{port}.log", "w+")      # a file, not a pipe: a full pipe would stop the replica
            running.append(subprocess.Popen([sys.executable, str(ROOT / "tests" / "replica.py"), kind, str(port)], env=env, cwd=ROOT,
                                            stdout=subprocess.DEVNULL, stderr=log, text=True))
            logs.append(log)
            urls.append(f"http://127.0.0.1:{port}")
        deadline = time.monotonic() + 90
        for url, process, log in zip(urls, running[-n:], logs[-n:], strict=True):
            while True:
                if process.poll() is not None:
                    log.seek(0)
                    raise AssertionError("a replica did not start: " + log.read()[-1500:])
                try:
                    httpx.get(url + ("/healthz" if kind == "api" else "/mcp"), timeout=2)
                    break
                except httpx.TransportError:
                    assert time.monotonic() < deadline, "a replica did not answer in time"
                    time.sleep(0.2)
        return urls

    yield start
    for process in running:
        process.terminate()
    for process in running:
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
    for log in logs:
        log.close()


def bearer(upn, role, oid=None):
    return {"Authorization": "Bearer " + IDP.issue_user_token(upn, oid or f"oid-{upn}", [role])}


def test_a_run_held_on_one_api_replica_is_decided_on_the_other_and_only_once(replicas):
    a, b = replicas("api", 2, TEST_MAX_HOLDS_PER_PRINCIPAL="2")
    dana, lee, avery = (bearer("dana.ops@contoso.com", "Lakehouse.Operator"), bearer("lee.admin@contoso.com", "Lakehouse.Admin"),
                        bearer("avery.admin@contoso.com", "Lakehouse.Admin"))
    with httpx.Client(timeout=60) as http:
        first = http.post(a + "/v1/query", json=QUESTION, headers=dana).json()
        second = http.post(b + "/v1/query", json=QUESTION, headers=dana).json()
        assert first["status"] == second["status"] == "HITL_REVIEW"
        # The cap on runs waiting for review is one cap: two are waiting, one made on each replica.
        third = http.post(a + "/v1/query", json=QUESTION, headers=dana)
        assert third.status_code == 429 and "Nothing was kept" in third.json()["detail"]
        # The other replica can see and decide a run it did not make.
        assert http.get(f"{b}/v1/review/{first['thread_id']}", headers=lee).status_code == 200
        decided = http.post(f"{b}/v1/review/{first['thread_id']}", json={"approved": True}, headers=lee)
        assert decided.status_code == 200 and decided.json()["status"] == "PASSED" and decided.json()["answer"]
        assert http.post(f"{a}/v1/review/{first['thread_id']}", json={"approved": True}, headers=avery).status_code == 404   # gone everywhere
        # The decision freed a place, and the replica that did not decide knows it.
        assert http.post(a + "/v1/query", json=QUESTION, headers=dana).json()["status"] == "HITL_REVIEW"

        # Two reviewers decide the same run at the same moment, one on each replica: one decision is made.
        results, together = [], threading.Barrier(2)

        def decide(url, who, approved):
            together.wait(30)
            results.append((approved, http.post(f"{url}/v1/review/{second['thread_id']}", json={"approved": approved}, headers=who)))

        threads = [threading.Thread(target=decide, args=(a, lee, True)), threading.Thread(target=decide, args=(b, avery, False))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        codes = sorted(r.status_code for _, r in results)
        assert codes == [200, 404], [r.text[:200] for _, r in results]
        approved, winner = next(pair for pair in results if pair[1].status_code == 200)
        assert winner.json()["status"] == ("PASSED" if approved else "REFUSED")


def rpc(http, url, headers, method, params, n=1):
    reply = http.post(url + "/mcp", json={"jsonrpc": "2.0", "id": n, "method": method, "params": params},
                      headers={**headers, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"})
    assert reply.status_code == 200, reply.text[:300]
    body = reply.text
    if "text/event-stream" in reply.headers.get("content-type", ""):
        body = next(line[5:] for line in body.splitlines() if line.startswith("data:"))
    return json.loads(body)


def test_any_mcp_replica_answers_any_request_and_they_count_one_partner_allowance(replicas, tmp_path):
    partners = tmp_path / "partners.json"
    partners.write_text(json.dumps([{"partner_id": "acme", "identities": ["oid-acme-dana"], "tools": ["find_tables", "search_manuals"],
                                     "domains": ["SCADA"], "calls_per_minute": 100, "calls_per_day": 5, "rows_per_day": 1000}]))
    a, b = replicas("mcp", 2, MCP_TENANCY="partners", MCP_PARTNERS_FILE=str(partners))
    dana = bearer("dana.ops@contoso.com", "Lakehouse.Operator", "oid-acme-dana")
    hello = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}
    call = {"name": "find_tables", "arguments": {"question": "pump telemetry"}}
    with httpx.Client(timeout=60) as http:
        assert "serverInfo" in rpc(http, a, dana, "initialize", hello)["result"]
        # No session was opened on b, and none is needed: the request carries its own token.
        listed = rpc(http, b, dana, "tools/list", {})["result"]["tools"]
        assert {"find_tables", "search_manuals"} <= {tool["name"] for tool in listed}
        texts = []
        for n, url in enumerate([b, a, b, a, b, a, b], start=1):
            result = rpc(http, url, dana, "tools/call", call, n)["result"]
            texts.append(" ".join(part.get("text", "") for part in result["content"]))
        assert not any("daily call allowance" in text for text in texts[:5]) and texts[0] and not texts[0].startswith("REFUSED")
        assert all("daily call allowance" in text for text in texts[5:])     # five in all, wherever they landed
        assert http.post(a + "/mcp", json={"jsonrpc": "2.0", "id": 9, "method": "tools/list", "params": {}},
                         headers={"Accept": "application/json, text/event-stream"}).status_code == 401   # no token, no answer
        # No listening stream is opened for anyone: it would be held open, uncounted, and nothing is ever sent on it.
        stream = {**dana, "Accept": "text/event-stream"}
        for url in (a, b):
            refused = http.get(url + "/mcp", headers=stream, timeout=5)
            assert refused.status_code == 405 and refused.headers["allow"] == "POST" and refused.content == b""
            assert http.get(url + "/mcp", timeout=5).status_code == 401                             # the health check's answer


def test_a_service_refuses_to_start_as_one_of_several_without_stores_they_share(tmp_path):
    """Terraform passes the task count. A count above one with a store only this process or host can see would
    run without error and give each replica its own limits, so the service stops instead."""
    from shared_state import replica_problems

    def problems(**env):
        saved = {k: os.environ.pop(k, None) for k in ("API_REPLICAS", "STATE_STORE", "CHECKPOINT_BACKEND")}
        os.environ.update(env)
        try:
            return replica_problems("API_REPLICAS", needs_shared_checkpoints=True)
        finally:
            for k in env:
                os.environ.pop(k, None)
            os.environ.update({k: v for k, v in saved.items() if v is not None})

    assert problems() == [] and problems(API_REPLICAS="1", STATE_STORE="memory") == []
    assert len(problems(API_REPLICAS="2")) == 2
    assert len(problems(API_REPLICAS="2", STATE_STORE=f"sqlite:///{tmp_path / 's.db'}", CHECKPOINT_BACKEND="postgres")) == 1
    assert len(problems(API_REPLICAS="3", STATE_STORE="redis://cache.internal:6379/0", CHECKPOINT_BACKEND="sqlite")) == 1
    assert problems(API_REPLICAS="3", STATE_STORE="rediss://cache.internal:6380/0", CHECKPOINT_BACKEND="postgres") == []
    assert problems(API_REPLICAS="two") == ["API_REPLICAS must be a whole number"]
    for kind, name in (("api", "API_REPLICAS"), ("mcp", "MCP_REPLICAS")):       # and the real processes do stop
        env = {**os.environ, "APP_ENV": "test", "TEST_SIGNING_KEY": secrets.token_hex(32), name: "2", "CHECKPOINT_BACKEND": "memory"}
        env.pop("STATE_STORE", None)
        target = "import main" if kind == "api" else "import runpy; runpy.run_module('mcp_server', run_name='__main__')"
        done = subprocess.run([sys.executable, "-c", target], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert done.returncode != 0 and "will not start" in done.stderr and f"{name}=2" in done.stderr, done.stderr[-800:]
