"""The shared store, and the three limits that live in it.

What is real here: the in-memory and SQLite backends, including several operating-system processes writing one
SQLite file. What is simulated: Redis is `fakeredis`, an emulator in this process. No Redis server, cluster,
failover or network fault has been exercised."""
import multiprocessing
import sqlite3
import threading

import fakeredis
import pytest
import redis

import shared_state
from schemas import DataDomain
from cost_controls import TeamBudgetExceeded, TeamBudgets, TeamBudgetUnavailable
from shared_state import Leases, MemoryStore, RedisStore, SqliteStore, StateUnavailable, store_from_url
from tenancy import Partner, PartnerLimits

BACKENDS = ["memory", "sqlite", "redis"]


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture(params=BACKENDS)
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStore()
    if request.param == "sqlite":
        return SqliteStore(str(tmp_path / "state.db"))
    return RedisStore(fakeredis.FakeRedis(decode_responses=True))


def add(n):
    def fn(value):
        total = (value or {"n": 0})["n"] + n
        return {"n": total}, total
    return fn


# -- the contract every backend has to meet ------------------------------------------------------------------------

def test_update_reads_writes_and_returns_the_result(store):
    assert store.read("a") is None
    assert store.update("a", add(2)) == 2 and store.update("a", add(3)) == 5
    assert store.read("a") == {"n": 5} and store.read("b") is None          # keys do not bleed into each other


def test_returning_none_deletes_the_key(store):
    store.update("a", add(1))
    assert store.update("a", lambda value: (None, "gone")) == "gone"
    assert store.read("a") is None and store.keys("") == []


def test_keys_lists_by_literal_prefix(store):
    for key in ("team:A", "team:B", "partner:x", "team*:odd", "teamX:odd"):
        store.update(key, add(1))
    assert store.keys("team:") == ["team:A", "team:B"]
    assert store.keys("team*") == ["team*:odd"]                              # "*" is a character here, not a wildcard
    assert store.keys("nothing") == []


def test_an_update_that_raises_changes_nothing(store):
    store.update("a", add(1))

    def broken(value):
        raise RuntimeError("the rule had a bug")

    with pytest.raises(RuntimeError):
        store.update("a", broken)
    with pytest.raises(TypeError):
        store.update("a", lambda value: ([1, 2], None))                      # not a dict
    with pytest.raises((TypeError, ValueError)):
        store.update("a", lambda value: ({"when": object()}, None))          # not JSON
    with pytest.raises(ValueError):
        store.update("a", lambda value: ({"n": float("nan")}, None))
    assert store.read("a") == {"n": 1}
    assert store.update("a", add(1)) == 2                                    # and the store still works afterwards


def test_no_update_is_lost_between_threads(store):
    def work():
        for _ in range(50):
            store.update("hits", add(1))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.read("hits") == {"n": 400}


# -- SQLite: real processes ------------------------------------------------------------------------------------------

def _hammer(path, times):
    s = SqliteStore(path)
    for _ in range(times):
        s.update("hits", add(1))


def _admit_from_another_process(path, results):
    limits = PartnerLimits(store=SqliteStore(path))
    acme = partner(calls_per_minute=1000, calls_per_day=30)
    results.put(sum(1 for _ in range(20) if limits.admit(acme, "search_manuals")[0] is None))


def test_separate_processes_sharing_a_sqlite_file_lose_no_update(tmp_path):
    path = str(tmp_path / "state.db")
    SqliteStore(path)
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_hammer, args=(path, 100)) for _ in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(60)
    assert [w.exitcode for w in workers] == [0, 0, 0, 0]
    assert SqliteStore(path).read("hits") == {"n": 400}


def test_separate_processes_share_one_partner_allowance(tmp_path):
    """Three processes each try 20 calls against a daily allowance of 30. In memory each would allow 20."""
    path = str(tmp_path / "state.db")
    SqliteStore(path)
    ctx = multiprocessing.get_context("spawn")
    results = ctx.Queue()
    workers = [ctx.Process(target=_admit_from_another_process, args=(path, results)) for _ in range(3)]
    for w in workers:
        w.start()
    admitted = [results.get(timeout=60) for _ in workers]
    for w in workers:
        w.join(60)
    assert sum(admitted) == 30


def test_a_sqlite_store_that_cannot_be_used_is_unavailable_not_empty(tmp_path):
    with pytest.raises(StateUnavailable):
        SqliteStore(str(tmp_path / "no-such-directory" / "state.db"))
    path = tmp_path / "state.db"
    store = SqliteStore(str(path), busy_seconds=0.05)
    store.update("a", add(1))
    other = sqlite3.connect(str(path), isolation_level=None)
    other.execute("BEGIN IMMEDIATE")                                         # someone else holds the write lock
    try:
        with pytest.raises(StateUnavailable):
            store.update("a", add(1))
    finally:
        other.execute("ROLLBACK")
    assert store.update("a", add(1)) == 2                                    # usable again once the lock is gone


def test_prune_drops_only_old_keys(tmp_path):
    store = SqliteStore(str(tmp_path / "state.db"))
    store.update("old", add(1))
    store._connection().execute("UPDATE state SET touched = touched - 10 * 86400 WHERE key = 'old'")
    store.update("new", add(1))
    assert store.prune() == 1 and store.keys("") == ["new"]


# -- Redis (emulated) ------------------------------------------------------------------------------------------------

def test_redis_redoes_an_update_when_someone_else_wrote_first():
    client = fakeredis.FakeRedis(decode_responses=True)
    store, calls = RedisStore(client), []

    def slow_add(value):
        calls.append(value)
        if len(calls) == 1:
            client.set("eap:a", '{"n":10}')                                  # another replica writes between read and write
        return {"n": (value or {"n": 0})["n"] + 1}, None

    store.update("a", slow_add)
    assert calls == [None, {"n": 10}] and store.read("a") == {"n": 11}       # ran twice; the other write was not lost


def test_redis_gives_up_rather_than_spin_forever(monkeypatch):
    client = fakeredis.FakeRedis(decode_responses=True)
    store, n = RedisStore(client), [0]

    def always_beaten(value):
        n[0] += 1
        client.set("eap:a", f'{{"n":{n[0]}}}')
        return {"n": -1}, None

    with pytest.raises(StateUnavailable):
        store.update("a", always_beaten)
    assert n[0] == shared_state.MAX_ATTEMPTS and store.read("a") == {"n": n[0]}


def test_redis_keys_expire_and_an_unreachable_server_is_unavailable():
    client = fakeredis.FakeRedis(decode_responses=True)
    RedisStore(client, ttl_seconds=60).update("a", add(1))
    assert 0 < client.ttl("eap:a") <= 60
    server = fakeredis.FakeServer()
    down = RedisStore(fakeredis.FakeRedis(server=server, decode_responses=True))
    server.connected = False
    for call in (lambda: down.update("a", add(1)), lambda: down.read("a"), lambda: down.keys("")):
        with pytest.raises(StateUnavailable) as caught:
            call()
        assert "ConnectionError" in str(caught.value) and caught.value.__cause__ is None


def test_redis_works_with_a_client_that_returns_bytes():
    store = RedisStore(fakeredis.FakeRedis())
    assert store.update("a", add(1)) == 1 and store.update("a", add(1)) == 2
    assert store.read("a") == {"n": 2} and store.keys("") == ["a"]


# -- choosing a backend ------------------------------------------------------------------------------------------------

def test_the_setting_picks_the_backend_and_a_misspelt_one_is_refused(tmp_path, monkeypatch):
    assert isinstance(store_from_url(""), MemoryStore) and isinstance(store_from_url(" memory "), MemoryStore)
    assert isinstance(store_from_url(f"sqlite:///{tmp_path / 'state.db'}"), SqliteStore)
    assert isinstance(store_from_url("redis://cache.internal:6379/0"), RedisStore)      # built, not connected
    for bad in ("sqlite:///", "sqlite://relative.db", "memcached://x", "Memory", "redis"):
        with pytest.raises(ValueError):
            store_from_url(bad)
    monkeypatch.setenv("STATE_STORE", f"sqlite:///{tmp_path / 'shared.db'}")
    first = shared_state.configured_store()
    assert isinstance(first, SqliteStore) and shared_state.configured_store() is first   # one store per setting
    monkeypatch.setenv("STATE_STORE", "memory")
    assert isinstance(shared_state.configured_store(), MemoryStore)


# -- the limits, counted by two replicas against one store ------------------------------------------------------------

class Down:
    def update(self, key, fn):
        raise StateUnavailable("down")

    def read(self, key):
        raise StateUnavailable("down")

    def keys(self, prefix):
        raise StateUnavailable("down")


def partner(**changes):
    base = dict(partner_id="acme", identities=frozenset({"oid-1"}), tools=frozenset({"run_sql", "search_manuals"}),
                domains=frozenset({DataDomain.SCADA}), calls_per_minute=3, calls_per_day=5, rows_per_day=1500)
    return Partner(**(base | changes))


def test_two_replicas_share_a_partners_call_and_row_allowances(store):
    clock = Clock()
    a, b, acme = PartnerLimits(clock, store), PartnerLimits(clock, store), partner()
    assert a.admit(acme, "search_manuals") == (None, 0) and b.admit(acme, "search_manuals") == (None, 0)
    assert a.admit(acme, "search_manuals") == (None, 0)
    refusal, _ = b.admit(acme, "search_manuals")                           # the fourth in a minute, on the other replica
    assert refusal and "last minute" in refusal
    clock.now += 61
    assert a.admit(acme, "run_sql") == (None, 1000)                          # reserves rows on replica a
    assert b.admit(acme, "run_sql") == (None, 500)                           # replica b sees what is left
    assert b.usage(acme) == {"calls_today": 5, "rows_today": 0, "calls_last_minute": 2, "rows_reserved": 1500}
    a.settle(acme, 1000, 40)
    b.settle(acme, 500, 7)
    assert a.usage(acme)["rows_today"] == 47 and a.usage(acme)["rows_reserved"] == 0
    assert "daily call allowance" in b.admit(acme, "search_manuals")[0]
    other = partner(partner_id="globex", identities=frozenset({"oid-2"}))
    assert a.admit(other, "search_manuals") == (None, 0)                   # another partner has its own counts
    clock.now += 86400
    assert b.admit(acme, "search_manuals") == (None, 0)                    # a new day


def test_a_partner_is_refused_when_the_store_is_down_and_settling_does_not_raise():
    limits = PartnerLimits(store=Down())
    assert limits.admit(partner(), "run_sql") == ("allowances cannot be checked right now", 0)
    limits.settle(partner(), 1000, 5)                                        # logged; the call already ran


def test_two_replicas_share_a_teams_token_allowance(store):
    clock = Clock()
    a, b = TeamBudgets({"OPS_ANALYST": 1000, "*": 300}, clock, store), TeamBudgets({"OPS_ANALYST": 1000, "*": 300}, clock, store)
    a.spend("OPS_ANALYST", {"total_tokens": 600, "estimated_cost_usd": 0.01, "model_calls": 1})
    b.check("OPS_ANALYST")
    b.spend("OPS_ANALYST", {"total_tokens": 600, "estimated_cost_usd": 0.02, "model_calls": 1})
    for replica in (a, b):
        with pytest.raises(TeamBudgetExceeded):
            replica.check("OPS_ANALYST")
    assert a.report() == b.report() == [{"team": "OPS_ANALYST", "requests_today": 2, "tokens_today": 1200, "token_allowance": 1000, "estimated_cost_usd_today": 0.03}]
    clock.now += 86400
    a.check("OPS_ANALYST")
    assert b.report()[0]["tokens_today"] == 0                                # yesterday is not shown as today


def test_a_team_is_refused_when_its_allowance_cannot_be_read_but_an_unlimited_team_is_not():
    with pytest.raises(TeamBudgetUnavailable):
        TeamBudgets({"*": 100}, store=Down()).check("OPS_ANALYST")
    unlimited = TeamBudgets({"OPS_ANALYST": 100}, store=Down())
    unlimited.check("OTHER")                                                 # no allowance, so nothing to read
    unlimited.spend("OTHER", {"total_tokens": 5})                            # lost and logged, not raised
    with pytest.raises(StateUnavailable):
        unlimited.report()


def test_leases_cap_what_runs_at_once_across_replicas_and_forget_a_dead_holder(store):
    clock = Clock()
    a, b = Leases(store, 2, 900, clock), Leases(store, 2, 900, clock)
    first, second = a.acquire("caller"), b.acquire("caller")
    assert first and second and first != second
    assert a.acquire("caller") is None and b.acquire("caller") is None
    assert b.acquire("someone-else")                                         # per owner
    b.release("caller", first)                                               # any replica can release
    third = a.acquire("caller")
    assert third and a.held("caller") == 2
    a.release("caller", "not-a-lease")                                       # releasing nothing frees nothing
    assert b.acquire("caller") is None
    clock.now += 901                                                         # the holders died without releasing
    assert a.held("caller") == 0 and a.acquire("caller")
    a.release("caller", second)
    a.release("caller", third)
    for bad in ((0, 900), (1, 0)):
        with pytest.raises(ValueError):
            Leases(store, *bad)


def test_a_fully_released_owner_leaves_nothing_behind(store):
    leases = Leases(store, 2)
    leases.release("caller", leases.acquire("caller"))
    assert store.keys("lease:") == []


def test_the_api_answers_503_not_an_unmetered_run_when_team_allowances_cannot_be_read(monkeypatch):
    from fastapi.testclient import TestClient

    import main
    from auth import IDP

    monkeypatch.setattr(main, "TEAM_BUDGETS", TeamBudgets({"*": 10**9}, store=Down()))
    ran = []
    monkeypatch.setattr(main.GRAPH, "invoke", lambda *a, **k: ran.append(a))
    client = TestClient(main.app)
    dana = IDP.issue_user_token("dana.ops@contoso.com", "oid-store-dana", ["Lakehouse.Operator"])
    admin = IDP.issue_user_token("ada.admin@contoso.com", "oid-store-ada", ["Lakehouse.Admin"])
    refused = client.post("/v1/query", json={"query": "What is the bearing temperature alarm limit for the centrifugal pumps?"},
                          headers={"Authorization": f"Bearer {dana}"})
    assert refused.status_code == 503 and ran == [] and "down" not in refused.text
    usage = client.get("/v1/usage", headers={"Authorization": f"Bearer {admin}"})
    assert usage.status_code == 200 and usage.json()["teams"] is None       # unknown, not zero
