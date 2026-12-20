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

def _hammer(path, times, together):
    s = SqliteStore(path, busy_seconds=30)
    together.wait(60)                                  # all processes start writing at the same moment
    for _ in range(times):
        s.update("hits", add(1))


def _admit_from_another_process(path, results, together):
    limits = PartnerLimits(store=SqliteStore(path, busy_seconds=30))
    acme = partner(calls_per_minute=10**6, calls_per_day=1500)
    together.wait(60)
    results.put(sum(1 for _ in range(1000) if limits.admit(acme, "search_manuals")[0] is None))


def test_separate_processes_sharing_a_sqlite_file_lose_no_update(tmp_path):
    path = str(tmp_path / "state.db")
    SqliteStore(path)
    ctx = multiprocessing.get_context("spawn")
    together = ctx.Barrier(4)
    workers = [ctx.Process(target=_hammer, args=(path, 1500, together)) for _ in range(4)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(120)
    assert [w.exitcode for w in workers] == [0, 0, 0, 0]
    assert SqliteStore(path).read("hits") == {"n": 6000}


def test_separate_processes_share_one_partner_allowance(tmp_path):
    """Three processes each try 1000 calls against a daily allowance of 1500. In memory each would allow 1000.
    Checked by removing the transaction from SqliteStore.update: both of these tests then fail."""
    path = str(tmp_path / "state.db")
    SqliteStore(path)
    ctx = multiprocessing.get_context("spawn")
    results, together = ctx.Queue(), ctx.Barrier(3)
    workers = [ctx.Process(target=_admit_from_another_process, args=(path, results, together)) for _ in range(3)]
    for w in workers:
        w.start()
    admitted = [results.get(timeout=120) for _ in workers]
    for w in workers:
        w.join(120)
    assert sum(admitted) == 1500 and max(admitted) < 1500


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
            client.set("eap:a", '{"m":"other","v":{"n":10}}')                # another replica writes between read and write
        return {"n": (value or {"n": 0})["n"] + 1}, None

    store.update("a", slow_add)
    assert calls == [None, {"n": 10}] and store.read("a") == {"n": 11}       # ran twice; the other write was not lost


def test_redis_gives_up_rather_than_spin_forever(monkeypatch):
    client = fakeredis.FakeRedis(decode_responses=True)
    store, n = RedisStore(client), [0]

    def always_beaten(value):
        n[0] += 1
        client.set("eap:a", f'{{"m":"other","v":{{"n":{n[0]}}}}}')
        return {"n": -1}, None

    with pytest.raises(StateUnavailable):
        store.update("a", always_beaten)
    assert n[0] == shared_state.MAX_ATTEMPTS and store.read("a") == {"n": n[0]}
    monkeypatch.setattr(RedisStore, "UPDATE_SECONDS", 0.0)                   # and after a set time, however few the attempts
    n[0] = 0
    with pytest.raises(StateUnavailable):
        store.update("a", always_beaten)
    assert n[0] == 0


class LosesTheReply:
    """A client whose transaction reaches the server and is applied, but whose reply never arrives. redis-py reports
    that as WatchError, the same as a real conflict. Scripted here; not a real network fault."""

    def __init__(self, client, times):
        self._client, self.left = client, times

    def __getattr__(self, name):
        return getattr(self._client, name)

    def pipeline(self):
        outer, pipe = self, self._client.pipeline()

        class Pipe:
            def __getattr__(self, name):
                return getattr(pipe, name)

            def execute(self):
                done = pipe.execute()
                if outer.left > 0:
                    outer.left -= 1
                    raise redis.WatchError("Watched variable changed.")
                return done

        return Pipe()


def test_redis_does_not_apply_an_update_twice_when_only_the_reply_was_lost():
    clock = Clock()
    store = RedisStore(LosesTheReply(fakeredis.FakeRedis(decode_responses=True), times=0))
    for lost in (1, 3):
        store._client.left = lost
        assert store.update("hits", add(1)) == store.read("hits")["n"]       # the result of the attempt that landed
    assert store.read("hits") == {"n": 2}
    store._client.left = 1
    budgets = TeamBudgets({"*": 10**6}, clock, store)
    budgets.spend("OPS_ANALYST", {"total_tokens": 1000, "estimated_cost_usd": 0.5, "model_calls": 1})
    assert budgets.report()[0] | {"token_allowance": 0} == {"team": "OPS_ANALYST", "requests_today": 1, "tokens_today": 1000, "token_allowance": 0, "estimated_cost_usd_today": 0.5}
    limits, acme = PartnerLimits(clock, store), partner()
    store._client.left = 1
    assert limits.admit(acme, "run_sql") == (None, 1000)
    store._client.left = 1
    limits.settle(acme, 1000, 10)
    assert limits.usage(acme) == {"calls_today": 1, "rows_today": 10, "calls_last_minute": 1, "rows_reserved": 0}
    store._client.left = 1
    assert store.update("hits", lambda value: (None, "gone")) == "gone"      # an emptied key keeps the mark, so this holds too
    assert store.read("hits") is None and "hits" not in store.keys("")
    assert store.update("hits", add(5)) == 5                                 # and the key can be used again


def test_a_damaged_value_is_unavailable_never_an_unused_allowance(tmp_path):
    clock = Clock()
    raw = fakeredis.FakeRedis(decode_responses=True)
    sqlite_store = SqliteStore(str(tmp_path / "state.db"))
    memory = MemoryStore()

    def damage(store, key, text):
        if store is memory:
            memory._values[key] = text
        elif store is sqlite_store:
            sqlite_store._connection().execute("INSERT OR REPLACE INTO state (key, value, touched) VALUES (?, ?, 0)", (key, text))
        else:
            raw.set("eap:" + key, text)

    for store in (memory, sqlite_store, RedisStore(raw)):
        for text in ("not json", "[]", "0", '"text"', '{"m":1,"v":{}}' if not isinstance(store, (MemoryStore, SqliteStore)) else "null"):
            damage(store, "partner:acme", text)
            damage(store, "team:OPS_ANALYST", text)
            with pytest.raises(StateUnavailable):
                store.read("partner:acme")
            with pytest.raises(StateUnavailable):
                store.update("partner:acme", add(1))
            assert PartnerLimits(clock, store).admit(partner(), "run_sql") == ("allowances cannot be checked right now", 0)
            PartnerLimits(clock, store).settle(partner(), 0, 5)              # does not raise
            budgets = TeamBudgets({"*": 100}, clock, store)
            with pytest.raises(TeamBudgetUnavailable):
                budgets.check("OPS_ANALYST")
            budgets.spend("OPS_ANALYST", {"total_tokens": 5})                # does not raise
    # A value of the right outer shape whose fields are wrong: the rule fails, and that is a refusal too.
    memory._values["partner:acme"] = '{"recent":"x","calls":"many"}'
    memory._values["team:OPS_ANALYST"] = '{"day":"today","tokens":[]}'
    assert PartnerLimits(clock, memory).admit(partner(), "run_sql")[0] == "allowances cannot be checked right now"
    with pytest.raises(TeamBudgetUnavailable):
        TeamBudgets({"*": 100}, clock, memory).check("OPS_ANALYST")


def test_a_bad_redis_address_is_refused_without_repeating_it():
    with pytest.raises(ValueError) as caught:
        store_from_url("redis://:hunter2/part2@cache.internal:6379/0")
    assert "hunter2" not in str(caught.value) and caught.value.__cause__ is None and caught.value.__suppress_context__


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


def test_a_reservation_nobody_settled_is_gone_the_next_day_not_for_good(store):
    clock = Clock()
    limits, acme = PartnerLimits(clock, store), partner(calls_per_minute=100, calls_per_day=100)
    assert limits.admit(acme, "run_sql") == (None, 1000) and limits.admit(acme, "run_sql") == (None, 500)
    assert "row allowance" in limits.admit(acme, "run_sql")[0]               # the two holders died without settling
    clock.now += 86400
    assert limits.usage(acme)["rows_reserved"] == 0 and limits.admit(acme, "run_sql") == (None, 1000)


def test_tenancy_refuses_a_partner_when_the_store_is_down(tmp_path):
    from auth import IDP, authenticate_user
    from tenancy import PartnerRegistry, Tenancy

    acme = partner()
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), partner_surface=True)
    admitted = Tenancy(PartnerRegistry([acme]), PartnerLimits(store=Down())).admit(ctx, "run_sql", "trace-1")
    assert admitted.refusal and "cannot be checked" in admitted.refusal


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
    priced = TeamBudgets({})
    priced.spend("OTHER", {"total_tokens": 5, "estimated_cost_usd": float("inf"), "model_calls": 1})   # a price that is not a number
    assert priced.report() == [{"team": "OTHER", "requests_today": 1, "tokens_today": 5, "token_allowance": None, "estimated_cost_usd_today": None}]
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


def test_a_review_is_not_resumed_when_allowances_cannot_be_read_and_the_hold_is_kept(monkeypatch):
    from fastapi.testclient import TestClient

    import main
    from auth import IDP
    from graph import AgentDeps, build_graph
    from schemas import Citation

    def fabricating(query, passages):
        return "Pump is fine.", [Citation(passage_id=passages[0].passage_id, snippet="this snippet was invented by the model, not the source")]

    monkeypatch.setattr(main, "GRAPH", build_graph(AgentDeps(synthesizer=fabricating), checkpointer=main.CHECKPOINTER))
    client = TestClient(main.app)
    dana = {"Authorization": "Bearer " + IDP.issue_user_token("dana.ops@contoso.com", "oid-hold-dana", ["Lakehouse.Operator"])}
    lee = {"Authorization": "Bearer " + IDP.issue_user_token("lee.admin@contoso.com", "oid-hold-lee", ["Lakehouse.Admin"])}
    paused = client.post("/v1/query", json={"query": "What is the bearing temperature alarm limit for pump P-101?"}, headers=dana).json()
    assert paused["status"] == "HITL_REVIEW"
    working = main.TEAM_BUDGETS
    monkeypatch.setattr(main, "TEAM_BUDGETS", TeamBudgets({"*": 10**9}, store=Down()))
    assert client.post(f"/v1/review/{paused['thread_id']}", json={"approved": True}, headers=lee).status_code == 503
    monkeypatch.setattr(main, "TEAM_BUDGETS", working)
    assert client.post(f"/v1/review/{paused['thread_id']}", json={"approved": False}, headers=lee).status_code == 200   # still there to decide
