"""The shared store, and the three limits that live in it.

What is real here: the in-memory and SQLite backends, including several operating-system processes writing one
SQLite file.

Redis is tested twice. Always against `fakeredis`, an emulator in this process. And, when TEST_REDIS_URL is set,
against the one Redis server at that address, through the client that `store_from_url` builds: threads, several
operating-system processes, two clients sharing the limits, key expiry, and faults made on purpose by a small relay
in this file that sits between the client and the server on localhost and drops, holds back or slows a
transaction's request or its reply, with and without another writer changing the key before the retry. The CI
workflow sets TEST_REDIS_URL to a `redis:7` container and REQUIRE_REAL_REDIS=1, which turns a missing server into
a failure instead of a skip. Without TEST_REDIS_URL those tests are skipped (`pytest -rs` lists them) and only
the emulator ran.

Not exercised anywhere: a cluster, a failover, eviction, a network partition, a managed service."""
import multiprocessing
import os
import socket
import sqlite3
import threading
import time
import uuid
from urllib.parse import urlsplit

import fakeredis
import pytest
import redis

import shared_state
from schemas import DataDomain
from cost_controls import TeamBudgetExceeded, TeamBudgets, TeamBudgetUnavailable
from shared_state import Leases, MemoryStore, RedisStore, SqliteStore, StateUnavailable, store_from_url
from tenancy import Partner, PartnerLimits

BACKENDS = ["memory", "sqlite", "fakeredis", "redis-server"]
REDIS_BACKENDS = ["fakeredis", "redis-server"]
_answered: dict[str, str | None] = {}                 # address -> why it did not answer, or None; asked once per run


def no_real_server(reason: str):
    """A real-server test cannot run. That is a skip, unless REQUIRE_REAL_REDIS says a server is required: then it
    is a failure, so a run that was meant to use a server cannot pass without one. A value that is neither a yes
    nor a no is a failure too, instead of being read as a no."""
    setting = os.environ.get("REQUIRE_REAL_REDIS", "").strip().lower()
    if setting in ("1", "true", "yes", "on"):
        pytest.fail(reason)
    if setting not in ("", "0", "false", "no", "off"):
        pytest.fail("REQUIRE_REAL_REDIS must be 1, true, yes or on, or else 0, false, no, off or unset. It is none of those.")
    pytest.skip(reason)


def real_redis_url() -> str:
    """The address of the Redis server to test against, or `no_real_server` when TEST_REDIS_URL is not set or
    nothing answers there. The address is never put in a message; it can hold a password."""
    url = os.environ.get("TEST_REDIS_URL", "").strip()
    if not url:
        no_real_server("TEST_REDIS_URL is not set, so there is no Redis server to test against (the emulator tests still run).")
    if url not in _answered:
        try:
            store_from_url(url)._client.ping()
            _answered[url] = None
        except Exception as err:  # noqa: BLE001
            _answered[url] = type(err).__name__
    if _answered[url]:
        no_real_server(f"TEST_REDIS_URL is set but no Redis server answered there ({_answered[url]}).")
    return url


class RedisBackend:
    """One Redis to test against: the emulator, or the server at TEST_REDIS_URL. Each test gets its own key prefix,
    and on the server only the database named in the address is used and only this test's keys are removed."""

    def __init__(self, kind: str) -> None:
        self.url = real_redis_url() if kind == "redis-server" else None
        self.prefix = f"eap-test:{uuid.uuid4().hex}:"
        self._emulator = fakeredis.FakeServer()

    def client(self, decode_responses: bool = True, url: str | None = None):
        """A new client with its own connections. On the server it is the one `store_from_url` builds."""
        if self.url is None:
            return fakeredis.FakeRedis(server=self._emulator, decode_responses=decode_responses)
        if decode_responses:
            return store_from_url(url or self.url)._client
        return redis.Redis.from_url(self.url, socket_timeout=2.0, socket_connect_timeout=2.0)

    def store(self, client=None, **settings) -> RedisStore:
        return RedisStore(client or self.client(), prefix=self.prefix, **settings)

    def cleanup(self) -> None:
        if self.url is not None:
            client = self.client()
            for name in list(client.scan_iter(match=self.prefix + "*", count=500)):
                client.delete(name)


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
    backend = RedisBackend(request.param)
    request.addfinalizer(backend.cleanup)
    return backend.store()


@pytest.fixture(params=REDIS_BACKENDS)
def redis_backend(request):
    backend = RedisBackend(request.param)
    request.addfinalizer(backend.cleanup)
    return backend


@pytest.fixture
def redis_server():
    backend = RedisBackend("redis-server")
    yield backend
    backend.cleanup()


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
    for key in ("team:A", "team:B", "partner:x", "team*:odd", "teamX:odd", "team?:odd", "team[X]:odd", "team\\:odd"):
        store.update(key, add(1))
    assert store.keys("team:") == ["team:A", "team:B"]
    assert store.keys("team*") == ["team*:odd"]                              # "*" is a character here, not a wildcard
    assert store.keys("team?") == ["team?:odd"] and store.keys("team[X]") == ["team[X]:odd"]
    assert store.keys("team\\") == ["team\\:odd"] and store.keys("team[") == ["team[X]:odd"]
    assert store.keys("nothing") == [] and len(store.keys("")) == 8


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


# -- real processes ----------------------------------------------------------------------------------------------------

def run_together(workers, collect=lambda: None):
    """Start the processes, collect, wait for them, and leave none behind whatever happened."""
    try:
        for w in workers:
            w.start()
        collected = collect()
        for w in workers:
            w.join(120)
        return collected
    finally:
        for w in workers:
            if w.is_alive():
                w.terminate()
                w.join(5)
            if w.is_alive():
                w.kill()
                w.join(5)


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
    run_together(workers)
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
    admitted = run_together(workers, lambda: [results.get(timeout=120) for _ in workers])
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


# -- Redis: the emulator, and the server at TEST_REDIS_URL when there is one ----------------------------------------------

def test_a_run_that_requires_a_redis_server_fails_without_one_instead_of_skipping(monkeypatch):
    monkeypatch.delenv("TEST_REDIS_URL", raising=False)
    monkeypatch.delenv("REQUIRE_REAL_REDIS", raising=False)
    with pytest.raises(pytest.skip.Exception):
        real_redis_url()
    monkeypatch.setenv("REQUIRE_REAL_REDIS", "1")
    with pytest.raises(pytest.fail.Exception):
        real_redis_url()
    with nothing_listening() as port:
        monkeypatch.setenv("TEST_REDIS_URL", f"redis://:hunter2@127.0.0.1:{port}/15")
        with pytest.raises(pytest.fail.Exception) as caught:
            real_redis_url()
        assert "ConnectionError" in str(caught.value) and "hunter2" not in str(caught.value)
        monkeypatch.setenv("REQUIRE_REAL_REDIS", "0")
        with pytest.raises(pytest.skip.Exception):
            real_redis_url()
        for yes in ("true", " YES ", "on"):
            monkeypatch.setenv("REQUIRE_REAL_REDIS", yes)
            with pytest.raises(pytest.fail.Exception, match="no Redis server answered"):
                real_redis_url()
        monkeypatch.setenv("REQUIRE_REAL_REDIS", "maybe")                    # not a yes and not a no: said loudly
        with pytest.raises(pytest.fail.Exception, match="REQUIRE_REAL_REDIS must be"):
            real_redis_url()
    monkeypatch.setenv("REQUIRE_REAL_REDIS", "1")
    with pytest.raises(pytest.fail.Exception, match="plain TCP"):
        Relay("rediss://127.0.0.1:1/15")                                     # the relay cannot run: also a failure, not a skip


def test_redis_redoes_an_update_when_someone_else_wrote_first(redis_backend):
    client = redis_backend.client()
    store, calls = redis_backend.store(client), []

    def slow_add(value):
        calls.append(value)
        if len(calls) == 1:
            client.set(redis_backend.prefix + "a", '{"m":"other","v":{"n":10}}')   # another replica writes between read and write
        return {"n": (value or {"n": 0})["n"] + 1}, None

    store.update("a", slow_add)
    assert calls == [None, {"n": 10}] and store.read("a") == {"n": 11}       # ran twice; the other write was not lost


def test_redis_gives_up_rather_than_spin_forever(redis_backend, monkeypatch):
    client = redis_backend.client()
    store, n = redis_backend.store(client), [0]
    monkeypatch.setattr(RedisStore, "BACKOFF_CAP_SECONDS", 0.0)              # the waits are tested below; here they only cost time

    def always_beaten(value):
        n[0] += 1
        client.set(redis_backend.prefix + "a", f'{{"m":"other","v":{{"n":{n[0]}}}}}')
        return {"n": -1}, None

    with pytest.raises(StateUnavailable):
        store.update("a", always_beaten)
    assert n[0] == shared_state.MAX_ATTEMPTS and store.read("a") == {"n": n[0]}
    monkeypatch.setattr(RedisStore, "UPDATE_SECONDS", 0.0)                   # and after a set time, however few the attempts
    n[0] = 0
    with pytest.raises(StateUnavailable):
        store.update("a", always_beaten)
    assert n[0] == 0


def test_redis_waits_a_random_moment_after_being_beaten_and_not_before(redis_backend, monkeypatch):
    client = redis_backend.client()
    store, waits, n = redis_backend.store(client), [], [0]
    monkeypatch.setattr(shared_state, "_sleep", waits.append)
    store.update("a", add(1))
    assert waits == []                                                       # nobody in the way: no wait

    def beaten_three_times(value):
        n[0] += 1
        if n[0] <= 3:
            client.set(redis_backend.prefix + "a", f'{{"m":"other","v":{{"n":{n[0] * 10}}}}}')
        return add(1)(value)

    assert store.update("a", beaten_three_times) == 31
    assert len(waits) == 3 and all(0 <= w <= RedisStore.BACKOFF_CAP_SECONDS for w in waits) and len(set(waits)) == 3
    longest = sum(min(RedisStore.BACKOFF_CAP_SECONDS, 0.0005 * 2 ** attempt) for attempt in range(1, shared_state.MAX_ATTEMPTS))
    assert longest < RedisStore.UPDATE_SECONDS                               # every wait at its longest still fits in the deadline


class LosesTheReply:
    """A client whose transaction reaches the server and is applied, but whose reply never arrives. redis-py reports
    that as WatchError, the same as a real conflict. Scripted here, in the client, whichever Redis is behind it; not a
    network fault. The relay tests further down lose a real reply on a real connection."""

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


def test_redis_does_not_apply_an_update_twice_when_only_the_reply_was_lost(redis_backend):
    """Scripted: the loss is raised by the wrapper above."""
    clock = Clock()
    store = redis_backend.store(LosesTheReply(redis_backend.client(), times=0))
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
    assert store.update("hits", lambda value: (None, "gone")) == "gone"      # and for an emptied key too
    assert store.read("hits") is None and "hits" not in store.keys("")
    assert store.update("hits", add(5)) == 5                                 # and the key can be used again


def test_a_lost_reply_then_another_writer_does_not_apply_the_update_twice(redis_backend, monkeypatch):
    """Scripted, like the test above. The reply is lost, and before the retry looks, another replica writes the same
    key. The value then no longer shows that the first attempt landed; the update's own done key does."""
    raw = redis_backend.client()
    victim, other, calls = redis_backend.store(LosesTheReply(raw, times=0)), redis_backend.store(), []

    def counted(value):
        calls.append(value)
        return add(1)(value)

    monkeypatch.setattr(shared_state, "_sleep", lambda seconds: other.update("hits", add(100)) if len(calls) == 1 else None)
    victim._client.left = 1
    assert victim.update("hits", counted) == 1                               # the result of the attempt that landed
    assert calls == [None] and other.read("hits") == {"n": 101}              # not 102: the rule ran once
    assert other.keys("") == ["hits"] and victim.keys("") == ["hits"]        # the done keys are there, and are not listed
    records = list(raw.scan_iter(match=redis_backend.prefix + "~done:*"))
    assert len(records) == 2 and all(0 < raw.ttl(name) <= RedisStore.DONE_TTL_SECONDS for name in records)
    for call in (lambda: victim.update("~done:x", add(1)), lambda: victim.read("~done:x")):
        with pytest.raises(ValueError):
            call()
    clock, acme = Clock(), partner(calls_per_minute=100, calls_per_day=100, rows_per_day=3000)
    limits, peer = PartnerLimits(clock, victim), PartnerLimits(clock, other)
    monkeypatch.setattr(shared_state, "_sleep", lambda seconds: None)
    assert [limits.admit(acme, "run_sql"), peer.admit(acme, "run_sql"), peer.admit(acme, "run_sql")] == [(None, 1000)] * 3
    monkeypatch.setattr(shared_state, "_sleep", lambda seconds: peer.admit(acme, "search_manuals"))
    victim._client.left = 1
    limits.settle(acme, 1000, 10)                                            # settled twice, it would free a peer's 1000 rows too
    assert peer.usage(acme) == {"calls_today": 4, "rows_today": 10, "calls_last_minute": 4, "rows_reserved": 2000}


def test_a_damaged_value_is_unavailable_never_an_unused_allowance(redis_backend, tmp_path):
    clock = Clock()
    raw = redis_backend.client()
    sqlite_store = SqliteStore(str(tmp_path / "state.db"))
    memory = MemoryStore()

    def damage(store, key, text):
        if store is memory:
            memory._values[key] = text
        elif store is sqlite_store:
            sqlite_store._connection().execute("INSERT OR REPLACE INTO state (key, value, touched) VALUES (?, ?, 0)", (key, text))
        else:
            raw.set(redis_backend.prefix + key, text)

    for store in (memory, sqlite_store, redis_backend.store(raw)):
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


def test_redis_keys_expire(redis_backend):
    client = redis_backend.client()
    store, name = redis_backend.store(client), redis_backend.prefix + "a"
    store.update("a", add(1))
    assert shared_state.KEY_TTL_SECONDS - 60 < client.ttl(name) <= shared_state.KEY_TTL_SECONDS
    store.update("a", lambda value: (None, None))
    assert 0 < client.ttl(name) <= RedisStore.EMPTIED_TTL_SECONDS            # emptied: the mark only, and not for long
    assert client.exists(name) == 1 and store.read("a") is None
    store.update("a", add(1))
    assert client.ttl(name) > RedisStore.EMPTIED_TTL_SECONDS                 # written again: the long life again
    brief = redis_backend.store(client, ttl_seconds=2)
    brief.update("b", add(1))
    assert 0 < client.pttl(redis_backend.prefix + "b") <= 2000
    waited = time.monotonic()
    while client.exists(redis_backend.prefix + "b") and time.monotonic() - waited < 10:
        time.sleep(0.1)
    assert brief.read("b") is None and brief.keys("") == ["a"]               # the server dropped it; nothing here did


def test_a_disconnected_emulator_is_unavailable():
    server = fakeredis.FakeServer()
    down = RedisStore(fakeredis.FakeRedis(server=server, decode_responses=True))
    server.connected = False
    for call in (lambda: down.update("a", add(1)), lambda: down.read("a"), lambda: down.keys("")):
        with pytest.raises(StateUnavailable) as caught:
            call()
        assert "ConnectionError" in str(caught.value) and caught.value.__cause__ is None


def test_redis_works_with_a_client_that_returns_bytes(redis_backend):
    store = redis_backend.store(redis_backend.client(decode_responses=False))
    assert store.update("a", add(1)) == 1 and store.update("a", add(1)) == 2
    assert store.read("a") == {"n": 2} and store.keys("") == ["a"]


def test_two_replicas_with_their_own_connections_share_every_limit(redis_backend):
    """Two clients, each with its own connections, as two replicas would have. One keyspace."""
    clock = Clock()
    one, two = redis_backend.store(), redis_backend.store()
    assert one._client is not two._client
    a, b, acme = PartnerLimits(clock, one), PartnerLimits(clock, two), partner(calls_per_minute=100)
    assert a.admit(acme, "run_sql") == (None, 1000) and b.admit(acme, "run_sql") == (None, 500)
    assert "row allowance" in a.admit(acme, "run_sql")[0]
    a.settle(acme, 1000, 40)
    b.settle(acme, 500, 7)
    assert a.usage(acme) == b.usage(acme) == {"calls_today": 2, "rows_today": 47, "calls_last_minute": 2, "rows_reserved": 0}
    assert [r.admit(acme, "search_manuals") for r in (b, a, b)] == [(None, 0)] * 3
    assert "daily call allowance" in a.admit(acme, "search_manuals")[0]      # five a day, counted across both
    spent_a, spent_b = TeamBudgets({"*": 1000}, clock, one), TeamBudgets({"*": 1000}, clock, two)
    spent_a.spend("OPS_ANALYST", {"total_tokens": 600, "estimated_cost_usd": 0.01, "model_calls": 1})
    spent_b.check("OPS_ANALYST")
    spent_b.spend("OPS_ANALYST", {"total_tokens": 600, "estimated_cost_usd": 0.02, "model_calls": 1})
    for replica in (spent_a, spent_b):
        with pytest.raises(TeamBudgetExceeded):
            replica.check("OPS_ANALYST")
    assert spent_a.report() == spent_b.report() and spent_a.report()[0]["tokens_today"] == 1200
    held_a, held_b = Leases(one, 2, 900, clock), Leases(two, 2, 900, clock)
    first, second = held_a.acquire("caller"), held_b.acquire("caller")
    assert first and second and held_a.acquire("caller") is None and held_b.acquire("caller") is None
    held_b.release("caller", first)                                          # the other replica releases it
    assert held_a.held("caller") == 1 and held_a.acquire("caller")
    clock.now += 901
    assert held_b.held("caller") == 0 and held_b.acquire("caller")


# -- Redis: the real client against addresses on this machine, no Redis needed -------------------------------------------

class nothing_listening:
    """A port on this machine that refuses connections for as long as the block lasts: bound, never listening."""

    def __enter__(self) -> int:
        self._socket = socket.socket()
        self._socket.bind(("127.0.0.1", 0))
        return self._socket.getsockname()[1]

    def __exit__(self, *exc) -> None:
        self._socket.close()


def test_a_closed_port_is_unavailable_at_once_through_the_real_client():
    with nothing_listening() as port:
        down = store_from_url(f"redis://:hunter2@127.0.0.1:{port}/15")
        for call in (lambda: down.update("a", add(1)), lambda: down.read("a"), lambda: down.keys("")):
            started = time.monotonic()
            with pytest.raises(StateUnavailable) as caught:
                call()
            assert time.monotonic() - started < RedisStore.UPDATE_SECONDS
            assert "ConnectionError" in str(caught.value) and caught.value.__cause__ is None
            assert "hunter2" not in str(caught.value) and str(port) not in str(caught.value)
        assert PartnerLimits(Clock(), down).admit(partner(), "run_sql") == ("allowances cannot be checked right now", 0)


def test_a_server_that_accepts_and_never_answers_is_unavailable_after_the_socket_timeout():
    """Something is listening but is not Redis and says nothing. The client waits its 2 second socket timeout once."""
    listener = socket.socket()
    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)                               # the kernel completes the connection; nobody ever replies
        silent = store_from_url(f"redis://127.0.0.1:{listener.getsockname()[1]}/15")
        started = time.monotonic()
        with pytest.raises(StateUnavailable) as caught:
            silent.update("a", add(1))
        assert 1.5 < time.monotonic() - started < RedisStore.UPDATE_SECONDS and "TimeoutError" in str(caught.value)
    finally:
        listener.close()


# -- Redis: a real server only (skipped without TEST_REDIS_URL) ----------------------------------------------------------

def _hammer_redis(url, prefix, times, together):
    s = RedisStore(store_from_url(url)._client, prefix=prefix)
    s.read("hits")                                     # connected before the start, so the writes overlap
    together.wait(60)
    for _ in range(times):
        s.update("hits", add(1))


def _admit_through_redis_from_another_process(url, prefix, results, together):
    limits = PartnerLimits(store=RedisStore(store_from_url(url)._client, prefix=prefix))
    acme = partner(calls_per_minute=10**6, calls_per_day=600)
    limits.usage(acme)
    together.wait(60)
    results.put(sum(1 for _ in range(400) if limits.admit(acme, "search_manuals")[0] is None))


def test_separate_processes_sharing_a_redis_server_lose_no_update(redis_server):
    """Shows no update is lost. It is also where writers being starved was first seen, but it does not guard the
    wait between attempts: with the wait removed it still passes about nine times in ten."""
    ctx = multiprocessing.get_context("spawn")
    together = ctx.Barrier(4)
    workers = [ctx.Process(target=_hammer_redis, args=(redis_server.url, redis_server.prefix, 500, together)) for _ in range(4)]
    run_together(workers)
    assert [w.exitcode for w in workers] == [0, 0, 0, 0]                     # 1 means an update was refused as too contended
    assert redis_server.store().read("hits") == {"n": 2000}


def test_separate_processes_share_one_partner_allowance_through_a_redis_server(redis_server):
    """Three processes each try 400 calls against a daily allowance of 600. In memory each would allow 400.
    Checked by taking the WATCH out of RedisStore.update: this test and the one above then fail."""
    ctx = multiprocessing.get_context("spawn")
    results, together = ctx.Queue(), ctx.Barrier(3)
    workers = [ctx.Process(target=_admit_through_redis_from_another_process, args=(redis_server.url, redis_server.prefix, results, together))
               for _ in range(3)]
    admitted = run_together(workers, lambda: [results.get(timeout=120) for _ in workers])
    assert sum(admitted) == 600 and max(admitted) < 600


class Relay:
    """Sits between the client and the Redis server on localhost and passes bytes both ways, until told to break one
    transaction. A real connection and a real server; the fault is made here on purpose, not met in the wild.

      request   the transaction never reaches the server; the connection closes.
      reply     the server applies the transaction; its reply is thrown away and the connection closes.
      silence   the server applies the transaction; its reply is thrown away and the connection stays open.
      late      the transaction is held here and the client hears nothing. `release()` then lets it through to the
                server, whose reply is thrown away: a transaction that arrives after the client has given up on it.
      slow      nothing is lost; every reply is held back for `delay` seconds."""

    EXEC = b"*1\r\n$4\r\nEXEC\r\n"                       # the command as the client sends it, not the letters in a key

    def __init__(self, url: str) -> None:
        parts = urlsplit(url)
        if parts.scheme != "redis":
            no_real_server("The relay speaks plain TCP only, and TEST_REDIS_URL is not a redis:// address.")
        self._target, self.fault, self.left, self.delay = (parts.hostname, parts.port or 6379), None, 0, 0.0
        self._sockets, self._threads, self._held, self._answered = [], [], [], threading.Event()
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(16)
        self.port = self._listener.getsockname()[1]
        login = parts.netloc.rpartition("@")[0]
        self.url = parts._replace(netloc=(login + "@" if login else "") + f"127.0.0.1:{self.port}").geturl()
        self._start(self._accept)

    def _start(self, target, *args) -> None:
        thread = threading.Thread(target=target, args=args, daemon=True)
        self._threads.append(thread)
        thread.start()

    def close(self) -> bool:
        """Stops listening, ends every connection and waits for the threads. True when all of them ended."""
        for sock in [self._listener, *self._sockets]:
            self._hang_up(sock)                          # shutdown first: close alone does not wake accept() or recv()
        for thread in list(self._threads):
            thread.join(5)
        return not any(thread.is_alive() for thread in self._threads)

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
                self._sockets.append(client)
                server = socket.create_connection(self._target)
                self._sockets.append(server)
            except OSError:
                return
            broken: list[str] = []
            self._start(self._to_server, client, server, broken)
            self._start(self._to_client, client, server, broken)

    def _to_server(self, client, server, broken) -> None:
        try:
            while data := client.recv(65536):
                if self.left > 0 and self.fault in ("request", "reply", "silence", "late") and self.EXEC in data:
                    self.left -= 1
                    broken.append(self.fault)
                    if self.fault == "request":
                        self._hang_up(client)
                        break
                if "late" in broken:
                    self._held.append((server, data))
                    continue
                server.sendall(data)
        except OSError:
            pass
        finally:
            if "late" not in broken:                     # a held transaction still needs its way to the server
                self._hang_up(server)

    def _to_client(self, client, server, broken) -> None:
        try:
            while data := server.recv(65536):
                if "reply" in broken:
                    break
                if "silence" in broken:
                    continue
                if "late" in broken:
                    self._answered.set()                 # the server has dealt with the released transaction
                    continue
                if self.fault == "slow":
                    time.sleep(self.delay)
                client.sendall(data)
        except OSError:
            pass
        finally:
            if "silence" not in broken and "late" not in broken:
                self._hang_up(client)

    def release(self) -> None:
        """Let the held transaction reach the server, and wait until the server has answered it."""
        (server, data), = self._held
        server.sendall(data)
        assert self._answered.wait(5)

    @staticmethod
    def _hang_up(sock) -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()


@pytest.fixture
def relay(redis_server):
    relay = Relay(redis_server.url)
    yield relay
    assert relay.close(), "the relay left a thread running"
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", relay.port), timeout=1)       # and nothing listens there any more


@pytest.mark.parametrize("fault", ["request", "reply", "silence"])
def test_a_transaction_broken_on_the_wire_is_applied_exactly_once(redis_server, relay, fault):
    """The update's request or its reply is lost on a real connection to the server, with nobody else writing the
    key. Either way the caller gets the result of one application and the server holds one application."""
    store, direct, calls = redis_server.store(redis_server.client(url=relay.url)), redis_server.store(), []

    def counted(value):
        calls.append(value)
        return add(1)(value)

    assert store.update("hits", counted) == 1
    relay.fault, relay.left = fault, 1
    started = time.monotonic()
    assert store.update("hits", counted) == 2
    assert relay.left == 0 and direct.read("hits") == {"n": 2}
    assert calls == ([None, {"n": 1}, {"n": 1}] if fault == "request" else [None, {"n": 1}])   # redone only if it never landed
    assert time.monotonic() - started < RedisStore.UPDATE_SECONDS            # "silence" costs one socket timeout
    relay.fault, relay.left = fault, 1
    assert store.update("hits", lambda value: (None, "gone")) == "gone" and direct.read("hits") is None
    assert store.update("hits", counted) == 1 and direct.keys("") == ["hits"]


def test_a_partner_is_charged_once_when_the_reply_to_a_real_server_is_lost(redis_server, relay):
    clock, acme = Clock(), partner()
    limits = PartnerLimits(clock, redis_server.store(redis_server.client(url=relay.url)))
    relay.fault, relay.left = "reply", 1
    assert limits.admit(acme, "run_sql") == (None, 1000)
    relay.fault, relay.left = "reply", 1
    limits.settle(acme, 1000, 10)
    assert relay.left == 0
    assert PartnerLimits(clock, redis_server.store()).usage(acme) == {"calls_today": 1, "rows_today": 10, "calls_last_minute": 1, "rows_reserved": 0}


@pytest.mark.parametrize("fault", ["request", "reply", "silence"])
def test_a_broken_transaction_then_another_writer_is_still_applied_once(redis_server, relay, monkeypatch, fault):
    """As above, and before the retry looks, another replica writes the same key, so the value cannot show whether
    the broken transaction landed. 1, plus this update's 1, plus the other replica's 100, is 102 and not 103."""
    store, other, calls = redis_server.store(redis_server.client(url=relay.url)), redis_server.store(), []

    def counted(value):
        calls.append(value)
        return add(1)(value)

    assert store.update("hits", counted) == 1
    monkeypatch.setattr(shared_state, "_sleep", lambda seconds: other.update("hits", add(100)) if len(calls) == 2 else None)
    relay.fault, relay.left = fault, 1
    result = store.update("hits", counted)
    assert relay.left == 0 and other.read("hits") == {"n": 102}
    if fault == "request":                                                   # it never landed: redone on top of the other write
        assert result == 102 and calls == [None, {"n": 1}, {"n": 101}]
    else:                                                                    # it landed: the result of that attempt, and no second run
        assert result == 2 and calls == [None, {"n": 1}]
    assert other.keys("") == ["hits"]


@pytest.mark.parametrize("arrives", ["while the retry is between its read and its write", "after the retry has written"])
def test_a_transaction_that_arrives_late_does_not_make_two_applications(redis_server, relay, arrives):
    """The client gives up on a transaction after its socket timeout and tries again on a new connection, and the
    old transaction reaches the server only then. Whichever of the two the server takes first, it refuses the other."""
    store, direct, calls = redis_server.store(redis_server.client(url=relay.url)), redis_server.store(), []

    def counted(value):
        calls.append(value)
        if len(calls) == 3 and arrives.startswith("while"):
            relay.release()                                                  # the old transaction lands under the retry's feet
        return add(1)(value)

    assert store.update("hits", counted) == 1
    relay.fault, relay.left = "late", 1
    assert store.update("hits", counted) == 2
    if arrives.startswith("after"):
        relay.release()                                                      # refused by the server: the retry changed what it watched
    assert direct.read("hits") == {"n": 2} and calls == [None, {"n": 1}, {"n": 1}]


def test_a_settle_whose_reply_is_lost_does_not_release_another_calls_reservation(redis_server, relay, monkeypatch):
    clock, acme = Clock(), partner(calls_per_minute=100, calls_per_day=100, rows_per_day=3000)
    a, b = PartnerLimits(clock, redis_server.store(redis_server.client(url=relay.url))), PartnerLimits(clock, redis_server.store())
    assert [a.admit(acme, "run_sql"), b.admit(acme, "run_sql"), b.admit(acme, "run_sql")] == [(None, 1000)] * 3
    monkeypatch.setattr(shared_state, "_sleep", lambda seconds: b.admit(acme, "search_manuals"))   # any write by another replica
    relay.fault, relay.left = "reply", 1
    a.settle(acme, 1000, 10)
    assert relay.left == 0
    assert b.usage(acme) == {"calls_today": 4, "rows_today": 10, "calls_last_minute": 4, "rows_reserved": 2000}


def test_nothing_is_sent_after_the_deadline(redis_server, relay, monkeypatch):
    """Every reply is held back, so the deadline passes in the middle of an attempt. The attempt stops before its
    transaction is sent and the update is refused; the round trip that was under way is the only overrun."""
    store, direct, calls = redis_server.store(redis_server.client(url=relay.url)), redis_server.store(), []
    assert store.update("hits", add(1)) == 1                                 # connected, before anything is slowed
    monkeypatch.setattr(RedisStore, "UPDATE_SECONDS", 0.5)
    relay.fault, relay.delay = "slow", 0.3

    def counted(value):
        calls.append(value)
        return add(1)(value)

    started = time.monotonic()
    with pytest.raises(StateUnavailable, match="too slow"):
        store.update("hits", counted)                                        # WATCH and GET take 0.6 s; the EXEC is not sent
    assert RedisStore.UPDATE_SECONDS < time.monotonic() - started < RedisStore.UPDATE_SECONDS + 2.0
    relay.fault = None
    assert calls == [{"n": 1}] and direct.read("hits") == {"n": 1}
    monkeypatch.setattr(RedisStore, "UPDATE_SECONDS", 5.0)
    assert store.update("hits", add(1)) == 2                                 # and the store works again afterwards


def test_the_relay_breaks_only_a_real_exec_command(redis_server, relay):
    store = redis_server.store(redis_server.client(url=relay.url))
    relay.fault, relay.left = "request", 1
    assert store.read("EXEC") is None and relay.left == 1                    # the letters in a key name are not the command
    assert store.update("EXEC", add(1)) == 1 and relay.left == 0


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
