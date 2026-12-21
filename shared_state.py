"""shared_state.py - One place for the counters that more than one process has to agree on.

Partner allowances (tenancy.py), team budgets (cost_controls.py) and the A2A door's per-caller limit were each
counted in the memory of the process that served the request. Two replicas would each allow the full amount.
This module is the store those counters now live in, behind one operation:

    store.update(key, fn)      read the value at key, apply fn, write the result: all or nothing, one at a time

`fn` takes the current value (a JSON-compatible dict, or None) and returns (new value, result). It must be
quick and must do nothing else: a backend may run it more than once, and keeps exactly one attempt. Keeping the
rules in `fn`, in Python, means the allowance logic is written once and every backend only has to get the
read-modify-write right. tests/test_shared_state.py holds each backend to the same contract.

Backends, chosen by STATE_STORE:
  memory                 this process only. The default, and correct for one replica.
  sqlite:///<path>       a file. Real transactions, so processes that share the file agree. Tested here with
                         several real processes. Good for replicas on one host or one shared volume, not across hosts.
  redis://<host>...      optimistic transactions (WATCH / MULTI / EXEC). For replicas across hosts. Tested against an
                         emulator (fakeredis) and, when TEST_REDIS_URL is set, against one Redis 7 server on the
                         test machine (run locally against 7.0.15; the CI workflow starts a redis:7 container for
                         it). NOT tested: a cluster, failover, eviction, a network partition, a managed service.

If the store cannot be reached, or holds something that is not a value it wrote, `update` raises
StateUnavailable. Every caller treats that as a refusal: a limit that cannot be checked is not a limit that was
passed. A value that is simply gone is different: it reads as "nothing used yet". Whoever can delete from the
store can restore an allowance, and so can a Redis that evicts or loses keys.

Each replica uses its own clock for day rollover, the one-minute window and lease expiry. Clocks that disagree by
seconds shorten those by seconds; a clock that is wrong by more than a lease's length frees other replicas' leases.
STATE_STORE unset means `memory`, in production too: nothing here knows how many replicas are running.

Also kept here since 2026-12-21: the API's count of runs waiting for review and its one-decision-per-run lease
(main.py). Still per process: A2A tasks, model-usage totals, the token vault (which replicas do not need to share:
see README, "More than one replica").
"""

import json
import os
import random
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

T = TypeVar("T")
Value = dict[str, Any] | None
Update = Callable[[Value], tuple[Value, T]]
MAX_ATTEMPTS = 200
_sleep = time.sleep                  # a name of this module's own, so a test can replace it without changing `time` for everyone
KEY_TTL_SECONDS = 3 * 86400          # counters are per day; a key nobody has touched for three days is dropped


class StateUnavailable(RuntimeError):
    """The store could not be read or written. Callers refuse the request."""


class StateStore(Protocol):
    def update(self, key: str, fn: "Update[T]") -> T: ...
    def read(self, key: str) -> Value: ...
    def keys(self, prefix: str) -> list[str]: ...


def _checked(value: Value) -> str | None:
    """The value as JSON text, or None to delete. Anything that is not plain JSON is a bug in the caller."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError("A stored value must be a dict or None.")
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _decoded(text: str | bytes | None) -> Value:
    """A stored value back as a dict. Anything else in the store is damage, and damage is not "no usage yet":
    reading it as empty would hand back a full allowance."""
    if text is None:
        return None
    try:
        value = json.loads(text)
    except (ValueError, UnicodeDecodeError):
        raise StateUnavailable("a stored value could not be read") from None
    if not isinstance(value, dict):
        raise StateUnavailable("a stored value has the wrong shape")
    return value


class MemoryStore:
    """This process only. One lock for all keys: the updates are a few dictionary operations."""

    def __init__(self) -> None:
        self._values: dict[str, str] = {}
        self._lock = threading.Lock()

    def update(self, key: str, fn: "Update[T]") -> T:
        with self._lock:
            current = self._values.get(key)
            new, result = fn(_decoded(current))
            text = _checked(new)                 # checked before anything is written: a bad value changes nothing
            if text is None:
                self._values.pop(key, None)
            else:
                self._values[key] = text
            return result

    def read(self, key: str) -> Value:
        with self._lock:
            current = self._values.get(key)
        return _decoded(current)

    def keys(self, prefix: str) -> list[str]:
        with self._lock:
            return sorted(k for k in self._values if k.startswith(prefix))


class SqliteStore:
    """A file shared by processes. Each update is one IMMEDIATE transaction, so the database's own write lock is
    what makes two processes take turns. A connection per thread; a busy database is waited on, then refused."""

    def __init__(self, path: str, busy_seconds: float = 5.0) -> None:
        self._path, self._busy, self._local = path, busy_seconds, threading.local()
        try:
            with self._connection() as conn:
                conn.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL, touched REAL NOT NULL)")
        except sqlite3.Error as err:
            raise StateUnavailable(f"state store could not be opened ({type(err).__name__})") from None

    def _connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._path, timeout=self._busy, isolation_level=None)     # transactions are explicit
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    def update(self, key: str, fn: "Update[T]") -> T:
        try:
            conn = self._connection()
            conn.execute("BEGIN IMMEDIATE")                  # takes the write lock now, before reading
        except sqlite3.Error as err:
            raise StateUnavailable(f"state store is busy or unreadable ({type(err).__name__})") from None
        try:
            row = conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
            new, result = fn(_decoded(row[0] if row else None))
            text = _checked(new)
            if text is None:
                conn.execute("DELETE FROM state WHERE key = ?", (key,))
            else:
                conn.execute("INSERT INTO state (key, value, touched) VALUES (?, ?, ?) "
                             "ON CONFLICT(key) DO UPDATE SET value = excluded.value, touched = excluded.touched", (key, text, time.time()))
            conn.execute("COMMIT")
            return result
        except sqlite3.Error as err:
            self._rollback(conn)
            raise StateUnavailable(f"state store write failed ({type(err).__name__})") from None
        except BaseException:
            self._rollback(conn)                             # fn raised, or the value was not JSON: nothing is written
            raise

    @staticmethod
    def _rollback(conn: sqlite3.Connection) -> None:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def read(self, key: str) -> Value:
        try:
            row = self._connection().execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        except sqlite3.Error as err:
            raise StateUnavailable(f"state store read failed ({type(err).__name__})") from None
        return _decoded(row[0] if row else None)

    def keys(self, prefix: str) -> list[str]:
        try:
            rows = self._connection().execute("SELECT key FROM state WHERE substr(key, 1, ?) = ? ORDER BY key", (len(prefix), prefix)).fetchall()
        except sqlite3.Error as err:
            raise StateUnavailable(f"state store read failed ({type(err).__name__})") from None
        return [row[0] for row in rows]

    def prune(self, older_than_seconds: float = KEY_TTL_SECONDS) -> int:
        """Drop keys nobody has written for a while. Call from a scheduled job; nothing here calls it."""
        try:
            return self._connection().execute("DELETE FROM state WHERE touched < ?", (time.time() - older_than_seconds,)).rowcount
        except sqlite3.Error as err:
            raise StateUnavailable(f"state store prune failed ({type(err).__name__})") from None


class RedisStore:
    """Replicas across hosts. Each update watches the key, computes the new value, and writes it only if nobody
    else wrote in between; otherwise it starts again. `fn` can therefore run several times for one update.

    A reply can be lost after the server has already applied the write, and the client reports that the same way
    as "someone else wrote first". A retry must then find out whether its own write landed, and the value cannot
    tell it: another writer may have replaced the value in between. So each attempt writes two keys in one
    transaction: the value, and a "done" key that belongs to this one update (`<prefix>~done:<mark>`, holding the
    number of the attempt, gone after DONE_TTL_SECONDS). Once an attempt has been sent, every later attempt reads
    the done key first, and if it is there returns the result that attempt computed, without running `fn` again.
    Nobody else writes an update's done key, so what other writers do to the value does not matter.

    The case to think through is an attempt whose transaction is still on its way when the client gives up on the
    connection and tries again on a new one. Every attempt watches both the value key and the done key. If the old
    transaction runs before the new attempt's WATCH, the new attempt reads the done key and stops. If it runs
    between the new attempt's WATCH and EXEC, it changes both watched keys, the new EXEC is refused, and the next
    attempt reads the done key. If it runs after the new attempt's EXEC, the new attempt has changed the keys the
    old one was watching and the old one is refused by the server. So at most one attempt of an update is applied.
    (Each attempt writes the value key, so watching that alone would already refuse the other; the done key is
    watched as well so that this does not rest on that detail.) The second and third cases are tested against a
    real server with a relay that holds a transaction back; the first is the ordinary lost reply.

    The value is stored in an envelope that also names the update that wrote it last, and an emptied key is
    written as an empty envelope with a short life instead of being deleted. Both are kept from an earlier design
    in which the retry trusted the envelope; a retry no longer does. Keys that start with `~done:` are refused.

    An attempt that was beaten waits a random moment before the next one, up to BACKOFF_CAP_SECONDS. At their
    longest the waits of all MAX_ATTEMPTS add up to just under the deadline, so for a contended key it is the
    deadline that ends an update, and the attempt count is a second stop. Without the wait, and with 50 attempts,
    writers of one key could keep beating the same one: with four processes on one key an update used all its
    attempts and was refused, within milliseconds, in roughly one run in six to ten. With a wait of up to 0.05
    seconds and still 50 attempts, 16 writers used all 50 for one update in two runs of three and one update was
    refused. Hence 200 attempts and shorter waits. Measured with those on one 2-core machine against Redis 7.0.15,
    each process writing one key 300 times as fast as it can, three runs per row:

        writers   most attempts for one update   refused   slowest update
           4                   17                   0          0.19 s
           8                   20                   0          0.23 s
          16                   36                   0          0.74 s

    Those are counts from three runs each, not rates, and more than 16 writers of one key has not been tried.
    The only test that fails reliably when the wait is removed is the one that checks that a wait happens; the
    tests with several processes pass about nine times in ten without it.

    The deadline, UPDATE_SECONDS, is looked at before each attempt and before each round trip inside one, and
    nothing is sent after it: the update is refused instead. A round trip already under way is waited for, so an
    update can end later than the deadline by one socket timeout (2 seconds with the client `from_url` builds). On
    a connection that is new, the first round trip also connects and does the client library's handshake, and
    each reply in that has its own 2 second timeout: with every reply held back 1.8 seconds, an update on a new
    connection was refused after 7.2 seconds (redis-py 8.2.1, Redis 7.0.15). An update refused this way after an attempt
    was sent may or may not have been applied, as with any lost connection; callers treat it as a refusal.

    Tested (tests/test_shared_state.py) against fakeredis with scripted faults, and, when TEST_REDIS_URL is set,
    against one real Redis 7 server on the same machine as the tests: threads, several processes, two clients
    sharing the limits, key expiry, and a transaction whose request or reply is dropped on purpose by a relay on
    localhost, with and without another writer changing the value before the retry. A closed port and a listener
    that never answers are tested through the real client and need no server. Not tested: a cluster (the two keys
    of one transaction would have to live in one slot, and nothing here arranges that), a failover, eviction, a
    network partition, a server on another host, a managed service such as ElastiCache, TLS, a password. Counters
    here are only as durable as the server: with eviction allowed, no persistence, or a failover to a replica
    that is behind, a key can vanish, and a vanished counter reads as an unused allowance; a vanished done key
    lets an update whose reply was lost be applied again. Run it with `maxmemory-policy noeviction` and persistence."""

    UPDATE_SECONDS = 5.0
    BACKOFF_CAP_SECONDS = 0.025
    EMPTIED_TTL_SECONDS = 120
    DONE = "~done:"
    DONE_TTL_SECONDS = 60

    def __init__(self, client: Any, prefix: str = "eap:", ttl_seconds: int = KEY_TTL_SECONDS) -> None:
        self._client, self._prefix, self._ttl = client, prefix, ttl_seconds

    @classmethod
    def from_url(cls, url: str) -> "RedisStore":
        import redis                                   # only when this backend is chosen

        try:
            client = redis.Redis.from_url(url, socket_timeout=2.0, socket_connect_timeout=2.0, decode_responses=True)
        except Exception:  # noqa: BLE001 - the library's message can quote part of the address, password included
            raise ValueError("STATE_STORE is not a usable redis:// address.") from None
        return cls(client)

    @staticmethod
    def _opened(text: str | bytes | None) -> tuple[str | None, Value]:
        """(mark of the update that wrote it, value)."""
        envelope = _decoded(text)
        if envelope is None:
            return None, None
        value = envelope.get("v")
        if not isinstance(envelope.get("m"), str) or not (value is None or isinstance(value, dict)):
            raise StateUnavailable("a stored value has the wrong shape")
        return envelope["m"], value

    def _name(self, key: str) -> str:
        if key.startswith(self.DONE):
            raise ValueError("A key may not start with '~done:'; the store keeps its own records there.")
        return self._prefix + key

    def update(self, key: str, fn: "Update[T]") -> T:
        import secrets

        import redis

        name, mark, deadline = self._name(key), secrets.token_hex(8), time.monotonic() + self.UPDATE_SECONDS
        done = self._prefix + self.DONE + mark
        sent: dict[str, Any] = {}                            # number of each attempt that was sent -> the result it computed

        def too_slow() -> StateUnavailable:
            return StateUnavailable("state store was too slow or too contended to update")

        for attempt in range(MAX_ATTEMPTS):
            if attempt:                                      # beaten: wait a random moment, longer each time, so that
                _sleep(random.uniform(0, min(self.BACKOFF_CAP_SECONDS, 0.0005 * 2 ** attempt)))   # writers stop colliding
            if time.monotonic() >= deadline:
                break
            try:
                pipe = self._client.pipeline()
            except Exception as err:  # noqa: BLE001
                raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
            try:
                try:
                    pipe.watch(name, done)                   # both: see the class docstring for why the done key too
                    if sent:
                        if time.monotonic() >= deadline:
                            raise too_slow()
                        landed = pipe.get(done)
                        if landed is not None:               # an earlier attempt landed; only its reply was lost
                            landed = landed.decode() if isinstance(landed, bytes) else str(landed)
                            if landed not in sent:
                                raise StateUnavailable("a stored value has the wrong shape")
                            return sent[landed]
                    if time.monotonic() >= deadline:
                        raise too_slow()
                    current = self._opened(pipe.get(name))[1]
                except redis.WatchError:
                    continue                                 # the connection dropped while watching: look again
                except StateUnavailable:
                    raise
                except Exception as err:  # noqa: BLE001 - not only RedisError: the client raises others on a bad handshake
                    raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
                new, result = fn(current)                    # the rule's own exceptions pass straight through
                text = _checked(new)
                envelope = json.dumps({"m": mark, "v": new}, allow_nan=False, separators=(",", ":"))
                if time.monotonic() >= deadline:
                    raise too_slow()                         # nothing is sent after the deadline
                try:
                    pipe.multi()
                    pipe.set(name, envelope, ex=self._ttl if text is not None else self.EMPTIED_TTL_SECONDS)
                    pipe.set(done, str(attempt), ex=self.DONE_TTL_SECONDS)
                    sent[str(attempt)] = result
                    pipe.execute()
                    return result
                except redis.WatchError:
                    continue                                 # someone else wrote first, or the reply was lost: look again
                except Exception as err:  # noqa: BLE001
                    raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
            finally:
                try:
                    pipe.reset()
                except Exception:  # noqa: BLE001
                    pass
        raise too_slow()

    def read(self, key: str) -> Value:
        name = self._name(key)
        try:
            current = self._client.get(name)
        except Exception as err:  # noqa: BLE001
            raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
        return self._opened(current)[1]

    def keys(self, prefix: str) -> list[str]:
        try:
            literal = "".join("\\" + c if c in "*?[]\\" else c for c in self._prefix + prefix)      # glob characters matched as themselves
            names = [n.decode() if isinstance(n, bytes) else n for n in self._client.scan_iter(match=literal + "*", count=500)]
            names = [n for n in names if not n.startswith(self._prefix + self.DONE)]         # the store's own records are not keys
            values = self._client.mget(names) if names else []
        except Exception as err:  # noqa: BLE001
            raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
        return sorted(n[len(self._prefix):] for n, text in zip(names, values, strict=True) if text is not None and self._opened(text)[1] is not None)


LEASE_SECONDS = 900.0


class Leases:
    """A cap on how many things one owner has running at once, counted across every process that shares the store.

    A plain shared counter would leak: a process that died mid-run would never count its run back down, and the
    owner would be locked out for good. So each run holds a lease with an expiry. A lease nobody released is
    forgotten when it expires. The price is the other direction: a run that outlives `seconds` stops being
    counted while it is still going, so the cap can then be exceeded by the number of such runs."""

    def __init__(self, store: StateStore, limit: int, seconds: float = LEASE_SECONDS, clock: Callable[[], float] = time.time) -> None:
        if limit < 1 or seconds <= 0:
            raise ValueError("A lease limit is one or more, held for a positive time.")
        self._store, self._limit, self._seconds, self._clock = store, limit, seconds, clock

    def acquire(self, owner: str) -> str | None:
        """A lease id, or None when the owner is at the cap. Raises StateUnavailable if the store cannot be reached."""
        import secrets

        now, lease = self._clock(), secrets.token_hex(8)

        def take(value: Value) -> tuple[Value, str | None]:
            held = {k: v for k, v in ((value or {}).get("held") or {}).items() if v > now}
            if len(held) >= self._limit:
                return {"held": held}, None
            held[lease] = now + self._seconds
            return {"held": held}, lease

        return self._store.update(f"lease:{owner}", take)

    def release(self, owner: str, lease: str) -> None:
        now = self._clock()

        def give(value: Value) -> tuple[Value, None]:
            held = {k: v for k, v in ((value or {}).get("held") or {}).items() if v > now and k != lease}
            return ({"held": held} if held else None), None

        self._store.update(f"lease:{owner}", give)

    def held(self, owner: str) -> int:
        now = self._clock()
        return sum(1 for v in ((self._store.read(f"lease:{owner}") or {}).get("held") or {}).values() if v > now)


def store_from_url(setting: str) -> StateStore:
    """`memory`, `sqlite:///<path>` or `redis://...` (also `rediss://`). Anything else is refused: a misspelt
    setting that fell back to memory would quietly give every replica its own counters."""
    setting = setting.strip() or "memory"
    if setting == "memory":
        return MemoryStore()
    if setting.startswith("sqlite:///"):
        path = setting[len("sqlite:///"):]
        if not path:
            raise ValueError("STATE_STORE=sqlite:/// needs a file path.")
        return SqliteStore(path)
    if setting.startswith(("redis://", "rediss://")):
        return RedisStore.from_url(setting)
    raise ValueError("STATE_STORE must be 'memory', 'sqlite:///<path>' or 'redis://<host>...'.")


_configured: tuple[str, StateStore] | None = None
_configured_lock = threading.Lock()


def configured_store() -> StateStore:
    """The store named by STATE_STORE, built once per setting."""
    global _configured
    setting = os.environ.get("STATE_STORE", "").strip() or "memory"
    with _configured_lock:
        if _configured is None or _configured[0] != setting:
            _configured = (setting, store_from_url(setting))
        return _configured[1]


def replica_problems(replicas_env: str, needs_shared_checkpoints: bool = False) -> list[str]:
    """Why this service must not start as one of several replicas, or [] if it may. The deployment says how many
    it runs through `replicas_env` (the Terraform sets it from the task count). More than one with a store that
    only this process, or only this host, can see would give each replica its own limits without any error, so
    the service refuses to start instead."""
    raw = os.environ.get(replicas_env, "").strip() or "1"
    try:
        replicas = int(raw)
    except ValueError:
        return [f"{replicas_env} must be a whole number"]
    if replicas <= 1:
        return []
    problems = []
    setting = os.environ.get("STATE_STORE", "").strip() or "memory"
    if not setting.startswith(("redis://", "rediss://")):
        problems.append(f"{replicas_env}={replicas} needs STATE_STORE to be a redis:// address that every replica reaches")
    if needs_shared_checkpoints and os.environ.get("CHECKPOINT_BACKEND", "sqlite").strip().lower() != "postgres":
        problems.append(f"{replicas_env}={replicas} needs CHECKPOINT_BACKEND=postgres")
    return problems
