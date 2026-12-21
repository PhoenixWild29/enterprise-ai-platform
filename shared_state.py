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
                         emulator (fakeredis) and, in CI, against one Redis 7 server in a container on the test
                         machine. NOT tested: a cluster, failover, eviction, a network partition, a managed service.

If the store cannot be reached, or holds something that is not a value it wrote, `update` raises
StateUnavailable. Every caller treats that as a refusal: a limit that cannot be checked is not a limit that was
passed. A value that is simply gone is different: it reads as "nothing used yet". Whoever can delete from the
store can restore an allowance, and so can a Redis that evicts or loses keys.

Each replica uses its own clock for day rollover, the one-minute window and lease expiry. Clocks that disagree by
seconds shorten those by seconds; a clock that is wrong by more than a lease's length frees other replicas' leases.
STATE_STORE unset means `memory`, in production too: nothing here knows how many replicas are running.

What this does not make shared: human-review holds (persistence.py has its own Postgres option), the per-process
token vault, A2A tasks, and MCP sessions. A service is not safe to scale out on this alone.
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
MAX_ATTEMPTS = 50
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
    as "someone else wrote first". So every write carries a mark that is unique to the update, and a retry that
    finds its own mark in the store knows the write landed and stops there instead of applying `fn` on top of
    itself. For the same reason a value is never deleted outright: an emptied key holds the mark and no value,
    and expires shortly after.

    An attempt that was beaten waits a random moment before the next one, up to BACKOFF_CAP_SECONDS. Without the
    wait, writers that share one key could keep beating the same one: against a real server, with four processes
    writing one key, an update used up all MAX_ATTEMPTS and was refused in 2 of 12 runs, though updates were taking
    milliseconds and the deadline is seconds. With the wait: 0 of 6 runs, and at most 14 attempts for any update.
    That is a count from one 2-core machine, not a rate.

    No attempt starts after UPDATE_SECONDS. An attempt already under way is finished, not cut off, so against a
    slow server one update can take longer: at worst the socket timeouts of that last attempt (2 seconds to
    connect and for each of its three round trips, with the client `from_url` builds).

    Tested (tests/test_shared_state.py) against fakeredis with a scripted lost reply, and, when TEST_REDIS_URL is
    set, as it is in CI, against one real Redis 7 server on the same machine as the tests: threads, several
    processes, two clients sharing the limits, key expiry, a closed port, and a transaction whose request or reply
    is dropped on purpose by a relay on localhost. Not tested: a cluster, a failover, eviction, a network
    partition, a server on another host, a managed service such as ElastiCache, TLS, a password. Counters
    here are only as durable as the server: with eviction allowed, no persistence, or a failover to a replica
    that is behind, a key can vanish, and a vanished counter reads as an unused allowance. Run it with
    `maxmemory-policy noeviction` and persistence."""

    UPDATE_SECONDS = 5.0
    BACKOFF_CAP_SECONDS = 0.02
    EMPTIED_TTL_SECONDS = 120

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

    def update(self, key: str, fn: "Update[T]") -> T:
        import secrets

        import redis

        name, mark, deadline = self._prefix + key, secrets.token_hex(8), time.monotonic() + self.UPDATE_SECONDS
        sent, result = False, None
        for attempt in range(MAX_ATTEMPTS):
            if attempt:                                      # beaten: wait a random moment, longer each time, so that
                time.sleep(random.uniform(0, min(self.BACKOFF_CAP_SECONDS, 0.0005 * 2 ** attempt)))   # writers stop colliding
            if time.monotonic() >= deadline:
                break
            try:
                pipe = self._client.pipeline()
            except Exception as err:  # noqa: BLE001
                raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
            try:
                try:
                    pipe.watch(name)
                    written_by, current = self._opened(pipe.get(name))
                except redis.WatchError:
                    continue                                 # the connection dropped while watching: look again
                except StateUnavailable:
                    raise
                except Exception as err:  # noqa: BLE001 - not only RedisError: the client raises others on a bad handshake
                    raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
                if sent and written_by == mark:
                    return result                            # an earlier attempt landed; only its reply was lost
                new, result = fn(current)                    # the rule's own exceptions pass straight through
                text = _checked(new)
                envelope = json.dumps({"m": mark, "v": new}, allow_nan=False, separators=(",", ":"))
                try:
                    pipe.multi()
                    pipe.set(name, envelope, ex=self._ttl if text is not None else self.EMPTIED_TTL_SECONDS)
                    sent = True
                    pipe.execute()
                    return result
                except redis.WatchError:
                    continue                                 # someone else wrote first, or the reply was lost: read again
                except Exception as err:  # noqa: BLE001
                    raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
            finally:
                try:
                    pipe.reset()
                except Exception:  # noqa: BLE001
                    pass
        raise StateUnavailable("state store was too slow or too contended to update")

    def read(self, key: str) -> Value:
        try:
            current = self._client.get(self._prefix + key)
        except Exception as err:  # noqa: BLE001
            raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
        return self._opened(current)[1]

    def keys(self, prefix: str) -> list[str]:
        try:
            literal = "".join("\\" + c if c in "*?[]\\" else c for c in self._prefix + prefix)      # glob characters matched as themselves
            names = [n.decode() if isinstance(n, bytes) else n for n in self._client.scan_iter(match=literal + "*", count=500)]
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
