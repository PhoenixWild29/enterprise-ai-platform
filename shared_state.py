"""shared_state.py - One place for the counters that more than one process has to agree on.

Partner allowances (tenancy.py), team budgets (cost_controls.py) and the A2A door's per-caller limit were each
counted in the memory of the process that served the request. Two replicas would each allow the full amount.
This module is the store those counters now live in, behind one operation:

    store.update(key, fn)      read the value at key, apply fn, write the result: all or nothing, one at a time

`fn` takes the current value (a JSON-compatible dict, or None) and returns (new value, result). It must be
quick and must do nothing else: a backend may run it more than once before one attempt is kept. Keeping the
rules in `fn`, in Python, means the allowance logic is written once and every backend only has to get the
read-modify-write right. tests/test_shared_state.py holds each backend to the same contract.

Backends, chosen by STATE_STORE:
  memory                 this process only. The default, and correct for one replica.
  sqlite:///<path>       a file. Real transactions, so processes that share the file agree. Tested here with
                         several real processes. Good for replicas on one host or one shared volume, not across hosts.
  redis://<host>...      optimistic transactions (WATCH / MULTI / EXEC). For replicas across hosts. Tested against an
                         emulator (fakeredis), NOT against a Redis server.

If the store cannot be reached, `update` raises StateUnavailable. Every caller treats that as a refusal: a
limit that cannot be checked is not a limit that was passed.

What this does not make shared: human-review holds (persistence.py has its own Postgres option), the per-process
token vault, A2A tasks, and MCP sessions. A service is not safe to scale out on this alone.
"""

import json
import os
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


class MemoryStore:
    """This process only. One lock for all keys: the updates are a few dictionary operations."""

    def __init__(self) -> None:
        self._values: dict[str, str] = {}
        self._lock = threading.Lock()

    def update(self, key: str, fn: "Update[T]") -> T:
        with self._lock:
            current = self._values.get(key)
            new, result = fn(json.loads(current) if current is not None else None)
            text = _checked(new)                 # checked before anything is written: a bad value changes nothing
            if text is None:
                self._values.pop(key, None)
            else:
                self._values[key] = text
            return result

    def read(self, key: str) -> Value:
        with self._lock:
            current = self._values.get(key)
        return json.loads(current) if current is not None else None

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
            new, result = fn(json.loads(row[0]) if row else None)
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
        return json.loads(row[0]) if row else None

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

    Tested against fakeredis only. Not tested: a real server, a cluster, failover, or what a network partition
    does to a transaction that was sent but not acknowledged."""

    def __init__(self, client: Any, prefix: str = "eap:", ttl_seconds: int = KEY_TTL_SECONDS) -> None:
        self._client, self._prefix, self._ttl = client, prefix, ttl_seconds

    @classmethod
    def from_url(cls, url: str) -> "RedisStore":
        import redis                                   # only when this backend is chosen

        return cls(redis.Redis.from_url(url, socket_timeout=2.0, socket_connect_timeout=2.0, decode_responses=True))

    def update(self, key: str, fn: "Update[T]") -> T:
        import redis

        name = self._prefix + key
        try:
            with self._client.pipeline() as pipe:
                for _ in range(MAX_ATTEMPTS):
                    try:
                        pipe.watch(name)
                        current = pipe.get(name)
                        if isinstance(current, bytes):
                            current = current.decode()
                        new, result = fn(json.loads(current) if current is not None else None)
                        text = _checked(new)
                        pipe.multi()
                        if text is None:
                            pipe.delete(name)
                        else:
                            pipe.set(name, text, ex=self._ttl)
                        pipe.execute()
                        return result
                    except redis.WatchError:
                        continue                         # someone else wrote first: read again and redo
        except redis.RedisError as err:
            raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
        raise StateUnavailable("state store was too contended to update")

    def read(self, key: str) -> Value:
        import redis

        try:
            current = self._client.get(self._prefix + key)
        except redis.RedisError as err:
            raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
        if isinstance(current, bytes):
            current = current.decode()
        return json.loads(current) if current is not None else None

    def keys(self, prefix: str) -> list[str]:
        import redis

        try:
            literal = "".join("\\" + c if c in "*?[]\\" else c for c in self._prefix + prefix)      # glob characters matched as themselves
            found = self._client.scan_iter(match=literal + "*", count=500)
            names = [n.decode() if isinstance(n, bytes) else n for n in found]
        except redis.RedisError as err:
            raise StateUnavailable(f"state store is unreachable ({type(err).__name__})") from None
        return sorted(n[len(self._prefix):] for n in names)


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
    setting = setting.strip()
    if setting in ("", "memory"):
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
    setting = os.environ.get("STATE_STORE", "").strip()
    with _configured_lock:
        if _configured is None or _configured[0] != setting:
            _configured = (setting, store_from_url(setting))
        return _configured[1]
