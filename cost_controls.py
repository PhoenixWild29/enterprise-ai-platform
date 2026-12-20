"""cost_controls.py - Spend limits per team, and a second model for when the first is unavailable.

bedrock_models.py already caps one request (RequestBudget) and totals usage by agent role and model (METER).
Two things were missing for a platform several teams share:

  * a daily token allowance per team, so one team's traffic cannot spend everyone's budget
  * a fallback model, so a throttled or unavailable model is an answered request and not a refusal

A team here is the caller's warehouse role, so a scheduled job shares the allowance of the people with its role.
Allowances are counted in a shared store (shared_state.py). With STATE_STORE unset that is this process's
memory: correct for one replica only. They cover the API (main.py). The AgentCore entry point and the MCP server are not checked or charged.
Simulated: no real spend has been measured with this.
"""

import json
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from shared_state import MemoryStore, StateStore, configured_store

DAY = 86400.0
Completion = Callable[[str], str]


class TeamBudgetExceeded(RuntimeError):
    """The team's daily allowance is used up. The request is refused before any model is called."""


class TeamBudgetUnavailable(RuntimeError):
    """The allowance could not be read. The request is refused: a limit that cannot be checked was not passed."""


def _spend(value: dict[str, Any] | None, day: int) -> dict[str, Any]:
    spend = {"day": -1, "tokens": 0, "requests": 0, "cost_usd": 0.0, "unpriced_requests": 0} | (value or {})
    if day > spend["day"]:                                # only forwards: a clock stepping back resets nothing
        spend = {"day": day, "tokens": 0, "requests": 0, "cost_usd": 0.0, "unpriced_requests": 0}
    return spend


class TeamBudgets:
    """Daily token allowances by team. `limits` maps a team to its allowance; "*" is the allowance for a team that
    is not named. A team with no allowance at all is not limited, and its usage is still counted.

    The counts live in a shared store (shared_state.py), so replicas that share the store share the allowance.
    With the default in-memory store they are this process's own."""

    def __init__(self, limits: dict[str, int] | None = None, clock: Callable[[], float] = time.time,
                 store: StateStore | None = None) -> None:
        for team, limit in (limits or {}).items():
            if not isinstance(team, str) or not team.strip() or type(limit) is not int or limit < 0:
                raise ValueError("Team budgets map a team name to a whole number of tokens, zero or more.")
        self._limits, self._clock, self._store = dict(limits or {}), clock, store if store is not None else MemoryStore()

    @classmethod
    def from_env(cls) -> "TeamBudgets":
        """TEAM_TOKEN_BUDGETS_JSON, for example {"OPS_ANALYST": 2000000, "*": 500000}. Malformed JSON raises: a
        service that silently dropped its limits would spend without one. The counts go to the store named by
        STATE_STORE."""
        raw = os.environ.get("TEAM_TOKEN_BUDGETS_JSON", "").strip()
        if not raw:
            return cls(store=configured_store())
        limits = json.loads(raw)
        if not isinstance(limits, dict):
            raise ValueError("TEAM_TOKEN_BUDGETS_JSON must be an object.")
        if "*" not in limits:
            # Without it, a team whose name is misspelt here would be quietly unlimited.
            raise ValueError("TEAM_TOKEN_BUDGETS_JSON must give a '*' allowance for teams it does not name.")
        return cls(limits, store=configured_store())

    def limit_for(self, team: str) -> int | None:
        return self._limits.get(team, self._limits.get("*"))

    def _day(self) -> int:
        return int(self._clock() // DAY)

    def check(self, team: str) -> None:
        """Before a request. A request already running is never cut off by this, and requests that start together
        all see the same count, so a team can pass its allowance by the per-request ceiling
        (bedrock_models.RequestBudget) times the number of requests in flight."""
        limit = self.limit_for(team)
        if limit is None:
            return                                        # no allowance to check: nothing to read
        try:
            used = int(_spend(self._store.read(f"team:{team}"), self._day())["tokens"])
        except Exception:  # noqa: BLE001 - unreachable, or a stored value of the wrong shape: refuse either way
            raise TeamBudgetUnavailable("Model allowances cannot be checked right now. Try again shortly.") from None
        if used >= limit:
            raise TeamBudgetExceeded("Your team's daily model allowance is used up. It resets at 00:00 UTC.")

    def spend(self, team: str, usage: dict[str, Any]) -> None:
        """After a request, with RequestBudget.summary(). If the store cannot be reached the spend is lost and
        logged: the request has already run and there is nothing left to refuse."""
        day = self._day()

        def add(value: dict[str, Any] | None) -> tuple[dict[str, Any], None]:
            spend = _spend(value, day)
            spend["requests"] += 1
            spend["tokens"] += int(usage.get("total_tokens") or 0)
            cost = usage.get("estimated_cost_usd")
            priced = isinstance(cost, (int, float)) and math.isfinite(cost)
            if not priced and (cost is not None or usage.get("model_calls")):
                spend["unpriced_requests"] += 1          # no price, or a price that is not a number: reported as unknown
            spend["cost_usd"] += float(cost) if priced else 0.0
            return spend, None

        try:
            self._store.update(f"team:{team}", add)
        except Exception as err:  # noqa: BLE001 - must not raise: this runs in a finally, after the answer exists
            import logging

            logging.getLogger(__name__).error("cost.spend_lost team=%s tokens=%s error=%s", team, usage.get("total_tokens"), type(err).__name__)

    def report(self) -> list[dict[str, Any]]:
        """Teams that have been charged today or earlier. Raises StateUnavailable if the store cannot be read."""
        day, rows = self._day(), []
        for key in self._store.keys("team:"):
            team, s = key[len("team:"):], _spend(self._store.read(key), day)
            rows.append({"team": team, "requests_today": s["requests"], "tokens_today": s["tokens"], "token_allowance": self.limit_for(team),
                         "estimated_cost_usd_today": None if s["unpriced_requests"] else round(s["cost_usd"], 6)})
        return rows


@dataclass
class FallbackStats:
    primary_ok: int = 0
    fell_back: int = 0
    both_failed: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def note(self, counter: str, reason: str | None = None) -> None:
        with self._lock:
            setattr(self, counter, getattr(self, counter) + 1)
            if reason:
                self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def report(self) -> dict[str, Any]:
        with self._lock:
            return {"primary_ok": self.primary_ok, "fell_back": self.fell_back, "both_failed": self.both_failed, "reasons": dict(self.reasons)}


TRANSIENT_STATUS = frozenset({408, 429})
TRANSIENT_KINDS = frozenset({     # by class name, so no provider package has to be importable here
    "TimeoutError", "ConnectionError", "ConnectionResetError", "ConnectTimeout", "ReadTimeout", "ConnectError", "ReadError",
    "RemoteProtocolError", "PoolTimeout", "EndpointConnectionError", "ConnectTimeoutError", "ReadTimeoutError",
    "APIConnectionError", "APITimeoutError", "EmptyReply",
})


def transient_kind(err: BaseException) -> str | None:
    """The name of the failure when it is one another model would not share, otherwise None.

    This is a list of what is known to be passing: throttling and timeouts (HTTP 408, 429), server errors (5xx),
    lost or refused connections, and a reply with no text. Everything else is not on it: a bug, a missing key, a
    rejected request, a spent budget. Falling back on those would hide a broken primary behind a working second
    model for as long as nobody looked. A retry wrapper's "failed after N attempts" is read through to its cause."""
    seen = 0
    while err is not None and seen < 4:
        response = getattr(err, "response", None)
        status = getattr(response, "status_code", None) or getattr(err, "status_code", None)
        if isinstance(response, dict):                      # botocore keeps the HTTP status inside a dict
            status = (response.get("ResponseMetadata") or {}).get("HTTPStatusCode")
        if isinstance(status, int):
            return type(err).__name__ if (status in TRANSIENT_STATUS or status >= 500) else None
        if any(cls.__name__ in TRANSIENT_KINDS for cls in type(err).__mro__):
            return type(err).__name__
        err, seen = err.__cause__, seen + 1
    return None


def with_fallback(primary: Completion, fallback: Completion, stats: FallbackStats | None = None,
                  on_fallback: Callable[[str], None] | None = None) -> Completion:
    """`primary`, and `fallback` when the primary failed in a way `transient_kind` recognises.

    Never falls back on:
      * a refusal to answer (Declined). A request one model declined is not shopped to another.
      * a reply cut off at the output limit (Truncated), a spent request budget, a request the provider rejected,
        or any error that is not on the transient list.
    The fallback's own failure is raised as it is. Only the kind of the first failure is recorded, never its text.

    Where this may be used is decided in runtime.model_completions: for the roles that write (router, sql, synth)
    and never for the roles that judge (the question-scope check, the claim verifier, the evaluation judge). A
    check that refuses when its model is down must not instead be answered by a model nobody scored for it."""
    from bedrock_models import BudgetExceeded
    from model_providers import Declined, Truncated

    stats = stats if stats is not None else FallbackStats()

    def complete(prompt: str) -> str:
        try:
            reply = primary(prompt)
            stats.note("primary_ok")
            return reply
        except (Declined, Truncated, BudgetExceeded):
            raise
        except Exception as err:  # noqa: BLE001 - decided just below
            kind = transient_kind(err)
            if kind is None:
                raise
        if on_fallback is not None:
            on_fallback(kind)
        try:
            reply = fallback(prompt)
        except Exception:
            stats.note("both_failed", kind)
            raise
        stats.note("fell_back", kind)
        return reply

    complete.stats = stats  # type: ignore[attr-defined]
    return complete


FALLBACKS = FallbackStats()
