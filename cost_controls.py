"""cost_controls.py - Spend limits per team, and a second model for when the first is unavailable.

bedrock_models.py already caps one request (RequestBudget) and totals usage by agent role and model (METER).
Two things were missing for a platform several teams share:

  * a daily token allowance per team, so one team's traffic cannot spend everyone's budget
  * a fallback model, so a throttled or unavailable model is an answered request and not a refusal

A team here is the caller's warehouse role. Allowances are counted in this process's memory: correct for one
replica only, like the partner allowances in tenancy.py. Simulated: no real spend has been measured with this.
"""

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DAY = 86400.0
Completion = Callable[[str], str]


class TeamBudgetExceeded(RuntimeError):
    """The team's daily allowance is used up. The request is refused before any model is called."""


@dataclass
class _Spend:
    day: int = -1
    tokens: int = 0
    requests: int = 0
    cost_usd: float = 0.0
    unpriced_requests: int = 0


class TeamBudgets:
    """Daily token allowances by team. `limits` maps a team to its allowance; "*" is the allowance for a team that
    is not named. A team with no allowance at all is not limited, and its usage is still counted."""

    def __init__(self, limits: dict[str, int] | None = None, clock: Callable[[], float] = time.time) -> None:
        for team, limit in (limits or {}).items():
            if not isinstance(team, str) or not team.strip() or type(limit) is not int or limit < 0:
                raise ValueError("Team budgets map a team name to a whole number of tokens, zero or more.")
        self._limits, self._clock, self._spend, self._lock = dict(limits or {}), clock, {}, threading.Lock()

    @classmethod
    def from_env(cls) -> "TeamBudgets":
        """TEAM_TOKEN_BUDGETS_JSON, for example {"OPS_ANALYST": 2000000, "*": 500000}. Malformed JSON raises: a
        service that silently dropped its limits would spend without one."""
        raw = os.environ.get("TEAM_TOKEN_BUDGETS_JSON", "").strip()
        if not raw:
            return cls()
        limits = json.loads(raw)
        if not isinstance(limits, dict):
            raise ValueError("TEAM_TOKEN_BUDGETS_JSON must be an object.")
        return cls(limits)

    def limit_for(self, team: str) -> int | None:
        return self._limits.get(team, self._limits.get("*"))

    def _for(self, team: str) -> _Spend:
        spend = self._spend.setdefault(team, _Spend())
        day = int(self._clock() // DAY)
        if day > spend.day:                               # only forwards: a clock stepping back resets nothing
            spend.day, spend.tokens, spend.requests, spend.cost_usd, spend.unpriced_requests = day, 0, 0, 0.0, 0
        return spend

    def check(self, team: str) -> None:
        """Before a request. A request already running is never cut off by this: the per-request ceiling in
        bedrock_models.RequestBudget bounds how far one request can take a team past its allowance."""
        limit = self.limit_for(team)
        with self._lock:
            used = self._for(team).tokens
        if limit is not None and used >= limit:
            raise TeamBudgetExceeded("Your team's daily model allowance is used up. It resets at 00:00 UTC.")

    def spend(self, team: str, usage: dict[str, Any]) -> None:
        """After a request, with RequestBudget.summary()."""
        with self._lock:
            spend = self._for(team)
            spend.requests += 1
            spend.tokens += int(usage.get("total_tokens") or 0)
            cost = usage.get("estimated_cost_usd")
            if cost is None and usage.get("model_calls"):
                spend.unpriced_requests += 1
            spend.cost_usd += float(cost or 0.0)

    def report(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"team": team, "requests_today": s.requests, "tokens_today": s.tokens, "token_allowance": self.limit_for(team),
                     "estimated_cost_usd_today": None if s.unpriced_requests else round(s.cost_usd, 6)}
                    for team, s in sorted((t, self._for(t)) for t in list(self._spend))]


@dataclass
class FallbackStats:
    primary_ok: int = 0
    fell_back: int = 0
    both_failed: int = 0
    reasons: dict[str, int] = field(default_factory=dict)


def with_fallback(primary: Completion, fallback: Completion, stats: FallbackStats | None = None,
                  on_fallback: Callable[[str], None] | None = None) -> Completion:
    """`primary`, and `fallback` when the primary could not answer for a reason that another model does not share.

    Falls back on: throttling, timeouts, server errors, connection failures, a model that is not ready, an empty
    reply. Does not fall back on:
      * a refusal to answer (Declined). A request one model declined is not shopped to another.
      * a reply cut off at the output limit (Truncated), a spent request budget, or a request the provider
        rejected as malformed or unauthorised. Those fail the same way again, or should.
    The fallback's own failure is raised as it is. Only the kind of the first failure is recorded, never its text."""
    from model_providers import Declined, Truncated, _retryable

    stats = stats if stats is not None else FallbackStats()

    def complete(prompt: str) -> str:
        try:
            reply = primary(prompt)
            stats.primary_ok += 1
            return reply
        except (Declined, Truncated):
            raise
        except Exception as err:  # noqa: BLE001 - decided just below
            if not _retryable(err):
                raise
            kind = type(err).__name__
        stats.reasons[kind] = stats.reasons.get(kind, 0) + 1
        if on_fallback is not None:
            on_fallback(kind)
        try:
            reply = fallback(prompt)
        except Exception:
            stats.both_failed += 1
            raise
        stats.fell_back += 1
        return reply

    complete.stats = stats  # type: ignore[attr-defined]
    return complete


TEAM_BUDGETS = TeamBudgets.from_env()
FALLBACKS = FallbackStats()
