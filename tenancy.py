"""tenancy.py - Partners on the MCP server: who may call what, how often, and how much.

The MCP server already runs every call as the signed-in caller, behind the same gates as every other entry
point. That is enough for one organisation. Once other companies' agents call the same server, three more
things have to hold, and none of them may depend on a partner behaving well:

  * a caller that belongs to no registered partner gets nothing
  * a partner gets only the tools and the data domains it was granted. A grant narrows what the caller's own
    role allows and can never widen it
  * one partner's traffic cannot use up another's allowance, and nothing a partner is told names another partner

Limits are counted in this process's memory. That is correct for one replica only: with more than one, each
would allow the full limit, so the counters have to move to a shared store (Redis or DynamoDB) first.
Simulated: nothing here has served a real partner.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from auth import AuthContext
from schemas import DataDomain

logger = logging.getLogger(__name__)

TOOLS = frozenset({"find_tables", "search_manuals", "run_sql"})
MINUTE, DAY = 60.0, 86400.0


@dataclass(frozen=True)
class Partner:
    partner_id: str
    principals: frozenset[str]          # the identities that act for this partner (user names or service accounts)
    tools: frozenset[str]
    domains: frozenset[DataDomain]
    calls_per_minute: int = 60
    calls_per_day: int = 5000
    rows_per_day: int = 100_000

    def __post_init__(self) -> None:
        if not self.partner_id.strip() or not self.principals:
            raise ValueError("A partner needs an id and at least one principal.")
        if self.tools - TOOLS:
            raise ValueError(f"Unknown tools for {self.partner_id}: {sorted(self.tools - TOOLS)}")
        if min(self.calls_per_minute, self.calls_per_day, self.rows_per_day) < 0:
            raise ValueError("Limits cannot be negative.")


def _norm(principal: str) -> str:
    return principal.strip().casefold()


class PartnerRegistry:
    """Which partner an identity acts for. An identity belongs to one partner or to none."""

    def __init__(self, partners: list[Partner]) -> None:
        self._by_principal: dict[str, Partner] = {}
        ids: set[str] = set()
        for partner in partners:
            if partner.partner_id in ids:
                raise ValueError(f"Partner {partner.partner_id} is registered twice.")
            ids.add(partner.partner_id)
            for principal in partner.principals:
                if _norm(principal) in self._by_principal:
                    # Two partners sharing an identity would share its data and its allowance.
                    raise ValueError("One identity cannot act for two partners.")
                self._by_principal[_norm(principal)] = partner

    def partner_for(self, ctx: AuthContext) -> Partner | None:
        return self._by_principal.get(_norm(ctx.principal))


@dataclass
class _Usage:
    recent: deque[float] = field(default_factory=deque)   # times of admitted calls in the last minute
    day: int = -1
    calls: int = 0
    rows: int = 0


class PartnerLimits:
    """Call and row allowances per partner. Only admitted calls are counted, so a partner that keeps knocking
    after being refused does not push its own window further out."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock, self._usage, self._lock = clock, {}, threading.Lock()

    def _for(self, partner: Partner, now: float) -> _Usage:
        usage = self._usage.setdefault(partner.partner_id, _Usage())
        if int(now // DAY) != usage.day:
            usage.day, usage.calls, usage.rows = int(now // DAY), 0, 0
        while usage.recent and now - usage.recent[0] >= MINUTE:
            usage.recent.popleft()
        return usage

    def admit(self, partner: Partner) -> str | None:
        """None when the call may go ahead (and is counted), otherwise why not."""
        now = self._clock()
        with self._lock:
            usage = self._for(partner, now)
            if usage.calls >= partner.calls_per_day:
                return "the daily call allowance is used up"
            if usage.rows >= partner.rows_per_day:
                return "the daily row allowance is used up"
            if len(usage.recent) >= partner.calls_per_minute:
                wait = max(1, int(MINUTE - (now - usage.recent[0]) + 0.999))
                return f"too many calls in the last minute, try again in {wait} seconds"
            usage.recent.append(now)
            usage.calls += 1
            return None

    def spend_rows(self, partner: Partner, rows: int) -> None:
        with self._lock:
            self._for(partner, self._clock()).rows += max(0, rows)

    def usage(self, partner: Partner) -> dict[str, int]:
        with self._lock:
            usage = self._for(partner, self._clock())
            return {"calls_today": usage.calls, "rows_today": usage.rows, "calls_last_minute": len(usage.recent)}


def narrowed(ctx: AuthContext, partner: Partner) -> AuthContext:
    """The caller as this partner may act: the role's domains, cut down to the partner's grant."""
    return ctx.model_copy(update={"allowed_domains": frozenset(ctx.allowed_domains & partner.domains)})


AuditSink = Callable[[dict[str, Any]], None]


def log_call(record: dict[str, Any]) -> None:
    logger.info("mcp.call %s", " ".join(f"{k}={v}" for k, v in record.items()))


@dataclass
class Tenancy:
    """Everything the server needs to treat callers as partners. Passing none of this keeps the server as it
    was: one organisation, every authenticated caller admitted."""

    registry: PartnerRegistry
    limits: PartnerLimits = field(default_factory=PartnerLimits)
    audit: AuditSink = log_call

    def admit(self, ctx: AuthContext, tool: str, trace_id: str) -> tuple[Partner | None, AuthContext, str | None]:
        """(partner, the caller narrowed to the partner's grant, refusal or None). The record that is written
        carries who and what, never the text of the request."""
        partner = self.registry.partner_for(ctx)
        base = {"trace_id": trace_id, "tool": tool, "caller": ctx.token_fingerprint}
        if partner is None:
            self.audit(base | {"partner": "none", "outcome": "unregistered"})
            return None, ctx, "REFUSED: this identity is not registered to use this server."
        base["partner"] = partner.partner_id
        if tool not in partner.tools:
            self.audit(base | {"outcome": "tool_not_granted"})
            return partner, ctx, "REFUSED: this tool is not part of your organisation's access."
        limited = self.limits.admit(partner)
        if limited:
            self.audit(base | {"outcome": "limited"})
            return partner, ctx, f"REFUSED: {limited}."
        return partner, narrowed(ctx, partner), None

    def finish(self, partner: Partner, ctx: AuthContext, tool: str, trace_id: str, reply: str, rows: int) -> None:
        self.limits.spend_rows(partner, rows)
        outcome = "refused" if reply.lstrip().startswith(("REFUSED", "SECURITY")) else "ok"
        self.audit({"trace_id": trace_id, "tool": tool, "caller": ctx.token_fingerprint, "partner": partner.partner_id,
                    "outcome": outcome, "rows": rows})


def load_partners(path: str) -> PartnerRegistry:
    """Partners from a JSON file: a list of objects with the fields of Partner. Anything missing, unknown or
    malformed stops the server from starting: a partner list that half loaded is worse than none."""
    import json
    from pathlib import Path

    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError("The partner file must hold a non-empty list.")
    partners = []
    for entry in entries:
        partners.append(Partner(
            partner_id=entry["partner_id"], principals=frozenset(entry["principals"]), tools=frozenset(entry["tools"]),
            domains=frozenset(DataDomain(d) for d in entry["domains"]),
            **{k: int(entry[k]) for k in ("calls_per_minute", "calls_per_day", "rows_per_day") if k in entry},
        ))
        unknown = set(entry) - {"partner_id", "principals", "tools", "domains", "calls_per_minute", "calls_per_day", "rows_per_day"}
        if unknown:
            raise ValueError(f"Unknown fields for partner {entry['partner_id']}: {sorted(unknown)}")
    return PartnerRegistry(partners)
