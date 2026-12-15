"""tenancy.py - Partners on the MCP server: who may call what, how often, and how much.

The MCP server already runs every call as the signed-in caller, behind the same gates as every other entry
point. That is enough for one organisation. Once other companies' agents call the same server, more has to
hold, and none of it may depend on a partner behaving well:

  * a caller that belongs to no registered partner gets nothing from the partner server
  * a partner gets only the tools and the data domains it was granted. A grant narrows what the caller's own
    role allows and can never widen it
  * a partner identity is refused by every other entry point (auth.authenticate_user), because those know
    nothing of grants or allowances
  * one partner's traffic cannot use up another's allowance, and nothing a partner is told names another partner

What this is not:
  * Row separation between partners. Two partners granted the same data domain read the same rows. Row-level
    security here is per user, not per partner.
  * A warehouse control. The Snowflake session still opens with the caller's own role; the narrowing is done by
    the gates in this process.
  * Safe for more than one replica. Allowances are counted in this process's memory, so each replica would allow
    the full amount. The counters have to move to a shared store (Redis or DynamoDB) first.
  * A substitute for a separate token audience. The refusal on other entry points works only where those
    services are given the same partner file. Partner tokens should also be issued for their own audience.

Simulated: nothing here has served a real partner.
"""

import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from auth import AuthContext
from schemas import DataDomain

logger = logging.getLogger(__name__)

TOOLS = frozenset({"find_tables", "search_manuals", "run_sql"})
MINUTE, DAY = 60.0, 86400.0
ROWS_RESERVED_PER_QUERY = 1000      # the most one statement can fetch (the executor's row cap)
FIELDS = {"partner_id", "identities", "tools", "domains", "calls_per_minute", "calls_per_day", "rows_per_day"}


@dataclass(frozen=True)
class Partner:
    partner_id: str
    identities: frozenset[str]          # object ids (the token's oid) of the people who act for this partner
    tools: frozenset[str]
    domains: frozenset[DataDomain]
    calls_per_minute: int = 60
    calls_per_day: int = 5000
    rows_per_day: int = 100_000

    def __post_init__(self) -> None:
        if not isinstance(self.partner_id, str) or not self.partner_id.strip():
            raise ValueError("A partner needs an id.")
        if not self.identities or not all(isinstance(i, str) and i and i == i.strip() for i in self.identities):
            raise ValueError(f"Partner {self.partner_id} needs at least one identity, each a non-empty object id.")
        if self.tools - TOOLS:
            raise ValueError(f"Unknown tools for {self.partner_id}: {sorted(self.tools - TOOLS)}")
        limits = (self.calls_per_minute, self.calls_per_day, self.rows_per_day)
        if not all(type(n) is int for n in limits) or min(limits) < 0:
            raise ValueError("Limits must be whole numbers, zero or more.")


class PartnerRegistry:
    """Which partner an identity acts for. An identity belongs to one partner or to none.

    The key is the token's object id, compared exactly. A user name is not used: it can be renamed, reissued to
    someone else, and has look-alike spellings that case folding maps onto each other."""

    def __init__(self, partners: list[Partner] | None = None) -> None:
        self._by_identity: dict[str, Partner] = {}
        ids: set[str] = set()
        for partner in partners or []:
            if partner.partner_id in ids:
                raise ValueError(f"Partner {partner.partner_id} is registered twice.")
            ids.add(partner.partner_id)
            for identity in partner.identities:
                if identity in self._by_identity:
                    # Two partners sharing an identity would share its data and its allowance.
                    raise ValueError("One identity cannot act for two partners.")
                self._by_identity[identity] = partner

    def partner_for(self, ctx: AuthContext) -> Partner | None:
        return self._by_identity.get(ctx.object_id)


@dataclass
class _Usage:
    recent: deque[float] = field(default_factory=deque)   # times of admitted calls in the last minute
    day: int = -1
    calls: int = 0
    rows: int = 0
    reserved: int = 0                                     # rows held for statements that are still running


class PartnerLimits:
    """Call and row allowances per partner.

    Only admitted calls are counted, so a partner that keeps knocking after being refused does not push its own
    window further out. Rows are reserved when a statement is admitted and settled when it finishes, so calls
    running at the same time cannot each see the same remaining allowance. One statement can still take the
    count past the allowance, by less than one statement's worth; statements in parallel cannot multiply that."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock, self._usage, self._lock = clock, {}, threading.Lock()

    def _for(self, partner: Partner, now: float) -> _Usage:
        usage = self._usage.setdefault(partner.partner_id, _Usage())
        if int(now // DAY) > usage.day:                   # only forwards: a clock stepping back resets nothing
            usage.day, usage.calls, usage.rows = int(now // DAY), 0, 0
        while usage.recent and now - usage.recent[0] >= MINUTE:
            usage.recent.popleft()
        return usage

    def admit(self, partner: Partner, tool: str) -> tuple[str | None, int]:
        """(why not, 0) or (None, rows reserved). An admitted call is counted."""
        now = self._clock()
        with self._lock:
            usage = self._for(partner, now)
            if usage.calls >= partner.calls_per_day:
                return "the daily call allowance is used up", 0
            reserve = 0
            if tool == "run_sql":                         # only a query returns rows, so only a query is held to them
                left = partner.rows_per_day - usage.rows - usage.reserved
                if left <= 0:
                    return "the daily row allowance is used up", 0
                reserve = min(ROWS_RESERVED_PER_QUERY, left)
            if len(usage.recent) >= partner.calls_per_minute:
                wait = max(1, int(MINUTE - (now - usage.recent[0]) + 0.999)) if usage.recent else int(MINUTE)
                return f"too many calls in the last minute, try again in {wait} seconds", 0
            usage.recent.append(now)
            usage.calls += 1
            usage.reserved += reserve
            return None, reserve

    def settle(self, partner: Partner, reserved: int, rows: int) -> None:
        with self._lock:
            usage = self._for(partner, self._clock())
            usage.reserved = max(0, usage.reserved - reserved)
            usage.rows += max(0, rows)

    def usage(self, partner: Partner) -> dict[str, int]:
        with self._lock:
            usage = self._for(partner, self._clock())
            return {"calls_today": usage.calls, "rows_today": usage.rows, "calls_last_minute": len(usage.recent), "rows_reserved": usage.reserved}


def narrowed(ctx: AuthContext, partner: Partner) -> AuthContext:
    """The caller as this partner may act: the role's domains, cut down to the partner's grant."""
    return ctx.model_copy(update={"allowed_domains": frozenset(ctx.allowed_domains & partner.domains)})


AuditSink = Callable[[dict[str, Any]], None]


def log_call(record: dict[str, Any]) -> None:
    logger.info("mcp.call %s", " ".join(f"{k}={v}" for k, v in record.items()))


@dataclass
class Admission:
    partner: Partner | None
    ctx: AuthContext
    refusal: str | None
    reserved: int = 0


@dataclass
class Tenancy:
    """Everything the server needs to treat callers as partners."""

    registry: PartnerRegistry
    limits: PartnerLimits = field(default_factory=PartnerLimits)
    audit: AuditSink = log_call

    def admit(self, ctx: AuthContext, tool: str, trace_id: str) -> Admission:
        """The record that is written carries who and what, never the text of the request."""
        partner = self.registry.partner_for(ctx)
        base = {"trace_id": trace_id, "tool": tool, "caller": ctx.token_fingerprint}
        if partner is None:
            self.audit(base | {"partner": "none", "outcome": "unregistered"})
            return Admission(None, ctx, "REFUSED: this identity is not registered to use this server.")
        base["partner"] = partner.partner_id
        if tool not in partner.tools:
            self.audit(base | {"outcome": "tool_not_granted"})
            return Admission(partner, ctx, "REFUSED: this tool is not part of your organisation's access.")
        limited, reserved = self.limits.admit(partner, tool)
        if limited:
            self.audit(base | {"outcome": "limited"})
            return Admission(partner, ctx, f"REFUSED: {limited}.")
        return Admission(partner, narrowed(ctx, partner), None, reserved)

    def finish(self, admitted: Admission, tool: str, trace_id: str, reply: str | None, rows: int) -> None:
        """Called whether the tool returned or raised (reply None): the allowance is settled and a record written."""
        assert admitted.partner is not None
        self.limits.settle(admitted.partner, admitted.reserved, rows)
        outcome = "error" if reply is None else "refused" if reply.lstrip().startswith(("REFUSED", "SECURITY")) else "ok"
        self.audit({"trace_id": trace_id, "tool": tool, "caller": admitted.ctx.token_fingerprint, "partner": admitted.partner.partner_id,
                    "outcome": outcome, "rows": rows})

    @staticmethod
    def worded_for_a_partner(reply: str, ctx: AuthContext) -> str:
        """Gate messages name the caller's warehouse role, which is this organisation's own naming."""
        return reply.replace(f"Role {ctx.snowflake_role} is not entitled to", "Your access does not include")


def load_partners(path: str) -> PartnerRegistry:
    """Partners from a JSON file: a list of objects with exactly the fields of Partner. Anything missing, unknown,
    repeated or of the wrong type stops the load: a partner list that half loaded is worse than none."""
    def no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len({k for k, _ in pairs}) != len(pairs):
            raise ValueError("A field is given twice.")
        return dict(pairs)

    entries = json.loads(Path(path).read_text(), object_pairs_hook=no_repeats)
    if not isinstance(entries, list) or not entries:
        raise ValueError("The partner file must hold a non-empty list.")
    partners = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - FIELDS:
            raise ValueError("Each partner must be an object with known fields only.")
        for name in ("identities", "tools", "domains"):
            if not isinstance(entry.get(name), list) or not all(isinstance(v, str) for v in entry[name]):
                raise ValueError(f"'{name}' must be a list of strings.")
        partners.append(Partner(
            partner_id=entry["partner_id"], identities=frozenset(entry["identities"]), tools=frozenset(entry["tools"]),
            domains=frozenset(DataDomain(d) for d in entry["domains"]),
            **{k: entry[k] for k in ("calls_per_minute", "calls_per_day", "rows_per_day") if k in entry},
        ))
    return PartnerRegistry(partners)


_configured: tuple[str, PartnerRegistry] | None = None
_configured_lock = threading.Lock()


def configured_registry() -> PartnerRegistry:
    """The partners named by MCP_PARTNERS_FILE, or an empty registry when it is unset. Read once per path. A file
    that is set and cannot be loaded raises: every caller of this treats that as a refusal."""
    global _configured
    path = os.environ.get("MCP_PARTNERS_FILE", "").strip()
    with _configured_lock:
        if _configured is None or _configured[0] != path:
            _configured = (path, load_partners(path) if path else PartnerRegistry())
        return _configured[1]


def tenancy_from_env(production: bool) -> Tenancy | None:
    """What the MCP server runs with. MCP_TENANCY must say which: `partners` (MCP_PARTNERS_FILE is then required)
    or `off` (one organisation, every authenticated caller served). In production, saying nothing is refused: a
    server meant for partners that started without its partner list would serve every caller the whole role."""
    mode = os.environ.get("MCP_TENANCY", "").strip().lower()
    if mode == "partners":
        if not os.environ.get("MCP_PARTNERS_FILE", "").strip():
            raise ValueError("MCP_TENANCY=partners needs MCP_PARTNERS_FILE.")
        return Tenancy(configured_registry())
    if mode == "off" or (mode == "" and not production and not os.environ.get("MCP_PARTNERS_FILE", "").strip()):
        return None
    raise ValueError("Set MCP_TENANCY to 'partners' or 'off'.")
