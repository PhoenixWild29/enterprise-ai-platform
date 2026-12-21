"""main.py - FastAPI service for the Enterprise AI Platform.

Endpoints
  POST /v1/query               user path (Bearer JWT -> OBO -> graph)
  POST /v1/jobs/query          headless path (service principal + Airflow run id)
  GET  /v1/review/{thread_id}  what a reviewer is asked to approve
  POST /v1/review/{thread_id}  human-in-the-loop decision on a paused run
  GET  /v1/tools               MCP tool definitions
  GET  /healthz                liveness only
  GET  /v1/config              configuration and catalog size (admins)
  POST /v1/dev/token           demo sign-in (simulated identity provider only)

Configuration (environment):
  APP_ENV              production (default, also when unset) | dev
  IDENTITY_PROVIDER    simulated (default) | entra        see auth.py, entra.py
  CHECKPOINT_BACKEND   sqlite (default) | postgres | memory   see persistence.py
  AGENT_BACKEND, WAREHOUSE_BACKEND, RETRIEVER_BACKEND, CATALOG_PATH    see runtime.py
In production every development stand-in is refused at startup.

Run:  uvicorn main:app --reload
"""

import contextlib
import logging
import os
import time
from collections.abc import Iterator
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

from auth import (
    ACTIVE_IDP,
    API_AUDIENCE,
    APP_ROLE_TO_SNOWFLAKE_ROLE,
    IDP,
    AuthContext,
    AuthError,
    authenticate_service,
    authenticate_user,
    loggable,
)
from gates import MAX_QUESTION_CHARS, MCP_TOOL_REGISTRY
from graph import build_graph
from bedrock_models import METER, request_budget
from shared_state import Leases, StateUnavailable, configured_store, replica_problems
from cost_controls import FALLBACKS, TeamBudgetExceeded, TeamBudgets, TeamBudgetUnavailable
from telemetry import default_provider, export_run
from persistence import forget_thread, make_checkpointer
from runtime import RuntimeConfig, build_agent_deps, catalog_problems
from schemas import AuditEvent, Citation, GateStatus, new_state

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("platform.api")

# Unset means production: a process started without saying what it is must not come up with
# the development sign-in, where anyone can ask for a token for any role.
APP_ENV = os.environ.get("APP_ENV", "").strip().lower() or "production"
# Fail closed: any environment name that is not explicitly a development one gets production rules.
IS_PRODUCTION = APP_ENV not in {"dev", "development", "local", "test"}
REVIEWER_ROLE = "Lakehouse.Admin"
_DEV_HINT = ". For the local demo on stand-ins, set APP_ENV=dev."

CHECKPOINT_BACKEND = os.environ.get("CHECKPOINT_BACKEND", "sqlite").lower()
RUNTIME = RuntimeConfig.from_env()
DEV_TOKENS_ENABLED = not IS_PRODUCTION and ACTIVE_IDP is IDP

if IS_PRODUCTION:
    # Fail closed: a production process must not start on development stand-ins.
    problems = RUNTIME.production_problems()
    if ACTIVE_IDP is IDP:
        problems.append("IDENTITY_PROVIDER=entra (the simulated provider signs its own tokens)")
    if CHECKPOINT_BACKEND == "memory":
        problems.append("a durable CHECKPOINT_BACKEND (sqlite or postgres)")
    if problems:
        raise RuntimeError(f"APP_ENV={APP_ENV} is treated as production and requires: " + "; ".join(problems) + _DEV_HINT)

DEPS = build_agent_deps(RUNTIME)
if IS_PRODUCTION and (problems := catalog_problems(RUNTIME, DEPS.catalog)):
    raise RuntimeError(f"APP_ENV={APP_ENV} is treated as production and requires: " + "; ".join(problems) + _DEV_HINT)
CHECKPOINTER = make_checkpointer(CHECKPOINT_BACKEND)
GRAPH_CATALOG = DEPS.catalog
GRAPH = build_graph(DEPS, checkpointer=CHECKPOINTER)
logger.info(
    "startup env=%s identity_provider=%s checkpoint_backend=%s agents=%s warehouse=%s retriever=%s catalog=%s question_scope=%s scope_model=%s",
    APP_ENV, ACTIVE_IDP.name, CHECKPOINT_BACKEND, RUNTIME.agent_backend, RUNTIME.warehouse_backend,
    RUNTIME.retriever_backend, RUNTIME.catalog_source, DEPS.question_scope,
    "none" if DEPS.scope_verifier is None else DEPS.scope_verifier.name,
)

app = FastAPI(
    title="Enterprise AI Platform",
    version="0.1.0",
    description="Multi-agent workflow over a governed Snowflake lakehouse with fail-closed gates.",
)
bearer = HTTPBearer(auto_error=False)


@app.exception_handler(RequestValidationError)
async def _request_not_valid(request: Request, exc: RequestValidationError) -> JSONResponse:
    """The usual 422, which repeats the offending input. Text that cannot be encoded (a lone surrogate in a
    question) used to turn that reply into a 500; then the reply says only that the body is not valid."""
    try:
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})
    except (UnicodeError, ValueError, TypeError):
        return JSONResponse(status_code=422, content={"detail": "The request body is not valid."})


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class QueryRequest(_Request):
    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


# Identifiers only: these are logged and exported in traces. The same rule as agentcore_app.JobRun.
# Wide enough for Airflow run ids (its default pattern allows "~" and 250 characters).
_IDENTIFIER = r"^[A-Za-z0-9_.:+~-]{1,250}$"


class JobQueryRequest(_Request):
    client_id: str = Field(pattern=_IDENTIFIER)
    client_secret: str = Field(min_length=1, max_length=512)
    airflow_dag_id: str = Field(pattern=_IDENTIFIER)
    airflow_dag_run_id: str = Field(pattern=_IDENTIFIER)
    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class ReviewRequest(_Request):
    approved: bool
    comment: str | None = Field(default=None, max_length=2_000)


class DevTokenRequest(_Request):
    upn: str = Field(pattern=r"^[^@\s]+@[^@\s]+$")
    role: str = Field(description="One of the Entra app roles, e.g. Lakehouse.Operator")


class DevTokenResponse(BaseModel):
    access_token: str
    token_type: str = "Bearer"
    audience: str = API_AUDIENCE


class HitlInfo(BaseModel):
    ticket: str
    reason: str | None


class QueryResponse(BaseModel):
    thread_id: str
    trace_id: str
    status: GateStatus
    route: str | None
    answer: str | None
    citations: list[Citation]
    refusal_reason: str | None
    hitl: HitlInfo | None = None
    audit: list[AuditEvent] | None = None
    usage: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


AUTH_REFUSAL = "Authentication failed."


def _unauthorized(err: AuthError) -> HTTPException:
    """One answer for every failed sign-in. The reason names the expected audience, the identity
    provider's error code and whether a client id is registered: it goes to the log, where
    auth.py records it, not to the caller."""
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED, detail=AUTH_REFUSAL,
        headers={"WWW-Authenticate": "Bearer"},
    )


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> AuthContext:
    """Validate the caller's JWT and run the OBO exchange."""
    if creds is None:
        logger.warning("auth.user_obo.denied reason=no bearer token")
        raise _unauthorized(AuthError("Missing bearer token."))
    try:
        return authenticate_user(creds.credentials)
    except AuthError as err:
        raise _unauthorized(err) from err


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _to_response(thread_id: str, out: dict[str, Any], include_audit: bool, usage: dict[str, Any] | None = None) -> QueryResponse:
    interrupts = out.get("__interrupt__") or []
    hitl = None
    status_value = GateStatus(out.get("gate_status", GateStatus.REFUSED))
    answer = out.get("final_response")
    if interrupts:  # run is paused waiting for a reviewer; nothing is released
        payload = interrupts[0].value
        hitl = HitlInfo(ticket=payload["ticket"], reason=payload.get("reason"))
        status_value = GateStatus.HITL_REVIEW
        answer = f"This answer is withheld pending human review (ticket {hitl.ticket})."
    released = status_value is GateStatus.PASSED
    route = out.get("route")
    return QueryResponse(
        thread_id=thread_id,
        trace_id=out.get("trace_id", thread_id),
        status=status_value,
        route=route.value if route else None,
        answer=answer,
        citations=out.get("citations", []) if released else [],
        refusal_reason=None if released else out.get("refusal_reason"),
        hitl=hitl,
        audit=out.get("audit_telemetry") if include_audit else None,
        usage=usage if usage and usage["model_calls"] else None,
    )


# A run held for review keeps its whole state in the checkpoint store until a reviewer decides.
# Without a limit any signed-in user could fill that store. The count is kept in the shared store
# (shared_state.py), so replicas that share it share the limit. With the default in-memory store it is
# this process's own, which is right for one replica.
MAX_HOLDS_PER_PRINCIPAL = 20
MAX_HOLDS_TOTAL = 500
if _problems := replica_problems("API_REPLICAS", needs_shared_checkpoints=True):
    raise RuntimeError("The API will not start: " + "; ".join(_problems))
STATE = configured_store()
RECONCILE_EVERY_SECONDS = 30.0
_last_reconcile = [0.0]
_HOLDS_KEY = "holds"


def _is_waiting(thread_id: str) -> bool:
    snapshot = GRAPH.get_state(_config(thread_id))
    return bool(snapshot.next and any(task.interrupts for task in snapshot.tasks))


def _load_holds() -> None:
    """Add the runs already waiting in the checkpoint store to the count, so a count that was lost with its store
    is rebuilt from the runs themselves. A run decided on another replica while this one was starting can be
    added back here; `_reconcile_holds` is what takes such an entry out again."""
    try:
        # Read the whole listing first. The SQLite and Postgres savers hold their lock while they
        # list, and reading a run's state takes the same lock: doing both at once never returns.
        thread_ids = {item.config.get("configurable", {}).get("thread_id") for item in list(CHECKPOINTER.list(None))}
        waiting: dict[str, str] = {}
        for thread_id in sorted(t for t in thread_ids if t):
            snapshot = GRAPH.get_state(_config(thread_id))
            if snapshot.next and any(task.interrupts for task in snapshot.tasks):
                waiting[thread_id] = str(snapshot.values.get("principal") or "").casefold()
        if waiting:
            STATE.update(_HOLDS_KEY, lambda value: ({"held": waiting | ((value or {}).get("held") or {})}, None))
    except Exception as err:  # noqa: BLE001 - a store that cannot be listed or written leaves the count as it is
        logger.warning("holds.load_failed error=%s", type(err).__name__)


def _reconcile_holds(principal: str | None = None) -> None:
    """Drop counted runs that are no longer waiting: their checkpoint store was lost, a release never reached the
    store, or a starting replica counted a run that was being decided. Only entries seen as not waiting are
    removed, and a decided run never waits again, so this cannot uncount a live one. It reads each run's state,
    so it is called when a caller is about to be refused for the count, and at most every RECONCILE_EVERY_SECONDS
    in this process."""
    now = time.monotonic()
    if now - _last_reconcile[0] < RECONCILE_EVERY_SECONDS:
        return
    _last_reconcile[0] = now
    try:
        held = _held()
        stale = {t for t, owner in held.items() if (principal is None or owner == principal) and not _is_waiting(t)}
        if stale:
            def drop(value: dict[str, Any] | None) -> tuple[dict[str, Any] | None, None]:
                kept = {k: v for k, v in ((value or {}).get("held") or {}).items() if k not in stale}
                return ({"held": kept} if kept else None), None

            STATE.update(_HOLDS_KEY, drop)
            logger.warning("holds.reconciled dropped=%s", len(stale))
    except Exception as err:  # noqa: BLE001 - the count stays as it was, which refuses rather than admits
        logger.warning("holds.reconcile_failed error=%s", type(err).__name__)


def _held() -> dict[str, str]:
    """thread id -> requester, for every run counted as waiting."""
    return dict((STATE.read(_HOLDS_KEY) or {}).get("held") or {})


class HoldsUnavailable(RuntimeError):
    """The count of waiting runs could not be read or written."""


def _hold(thread_id: str, principal: str) -> bool:
    """Record a run held for review, unless this caller or the store has too many. Raises HoldsUnavailable if the
    count cannot be read: a limit that cannot be checked was not passed, and the caller is told which it was."""
    principal = principal.casefold()   # one person is one caller however their name is cased

    def add(value: dict[str, Any] | None) -> tuple[dict[str, Any], str | None]:
        held = dict((value or {}).get("held") or {})
        if len(held) >= MAX_HOLDS_TOTAL:
            return {"held": held}, "total"
        if sum(1 for owner in held.values() if owner == principal) >= MAX_HOLDS_PER_PRINCIPAL:
            return {"held": held}, "principal"
        held[thread_id] = principal
        return {"held": held}, None

    try:
        full = STATE.update(_HOLDS_KEY, add)
        if full:                       # before refusing, make sure the count is of runs that still exist
            _reconcile_holds(principal if full == "principal" else None)
            full = STATE.update(_HOLDS_KEY, add)
        return full is None
    except Exception as err:  # noqa: BLE001
        logger.error("holds.count_unavailable error=%s", type(err).__name__)
        raise HoldsUnavailable from None


def _release(thread_id: str) -> None:
    def drop(value: dict[str, Any] | None) -> tuple[dict[str, Any] | None, None]:
        held = {k: v for k, v in ((value or {}).get("held") or {}).items() if k != thread_id}
        return ({"held": held} if held else None), None

    try:
        STATE.update(_HOLDS_KEY, drop)
    except Exception as err:  # noqa: BLE001 - must not raise: it runs after the decision was made
        # The decided run stays counted until `_reconcile_holds` finds it gone, the next time a caller is at a cap.
        logger.error("holds.release_lost thread_id=%s error=%s", thread_id, type(err).__name__)


_load_holds()


TEAM_BUDGETS = TeamBudgets.from_env()      # malformed limits stop this service from starting; nothing else reads them


def _run(query: str, ctx: AuthContext, include_audit: bool) -> QueryResponse:
    state = new_state(query)
    state["auth_context"] = ctx.model_dump(mode="json")
    thread_id = state["trace_id"]
    paused = False
    team = ctx.snowflake_role
    try:
        TEAM_BUDGETS.check(team)          # before any model is called
    except TeamBudgetExceeded as err:
        logger.warning("query.team_budget_refused team=%s", team)
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, str(err)) from None
    except TeamBudgetUnavailable as err:      # the shared store is down: refuse, do not run unmetered
        logger.error("query.team_budget_unavailable team=%s", team)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(err)) from None
    started = time.perf_counter()
    with request_budget() as budget:  # token ceiling for every model call this request makes
        try:
            out = GRAPH.invoke(state, config=_config(thread_id))
            paused = bool(out.get("__interrupt__"))
        finally:
            TEAM_BUDGETS.spend(team, budget.summary())   # also when the run crashed: the tokens were spent
            if not paused:  # keep state on disk only while a reviewer is pending, also when the run crashed
                forget_thread(CHECKPOINTER, thread_id)
    elapsed_ms = (time.perf_counter() - started) * 1000
    held: bool | None = None
    if paused:
        try:
            held = _hold(thread_id, ctx.principal)
        except HoldsUnavailable:
            held = None
    if paused and not held:
        forget_thread(CHECKPOINTER, thread_id)
        logger.warning("query.hold_refused thread_id=%s principal=%s counted=%s", thread_id, loggable(ctx.principal), held is not None)
        export_run(out, default_provider(), usage=budget.summary(), team=team, duration_ms=elapsed_ms)   # the run happened: it still leaves its trace
        if held is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                "This answer needs human review and it cannot be held for one right now. Nothing was kept. Try again shortly.")
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "This answer needs human review and too many answers are already waiting for it. Nothing was kept.",
        )
    logger.info(
        "query.done thread_id=%s principal=%s status=%s route=%s",
        thread_id, ctx.principal, out.get("gate_status"), out.get("route"),
    )
    export_run(out, default_provider(), usage=budget.summary(), team=team, duration_ms=elapsed_ms)
    return _to_response(thread_id, out, include_audit, budget.summary())


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    """Liveness only. This route needs no sign-in, so it says nothing about the configuration. Answered on the
    event loop, so it does not wait behind requests that occupy the worker threads."""
    return {"status": "ok"}


@app.get("/v1/config")
def config_report(caller: AuthContext = Depends(current_user)) -> dict[str, Any]:
    """How this process is configured (admins only)."""
    if caller.snowflake_role != APP_ROLE_TO_SNOWFLAKE_ROLE[REVIEWER_ROLE]:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"Configuration requires the {REVIEWER_ROLE} role.")
    return {
        "env": APP_ENV, "catalog_tables": len(GRAPH_CATALOG), "question_scope": DEPS.question_scope,
        "question_scope_model": "none (word matching only)" if DEPS.scope_verifier is None else DEPS.scope_verifier.name,
        "identity_provider": ACTIVE_IDP.name, "checkpoint_backend": CHECKPOINT_BACKEND,
        "agent_backend": RUNTIME.agent_backend, "warehouse_backend": RUNTIME.warehouse_backend,
        "retriever_backend": RUNTIME.retriever_backend, "catalog": RUNTIME.catalog_source,
    }


@app.get("/v1/usage")
def usage_report(caller: AuthContext = Depends(current_user)) -> dict[str, Any]:
    """Token and cost totals by role and model since this process started (admins only)."""
    if caller.snowflake_role != APP_ROLE_TO_SNOWFLAKE_ROLE[REVIEWER_ROLE]:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"Usage reporting requires the {REVIEWER_ROLE} role.")
    try:
        teams: list[dict[str, Any]] | None = TEAM_BUDGETS.report()
    except Exception:  # noqa: BLE001
        teams = None                          # the shared store is down or damaged: say so, do not report zeros
    return {"usage": METER.report(), "teams": teams, "fallbacks": FALLBACKS.report()}


@app.get("/v1/tools")
def list_tools() -> dict[str, Any]:
    return {"tools": [t.model_dump(by_alias=True) for t in MCP_TOOL_REGISTRY.values()]}


@app.post("/v1/query", response_model=QueryResponse, response_model_exclude_none=True)
def query(
    body: QueryRequest,
    include_audit: bool = Query(default=False),
    ctx: AuthContext = Depends(current_user),
) -> QueryResponse:
    """User path. A refused request is a normal 200 response with status REFUSED."""
    return _run(body.query, ctx, include_audit)


@app.post("/v1/jobs/query", response_model=QueryResponse, response_model_exclude_none=True)
def job_query(body: JobQueryRequest, include_audit: bool = Query(default=False)) -> QueryResponse:
    """Headless path for scheduled DAGs. Never pauses for human review."""
    try:
        ctx = authenticate_service(
            body.client_id, body.client_secret, body.airflow_dag_id, body.airflow_dag_run_id
        )
    except AuthError as err:
        raise _unauthorized(err) from err
    return _run(body.query, ctx, include_audit)


class PendingReview(BaseModel):
    thread_id: str
    ticket: str
    requested_by: str | None
    query: str | None
    draft_response: str | None
    reason: str | None
    citations: list[Citation]


def _reviewer(ctx: AuthContext = Depends(current_user)) -> AuthContext:
    if ctx.snowflake_role != APP_ROLE_TO_SNOWFLAKE_ROLE[REVIEWER_ROLE]:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"Reviewing requires the {REVIEWER_ROLE} role.")
    return ctx


def _pending(thread_id: str) -> Any:
    snapshot = GRAPH.get_state(_config(thread_id))
    if not snapshot.next or not any(task.interrupts for task in snapshot.tasks):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No run is awaiting review for this thread.")
    return snapshot


@app.get("/v1/review/{thread_id}", response_model=PendingReview)
def get_review(thread_id: str, reviewer: AuthContext = Depends(_reviewer)) -> PendingReview:
    """What the reviewer is being asked to approve: the draft, its citations and why it was held."""
    snapshot = _pending(thread_id)
    payload = next(i.value for task in snapshot.tasks for i in task.interrupts)
    values = snapshot.values
    return PendingReview(
        thread_id=thread_id, ticket=payload["ticket"], requested_by=values.get("principal"),
        query=values.get("query"), draft_response=values.get("draft_response"),
        reason=payload.get("reason"), citations=values.get("citations", []),
    )


# One decision at a time per run, across every replica that shares the store: a lease, not a lock in this
# process. It expires on its own if the replica holding it dies. A resumed run that takes longer than the
# lease is no longer protected from a second decision.
REVIEW_LEASE_SECONDS = 900.0
REVIEW_WAIT_SECONDS = 2.0
_REVIEWS = Leases(STATE, 1, REVIEW_LEASE_SECONDS)


@contextlib.contextmanager
def _deciding(thread_id: str) -> Iterator[None]:
    """Hold the run for one reviewer. A second reviewer waits a moment for the first to finish (and then finds
    the run gone); past that, or if the store cannot be reached, they are told to try again. If the replica
    deciding a run dies, nobody can decide that run until its lease expires."""
    _pending(thread_id)                # 404 before anything is written for a run that is not waiting
    owner, deadline, lease = f"review:{thread_id}", time.monotonic() + REVIEW_WAIT_SECONDS, None
    try:
        while (lease := _REVIEWS.acquire(owner)) is None and time.monotonic() < deadline:
            time.sleep(0.1)
    except StateUnavailable:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Reviews cannot be decided right now. Try again shortly.") from None
    if lease is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Another reviewer is deciding this run. Try again shortly.")
    try:
        yield
    finally:
        try:
            _REVIEWS.release(owner, lease)
        except Exception as err:  # noqa: BLE001 - the lease expires on its own
            logger.error("review.release_lost thread_id=%s error=%s", thread_id, type(err).__name__)


@app.post("/v1/review/{thread_id}", response_model=QueryResponse, response_model_exclude_none=True)
def review(
    thread_id: str,
    body: ReviewRequest,
    include_audit: bool = Query(default=False),
    reviewer: AuthContext = Depends(_reviewer),
) -> QueryResponse:
    """Approve or reject a paused run. The reviewer's identity comes from
    their token, must hold the admin role, and must not be the requester.
    Decisions on one run are serialised through the shared store, so the first one
    wins on whichever replica it lands. That needs a checkpoint store the replicas share as well."""
    with _deciding(thread_id):
        snapshot = _pending(thread_id)  # checked again under the lease: a decided run is gone
        # Compared as the hold count compares names: one person is one person however their name is cased.
        if str(snapshot.values.get("principal") or "").casefold() == reviewer.principal.casefold():
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Reviewers cannot approve their own requests.")
        paused = False
        # A resumed run is checked against, and charged to, the reviewer's team: the stored run keeps the
        # requester's name but not their role.
        try:
            TEAM_BUDGETS.check(reviewer.snowflake_role)
        except TeamBudgetExceeded as err:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, str(err)) from None
        except TeamBudgetUnavailable as err:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(err)) from None
        with request_budget() as budget:  # a resumed run can call models too
            try:
                out = GRAPH.invoke(
                    Command(resume={"approved": body.approved, "reviewer": reviewer.principal, "comment": body.comment}),
                    config=_config(thread_id),
                )
                paused = bool(out.get("__interrupt__"))
            finally:
                TEAM_BUDGETS.spend(reviewer.snowflake_role, budget.summary())   # a resumed run is charged to the reviewer's team
                if not paused:
                    _release(thread_id)
                    forget_thread(CHECKPOINTER, thread_id)
    logger.info(
        "review.done thread_id=%s reviewer=%s approved=%s status=%s",
        thread_id, reviewer.principal, body.approved, out.get("gate_status"),
    )
    export_run(out, default_provider(), usage=budget.summary(), team=reviewer.snowflake_role)
    return _to_response(thread_id, out, include_audit, budget.summary())


@app.post("/v1/dev/token", response_model=DevTokenResponse)
def dev_token(body: DevTokenRequest) -> DevTokenResponse:
    """Stand-in for Entra sign-in so the prototype can be exercised locally."""
    if not DEV_TOKENS_ENABLED:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found.")
    if body.role not in APP_ROLE_TO_SNOWFLAKE_ROLE:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Unknown role '{body.role}'.")
    token = IDP.issue_user_token(body.upn, f"oid-{abs(hash(body.upn)) % 10**8:08d}", [body.role])
    return DevTokenResponse(access_token=token)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
