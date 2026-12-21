"""a2a_agent.py - The platform's agent as an Agent-to-Agent (A2A) server.

MCP lets another team's agent call this platform's tools and get evidence back. A2A lets it hand this platform's
agent a whole question and get an answer back. This file is a front door and nothing more. A question that
arrives here runs through the same workflow as one sent to the API (graph.run_query), as the caller, under the
same per-request token ceiling and team allowance, and leaves the same trace. What goes back is what the API
would have released: the answer with its citations, or a refusal.

Three things follow from the other side being an agent and not a person:
  * It is authenticated like anyone else. The caller's bearer token is checked on every request; no token, no
    task. A partner identity (tenancy.py) is refused here, because this door applies no partner grant.
  * What it sends is untrusted text. It goes into the workflow as a question and is treated as one.
  * Nothing is held for it. An answer that would need human review is not released and not queued: review holds
    live in the API. The other agent is told the answer was withheld.

The agent card at /.well-known/agent-card.json is public by design. It names one skill and how to sign in, and
says nothing about tables, roles or data.

What this door does not have:
  * Human review. An answer that needs it is withheld, as said above.
  * Shared tasks. The per-caller limit and the team allowances are counted in the store named by STATE_STORE
    (shared_state.py), but tasks are in this process's memory, so a task can only be read back from the replica
    that ran it. Tasks are dropped after TASK_TTL_SECONDS or when MAX_TASKS is passed, oldest first.
  * A rate limit beyond MAX_IN_FLIGHT_PER_CALLER running questions per caller and MAX_WORKFLOWS in all.
  * Partner grants. A partner identity is refused, and only where MCP_PARTNERS_FILE is set for this process.
  * Ownership of conversation ids. A task belongs to its caller; a context id does not, though naming someone
    else's returns nothing of theirs.
  * Streaming and push notifications. Both are refused.
The production start-up checks are in `__main__`; `build_app` called directly uses whatever it is given.

Simulated: tested in process with the A2A SDK's own client, the development identity provider and the scripted
agents. No other organisation's agent has called it, and it has not run on AgentCore Runtime.

Run:  python a2a_agent.py     (A2A_PUBLIC_URL, A2A_HOST, A2A_PORT)
"""

import logging
import os
import time
from collections import OrderedDict
from typing import Any

import anyio
from a2a.auth.user import UnauthenticatedUser, User
from a2a.helpers import new_data_part, new_task_from_user_message, new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import ServerCallContextBuilder, create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import a2a_pb2 as pb
from a2a.utils.constants import VERSION_HEADER
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse

from auth import ACTIVE_IDP, AuthContext, AuthError, IdentityProvider, authenticate_user
from bedrock_models import request_budget
from shared_state import Leases, StateStore, StateUnavailable, configured_store
from cost_controls import TeamBudgetExceeded, TeamBudgets, TeamBudgetUnavailable
from gates import MAX_QUESTION_CHARS
from graph import AgentDeps, build_graph, run_query
from schemas import GateStatus
from telemetry import default_provider, export_run

logger = logging.getLogger(__name__)

SKILL_ID = "answer_governed_question"
RPC_PATH = "/a2a"
CARD_PATH = "/.well-known/agent-card.json"
MAX_QUESTION = MAX_QUESTION_CHARS   # the one limit every entry point shares (gates.question_input_problem)
MAX_BODY_BYTES = 64 * 1024
MAX_WORKFLOWS = 8                   # questions running at once, in their own threads, apart from sign-in checks
MAX_IN_FLIGHT_PER_CALLER = 2
MAX_STORE_CALLS = 8
MAX_TASKS = 2000
TASK_TTL_SECONDS = 3600.0
NOT_AUTHENTICATED = "Not authenticated."
RELEASED_FIELDS = ("citations", "trace_id")     # the whole of the data part sent with an answer


def agent_card(public_url: str) -> pb.AgentCard:
    card = pb.AgentCard(
        name="Enterprise AI Platform",
        description="Answers questions about plant operations from governed data, as the signed-in caller, with citations. Refuses what it cannot ground.",
        version="1.0.0",
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain", "application/json"],
        capabilities=pb.AgentCapabilities(streaming=False, push_notifications=False),
    )
    card.supported_interfaces.add(url=public_url.rstrip("/") + RPC_PATH, protocol_binding="JSONRPC", protocol_version="1.0")
    card.skills.add(
        id=SKILL_ID, name="Answer a governed data question",
        description="Send a question in plain text. The reply is an answer with citations, or a refusal with the reason.",
        tags=["operations", "telemetry", "maintenance"], input_modes=["text/plain"], output_modes=["text/plain", "application/json"],
    )
    card.security_schemes["bearer"].http_auth_security_scheme.CopyFrom(
        pb.HTTPAuthSecurityScheme(scheme="Bearer", bearer_format="JWT", description="The caller's own access token for this platform."))
    card.security_requirements.add().schemes["bearer"].SetInParent()
    return card


class _Caller(User):
    def __init__(self, ctx: AuthContext) -> None:
        self._ctx = ctx

    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def user_name(self) -> str:
        return f"oid:{self._ctx.object_id}"        # who owns the tasks this caller creates: the directory id, never a name


class CallerContext(ServerCallContextBuilder):
    """What the SDK's handler knows about a request: the verified caller, set by RequireCaller below, and nothing
    else. The default builder would copy every request header into the context, the Authorization header included."""

    def build(self, request: Request) -> ServerCallContext:
        ctx = request.scope.get("platform.caller")
        # The SDK reads the protocol version from a "headers" entry. It gets that one header and no other.
        version = request.headers.get(VERSION_HEADER)
        state = {"caller": ctx, "headers": {VERSION_HEADER: version} if version else {}}
        return ServerCallContext(user=_Caller(ctx) if ctx is not None else UnauthenticatedUser(), state=state)


class RequireCaller:
    """ASGI wrapper: every request except the public agent card must carry a token this platform accepts, and a
    body of bounded size. The check happens here, once, before the A2A machinery sees the request.

    The size limit was tested under uvicorn with h11. A proxy or another HTTP parser in front could treat an odd
    request differently; counting the bytes as they arrive is the part that does not depend on it."""

    def __init__(self, app: Any, idp: IdentityProvider | None = None) -> None:
        self._app, self._idp = app, idp

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"] == CARD_PATH:
            await self._app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        scheme, _, token = headers.get("authorization", "").partition(" ")
        ctx = None
        if scheme.lower() == "bearer" and token.strip():
            try:
                ctx = await anyio.to_thread.run_sync(lambda: authenticate_user(token.strip(), idp=self._idp or ACTIVE_IDP))
            except AuthError:
                ctx = None                                   # the reason is in the auth log, not in the reply
        if ctx is None:
            await JSONResponse({"error": NOT_AUTHENTICATED}, status_code=401, headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
            return
        # A body must say its size, be small, and be exactly that size. Chunked bodies are refused: with both
        # headers present a server follows the chunks and the declared length means nothing.
        length = headers.get("content-length", "")
        if scope["method"] in ("POST", "PUT", "PATCH") and (
                "transfer-encoding" in headers or not length.isdigit() or int(length) > MAX_BODY_BYTES):
            await JSONResponse({"error": "Send a body of at most 64 KB with its Content-Length and no Transfer-Encoding."},
                               status_code=413)(scope, receive, send)
            return
        seen = 0

        async def counted() -> dict[str, Any]:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > MAX_BODY_BYTES:                    # whatever the headers said
                    raise ValueError("request body too large")
            return message

        scope["platform.caller"] = ctx
        await self._app(scope, counted, send)


class BoundedTaskStore(InMemoryTaskStore):
    """Tasks for an hour, and at most MAX_TASKS of them. Without a bound every question ever asked would stay in
    memory, readable by its owner for as long as the process lived."""

    def __init__(self, max_tasks: int = MAX_TASKS, ttl_seconds: float = TASK_TTL_SECONDS, clock: Any = time.monotonic) -> None:
        super().__init__()
        self._max, self._ttl, self._clock = max_tasks, ttl_seconds, clock
        self._saved: OrderedDict[str, tuple[float, ServerCallContext]] = OrderedDict()

    async def save(self, task: pb.Task, context: ServerCallContext) -> None:
        await super().save(task, context)
        now = self._clock()
        if task.id not in self._saved:
            self._saved[task.id] = (now, context)
        expired = [task_id for task_id, (saved, _) in self._saved.items() if now - saved >= self._ttl]
        overflow = list(self._saved)[: max(0, len(self._saved) - len(expired) - self._max)] if len(self._saved) - len(expired) > self._max else []
        for task_id in dict.fromkeys(expired + [t for t in overflow if t not in expired]):
            _, owner = self._saved.pop(task_id)
            await super().delete(task_id, owner)


class PlatformExecutor(AgentExecutor):
    """One A2A task is one question through the gated workflow."""

    def __init__(self, deps: AgentDeps | None = None, budgets: TeamBudgets | None = None, store: StateStore | None = None) -> None:
        self._graph = build_graph(deps or AgentDeps())
        self._budgets = budgets if budgets is not None else TeamBudgets.from_env()
        self._workflows = anyio.CapacityLimiter(MAX_WORKFLOWS)      # not the default pool: sign-in checks use that; per process
        # Per caller, across every replica that shares the store. A lease outlives a crashed process by at most
        # LEASE_SECONDS; a question still running after that long is no longer counted.
        self._running = Leases(store if store is not None else configured_store(), MAX_IN_FLIGHT_PER_CALLER)
        self._store_calls = anyio.CapacityLimiter(MAX_STORE_CALLS)  # their own threads too: a slow store must not hold up sign-in

    def _governed_run(self, question: str, caller: AuthContext) -> dict[str, Any]:
        """The workflow as the API runs it (main._run): team allowance, per-request token ceiling, trace."""
        team = caller.snowflake_role
        self._budgets.check(team)                               # raises before any model is called
        started = time.perf_counter()
        with request_budget() as budget:
            try:
                outcome = run_query(question, caller, self._graph)
            finally:
                self._budgets.spend(team, budget.summary())     # also when the run crashed: the tokens were spent
        export_run(outcome, default_provider(), usage=budget.summary(), team=team, duration_ms=(time.perf_counter() - started) * 1000)
        return outcome

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if context.current_task is None and context.message is not None:
            await event_queue.enqueue_event(new_task_from_user_message(context.message))
        updater = TaskUpdater(event_queue, context.task_id or "", context.context_id or "")

        def say(text: str) -> pb.Message:
            return new_text_message(text, context_id=context.context_id, task_id=context.task_id)

        caller = context.call_context.state.get("caller") if context.call_context else None
        if not isinstance(caller, AuthContext) or caller.is_expired:
            await updater.failed(say(NOT_AUTHENTICATED))         # cannot happen behind RequireCaller; refused all the same
            return
        owner = caller.object_id
        try:
            # Everything from here is inside the try: an exception that escaped would be turned by the SDK into an
            # error reply carrying its message.
            if context.configuration is not None and context.configuration.return_immediately:
                await updater.reject(say("This agent answers in the same call. Send the message without return_immediately."))
                return
            question = (context.get_user_input() or "").strip()
            if not question or len(question) > MAX_QUESTION:
                await updater.reject(say(f"Send one question of up to {MAX_QUESTION} characters as plain text."))
                return
            try:
                lease = await anyio.to_thread.run_sync(self._running.acquire, owner, limiter=self._store_calls)   # the store may be on the network
            except StateUnavailable:
                logger.error("a2a.limits_unavailable caller=%s", caller.token_fingerprint)
                await updater.reject(say("Limits cannot be checked right now. Try again shortly."))
                return
            if lease is None:
                await updater.reject(say("Too many questions from this caller are still running. Try again when one finishes."))
                return
            try:
                outcome = await anyio.to_thread.run_sync(self._governed_run, question, caller, limiter=self._workflows)
            finally:
                with anyio.CancelScope(shield=True):                 # a cancelled request still gives its place back
                    try:
                        await anyio.to_thread.run_sync(self._running.release, owner, lease, limiter=self._store_calls)
                    except Exception as err:  # noqa: BLE001 - the lease expires on its own; the answer is not lost over it
                        logger.error("a2a.release_lost caller=%s error=%s", caller.token_fingerprint, type(err).__name__)
            status = GateStatus(outcome.get("gate_status", GateStatus.REFUSED))
            if outcome.get("__interrupt__") or status is GateStatus.HITL_REVIEW:
                await updater.reject(say("This answer needs human review and was withheld. Ask through the platform's own interface to have it reviewed."))
                return
            if status is not GateStatus.PASSED or not outcome.get("final_response"):
                await updater.reject(say(str(outcome.get("refusal_reason") or "The request was refused.")))
                return
            citations = [c.model_dump(mode="json") if hasattr(c, "model_dump") else c for c in outcome.get("citations", [])]
            released = dict(zip(RELEASED_FIELDS, (citations, outcome.get("trace_id")), strict=True))
            answer_parts = [new_text_part(str(outcome["final_response"])), new_data_part(released)]
        except (TeamBudgetExceeded, TeamBudgetUnavailable) as err:
            await updater.reject(say(str(err)))
            return
        except Exception:  # noqa: BLE001 - a crash is a failed task; the detail stays in the log
            logger.exception("a2a.run_failed caller=%s", caller.token_fingerprint)
            await updater.failed(say("The request could not be completed."))
            return
        await updater.add_artifact(answer_parts, name="answer")
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id or "", context.context_id or "").cancel()


def build_app(public_url: str, idp: IdentityProvider | None = None, deps: AgentDeps | None = None,
              budgets: TeamBudgets | None = None, task_store: InMemoryTaskStore | None = None,
              store: StateStore | None = None) -> RequireCaller:
    card = agent_card(public_url)
    handler = DefaultRequestHandler(agent_executor=PlatformExecutor(deps, budgets, store), task_store=task_store or BoundedTaskStore(), agent_card=card)
    routes = [*create_agent_card_routes(card, card_url=CARD_PATH), *create_jsonrpc_routes(handler, RPC_PATH, context_builder=CallerContext())]
    return RequireCaller(Starlette(routes=routes), idp)


if __name__ == "__main__":
    import uvicorn

    from auth import IDP
    from runtime import RuntimeConfig, build_agent_deps, catalog_problems

    config = RuntimeConfig.from_env()
    deps = build_agent_deps(config)
    if (os.environ.get("APP_ENV", "").strip().lower() or "production") not in {"dev", "development", "local", "test"}:  # unset means production
        problems = [p for p in config.production_problems() if not p.startswith("CHECKPOINT_BACKEND")] + catalog_problems(config, deps.catalog)
        if ACTIVE_IDP is IDP:
            problems.append("IDENTITY_PROVIDER=agentcore or entra (the simulated provider signs its own tokens)")
        if not os.environ.get("A2A_PUBLIC_URL", "").startswith("https://"):
            problems.append("A2A_PUBLIC_URL (an https address other agents can reach)")
        if problems:
            raise SystemExit("The A2A server will not start in production without: " + "; ".join(problems))
    uvicorn.run(build_app(os.environ.get("A2A_PUBLIC_URL", "http://127.0.0.1:9000"), deps=deps),
                host=os.environ.get("A2A_HOST", "127.0.0.1"), port=int(os.environ.get("A2A_PORT", "9000")))
