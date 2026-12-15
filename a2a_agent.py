"""a2a_agent.py - The platform's agent as an Agent-to-Agent (A2A) server.

MCP lets another team's agent call this platform's tools and get evidence back. A2A lets it hand this platform's
agent a whole question and get an answer back. Same gates either way: this file is a front door and nothing more.
A question that arrives here runs through the same workflow as one sent to the API (graph.run_query), as the
caller, and what goes back is what the API would have released: the answer with its citations, or a refusal.

Three things follow from the other side being an agent and not a person:
  * It is authenticated like anyone else. The caller's bearer token is checked on every request; no token, no
    task. A partner identity (tenancy.py) is refused here, because this door applies no partner grant.
  * What it sends is untrusted text. It goes into the workflow as a question and is treated as one.
  * Nothing is held for it. An answer that would need human review is not released and not queued: review holds
    live in the API. The other agent is told the answer was withheld.

The agent card at /.well-known/agent-card.json is public by design. It names one skill and how to sign in, and
says nothing about tables, roles or data.

Simulated: tested in process with the A2A SDK's own client, the development identity provider and the scripted
agents. No other organisation's agent has called it, and it has not run on AgentCore Runtime.

Run:  python a2a_agent.py     (A2A_PUBLIC_URL, A2A_HOST, A2A_PORT)
"""

import logging
import os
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
from graph import AgentDeps, build_graph, run_query
from schemas import GateStatus

logger = logging.getLogger(__name__)

SKILL_ID = "answer_governed_question"
RPC_PATH = "/a2a"
CARD_PATH = "/.well-known/agent-card.json"
MAX_QUESTION = 2000
MAX_BODY_BYTES = 64 * 1024
NOT_AUTHENTICATED = "Not authenticated."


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
    body of bounded size. The check happens here, once, before the A2A machinery sees the request."""

    def __init__(self, app: Any, idp: IdentityProvider | None = None) -> None:
        self._app, self._idp = app, idp

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"] == CARD_PATH:
            await self._app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        length = headers.get("content-length", "")
        if not length.isdigit() or int(length) > MAX_BODY_BYTES:
            await JSONResponse({"error": "A request needs a Content-Length of at most 64 KB."}, status_code=413)(scope, receive, send)
            return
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
        scope["platform.caller"] = ctx
        await self._app(scope, receive, send)


class PlatformExecutor(AgentExecutor):
    """One A2A task is one question through the gated workflow."""

    def __init__(self, deps: AgentDeps | None = None) -> None:
        self._graph = build_graph(deps or AgentDeps())

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if context.current_task is None and context.message is not None:
            await event_queue.enqueue_event(new_task_from_user_message(context.message))
        updater = TaskUpdater(event_queue, context.task_id or "", context.context_id or "")

        async def refuse(reason: str) -> None:
            await updater.reject(new_text_message(reason, context_id=context.context_id, task_id=context.task_id))

        caller = context.call_context.state.get("caller") if context.call_context else None
        if not isinstance(caller, AuthContext) or caller.is_expired:
            await refuse(NOT_AUTHENTICATED)                  # cannot happen behind RequireCaller; refused all the same
            return
        question = (context.get_user_input() or "").strip()
        if not question or len(question) > MAX_QUESTION:
            await refuse(f"Send one question of up to {MAX_QUESTION} characters as plain text.")
            return
        try:
            outcome = await anyio.to_thread.run_sync(run_query, question, caller, self._graph)
        except Exception:  # noqa: BLE001 - a crash is a refusal; the detail stays in the log
            logger.exception("a2a.run_failed caller=%s", caller.token_fingerprint)
            await refuse("The request could not be completed.")
            return
        status = GateStatus(outcome.get("gate_status", GateStatus.REFUSED))
        if outcome.get("__interrupt__") or status is GateStatus.HITL_REVIEW:
            await refuse("This answer needs human review and was withheld. Ask through the platform's own interface to have it reviewed.")
            return
        if status is not GateStatus.PASSED or not outcome.get("final_response"):
            await refuse(str(outcome.get("refusal_reason") or "The request was refused."))
            return
        citations = [c.model_dump(mode="json") if hasattr(c, "model_dump") else c for c in outcome.get("citations", [])]
        await updater.add_artifact(
            [new_text_part(str(outcome["final_response"])), new_data_part({"citations": citations, "trace_id": outcome.get("trace_id")})],
            name="answer",
        )
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id or "", context.context_id or "").cancel()


def build_app(public_url: str, idp: IdentityProvider | None = None, deps: AgentDeps | None = None) -> RequireCaller:
    card = agent_card(public_url)
    handler = DefaultRequestHandler(agent_executor=PlatformExecutor(deps), task_store=InMemoryTaskStore(), agent_card=card)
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
