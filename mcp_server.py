"""mcp_server.py - The platform's data tools as a Model Context Protocol server.

Any MCP client, including an agent behind Amazon Bedrock AgentCore Gateway,
can call these tools. Each call is authenticated with the caller's bearer
token and runs the same gates as every other entry point:

  find_tables      governed tables the caller may query for a question
  search_manuals   passages from manuals and procedures (thin-set gated)
  run_sql          one read-only SELECT, run as the caller (all SQL gates,
                   authorization, row-level security)

These tools return evidence, not answers. A client that writes prose from
the evidence is responsible for its own grounding; the Strands agent and
the LangGraph workflow in this repository add the citation gate for that.

With MCP_TENANCY=partners and MCP_PARTNERS_FILE, the server is for other organisations' agents: see tenancy.py.

Run:  python mcp_server.py      (streamable HTTP; set MCP_RESOURCE_URL and MCP_ISSUER_URL)
"""

import hashlib
import os
from dataclasses import replace
import secrets
import threading
import time
from typing import Any

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer

from auth import ACTIVE_IDP, AuthContext, AuthError, IdentityProvider, authenticate_user
from graph import AgentDeps
from platform_tools import PlatformTools, RunLedger
from telemetry import default_provider, tool_span
from tenancy import Tenancy

CONTEXT_CACHE_SIZE = 512
# The tools' names, parameters and descriptions are the interface a partner's agent reads. Changing any of them
# is a change to that interface: tests/test_tenancy.py pins a fingerprint of them, and this version moves with it.
TOOL_CONTRACT_VERSION = "2026-12-15"


def _outcome(reply: str) -> str:
    return "refused" if reply.lstrip().startswith(("REFUSED", "SECURITY")) else "ok"


class PlatformTokenVerifier:
    """Validates the caller's JWT and runs the on-behalf-of exchange once per
    token. The resulting identity is kept only until the token expires."""

    def __init__(self, idp: IdentityProvider | None = None, resource_url: str | None = None) -> None:
        self.partner_surface = False      # set by build_server when tenancy is on: only then are partner identities accepted
        self._idp = idp or ACTIVE_IDP
        self._resource_url = resource_url
        self._contexts: dict[str, AuthContext] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    async def verify_token(self, token: str) -> AccessToken | None:
        ctx = self.context_for(token)
        if ctx is None:
            return None
        return AccessToken(
            token=token, client_id=ctx.object_id, scopes=list(ctx.scopes), expires_at=int(ctx.expires_at.timestamp()),
            resource=self._resource_url, subject=ctx.principal,
        )

    def context_for(self, token: str) -> AuthContext | None:
        key = self._key(token)
        with self._lock:
            ctx = self._contexts.get(key)
            if ctx is not None and ctx.is_expired:
                del self._contexts[key]
                ctx = None
        if ctx is None:
            try:
                ctx = authenticate_user(token, idp=self._idp, partner_surface=self.partner_surface)
            except AuthError:
                return None
            with self._lock:
                if len(self._contexts) >= CONTEXT_CACHE_SIZE:
                    now = time.time()
                    for stale in [k for k, c in self._contexts.items() if c.expires_at.timestamp() <= now]:
                        del self._contexts[stale]
                    if len(self._contexts) >= CONTEXT_CACHE_SIZE:
                        self._contexts.clear()
                self._contexts[key] = ctx
        return ctx


def build_server(deps: AgentDeps | None = None, verifier: PlatformTokenVerifier | None = None, tenancy: Tenancy | None = None) -> MCPServer:
    deps = deps or AgentDeps()
    resource_url = os.environ.get("MCP_RESOURCE_URL", "http://127.0.0.1:8000/mcp")
    verifier = verifier or PlatformTokenVerifier(resource_url=resource_url)
    verifier.partner_surface = tenancy is not None
    server = MCPServer(
        name="enterprise-ai-platform",
        instructions=("Governed, read-only access to the lakehouse and to operating procedures. Every call runs as the signed-in user. "
                      f"Tool contract {TOOL_CONTRACT_VERSION}."),
        token_verifier=verifier,
        auth=AuthSettings(
            issuer_url=os.environ.get("MCP_ISSUER_URL", "http://127.0.0.1:8000"),
            resource_server_url=resource_url,
            # The verifier checks audience, issuer and tenant itself, through the identity provider.
            validate_token_resource=False,
        ),
    )

    def call(tool: str, text: str, run) -> str:
        """Fail closed: no verified identity, no tool. With tenancy on, no registered partner, no tool either."""
        access = get_access_token()
        ctx = verifier.context_for(access.token) if access else None
        if ctx is None:
            raise PermissionError("Not authenticated.")
        trace_id = secrets.token_hex(16)
        provider = default_provider()
        if tenancy is None:
            ledger = RunLedger(query=text, ctx=ctx, trace_id=trace_id)
            with tool_span(tool, None, provider) as span:
                reply = run(ledger)
                span.finish(_outcome(reply), len(ledger.rows), ledger.audit)
                return reply
        admitted = tenancy.admit(ctx, tool, trace_id)
        partner = admitted.partner.partner_id if admitted.partner else "unregistered"
        if admitted.refusal:
            with tool_span(tool, partner, provider) as span:
                span.finish("not_admitted", 0, [])
            return admitted.refusal
        ledger, reply = RunLedger(query=text, ctx=admitted.ctx, trace_id=trace_id), None
        with tool_span(tool, partner, provider) as span:
            try:
                reply = tenancy.worded_for_a_partner(run(ledger), admitted.ctx)
                span.finish(_outcome(reply), len(ledger.rows), ledger.audit)
                return reply
            finally:        # also when the tool raised: the allowance is settled and the call is on record
                tenancy.finish(admitted, tool, trace_id, reply, len(ledger.rows))

    @server.tool()
    def find_tables(question: str) -> str:
        """List the governed tables relevant to a question that the caller may query, with keys and time columns."""
        return call("find_tables", question, lambda ledger: PlatformTools(deps, ledger).find_tables(question))

    @server.tool()
    def search_manuals(query: str) -> str:
        """Search manuals, procedures and policies. Returns passages with ids, or REFUSED when evidence is too thin."""
        return call("search_manuals", query, lambda ledger: PlatformTools(deps, ledger).search_manuals(query))

    @server.tool()
    def run_sql(sql: str) -> str:
        """Run one read-only Snowflake SELECT as the caller. Returns rows as passages, or REFUSED with the reason."""
        # An MCP client sends a query, not a question, so there is nothing to compare the query with.
        return call("run_sql", sql, lambda ledger: PlatformTools(replace(deps, question_scope="off"), ledger).run_sql(sql))

    return server


def stateless_app(server: MCPServer, host: str = "127.0.0.1") -> Any:
    """The server as an ASGI app that keeps no session: every request stands alone, carrying its own token, so any
    replica can answer any request and the load balancer needs no session affinity. The tools are plain request
    and reply; nothing here sends a message the client did not ask for.

    Without sessions the SDK would still open a listening stream for every signed GET and hold it, uncounted
    against anyone's allowance. Nothing would ever be sent on it, so a GET that carries credentials is answered
    405. One without credentials still gets the 401 it always got (the load balancer's health check expects it)."""
    inner = server.streamable_http_app(stateless_http=True, host=host)

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope.get("method") == "GET" and scope.get("path", "").rstrip("/") == "/mcp" \
                and any(name == b"authorization" for name, _ in scope.get("headers", [])):
            await send({"type": "http.response.start", "status": 405, "headers": [(b"allow", b"POST"), (b"content-length", b"0")]})
            await send({"type": "http.response.body", "body": b""})
            return
        await inner(scope, receive, send)

    return app


def serve(server: MCPServer, host: str, port: int) -> None:
    import uvicorn

    uvicorn.run(stateless_app(server, host), host=host, port=port, log_level="info")


if __name__ == "__main__":
    from auth import IDP
    from runtime import RuntimeConfig, build_agent_deps, catalog_problems

    config = RuntimeConfig.from_env()
    deps = build_agent_deps(config)
    production = (os.environ.get("APP_ENV", "").strip().lower() or "production") not in {"dev", "development", "local", "test"}  # unset means production
    if production:
        # Fail closed: this server reads the same data as the API, so it refuses the same stand-ins.
        skip = ("AGENT_BACKEND", "MODEL_PROVIDER", "SYNTHESIS_MODE", "CHECKPOINT_BACKEND")
        problems = [p for p in config.production_problems() if not p.startswith(skip)] + catalog_problems(config, deps.catalog)
        if ACTIVE_IDP is IDP:
            problems.append("IDENTITY_PROVIDER=agentcore or entra (the simulated provider signs its own tokens)")
        if problems:
            raise SystemExit("The MCP server will not start in production without: " + "; ".join(problems))
    # MCP_TENANCY=partners with MCP_PARTNERS_FILE makes this a server for other organisations: only registered
    # partners are admitted, each inside its own grant and allowances. In production it must be said either way.
    from tenancy import tenancy_from_env

    try:
        tenancy = tenancy_from_env(production)
    except (ValueError, KeyError, TypeError, OSError) as err:
        raise SystemExit(f"The MCP server will not start: {err}") from None
    # MCP_HOST and MCP_PORT: 127.0.0.1:8000 unless set. In a container the host has to be 0.0.0.0 to be reachable.
    from shared_state import replica_problems

    if problems := replica_problems("MCP_REPLICAS"):
        raise SystemExit("The MCP server will not start: " + "; ".join(problems))
    serve(build_server(deps, tenancy=tenancy), os.environ.get("MCP_HOST", "127.0.0.1"), int(os.environ.get("MCP_PORT", "8000")))
