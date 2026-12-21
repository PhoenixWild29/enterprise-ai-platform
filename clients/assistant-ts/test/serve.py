"""Start the platform's real MCP server for the TypeScript client's tests.

Prints one JSON line ({"url": ..., "tokens": {...}}) and then serves until killed. The identity provider is the
development one, so the tokens are minted here, in the process that will verify them. Simulated: the local
warehouse and the scripted agents, nothing external."""
import json
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("APP_ENV", "test")

import mcp_server  # noqa: E402
from auth import IDP  # noqa: E402
from graph import AgentDeps  # noqa: E402

with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]

people = {"dana": ("dana.ops@contoso.com", "Lakehouse.Operator"), "fay": ("fay.fin@contoso.com", "Lakehouse.Finance")}
tokens = {name: IDP.issue_user_token(upn, f"oid-ts-{name}", [role]) for name, (upn, role) in people.items()}
os.environ["MCP_RESOURCE_URL"] = f"http://127.0.0.1:{port}/mcp"
os.environ["MCP_ISSUER_URL"] = f"http://127.0.0.1:{port}"
server = mcp_server.build_server(AgentDeps(), mcp_server.PlatformTokenVerifier(idp=IDP, resource_url=os.environ["MCP_RESOURCE_URL"]))
print(json.dumps({"url": f"http://127.0.0.1:{port}/mcp", "tokens": tokens, "contract": mcp_server.TOOL_CONTRACT_VERSION}), flush=True)
server.run(transport="streamable-http", host="127.0.0.1", port=port, stateless_http=True)   # as mcp_server.py runs it
