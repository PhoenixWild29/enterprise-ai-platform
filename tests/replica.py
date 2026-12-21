"""Start one replica of the API or of the MCP server for tests/test_replicas.py, as its own process.

    python tests/replica.py api|mcp <port>

Every replica of a test shares TEST_SIGNING_KEY (so a token one accepts, all accept), STATE_STORE and, for the API,
the checkpoint file. Simulated: the development identity provider, the local warehouse, scripted agents, and an
API whose synthesizer invents a quotation so that every answer is held for review."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("APP_ENV", "test")

import auth  # noqa: E402

auth.IDP._key = bytes.fromhex(os.environ["TEST_SIGNING_KEY"])
kind, port = sys.argv[1], int(sys.argv[2])

if kind == "api":
    import uvicorn

    import main
    from graph import AgentDeps, build_graph
    from schemas import Citation

    def invented(query, passages):
        return "Pump is fine.", [Citation(passage_id=passages[0].passage_id, snippet="this snippet was invented, it is not in the source")]

    main.GRAPH = build_graph(AgentDeps(synthesizer=invented), checkpointer=main.CHECKPOINTER)
    main.MAX_HOLDS_PER_PRINCIPAL = int(os.environ.get("TEST_MAX_HOLDS_PER_PRINCIPAL", main.MAX_HOLDS_PER_PRINCIPAL))
    uvicorn.run(main.app, host="127.0.0.1", port=port, log_level="warning")
else:
    import mcp_server
    from graph import AgentDeps
    from tenancy import tenancy_from_env

    os.environ["MCP_RESOURCE_URL"] = f"http://127.0.0.1:{port}/mcp"
    os.environ["MCP_ISSUER_URL"] = f"http://127.0.0.1:{port}"
    server = mcp_server.build_server(AgentDeps(), mcp_server.PlatformTokenVerifier(idp=auth.IDP, resource_url=os.environ["MCP_RESOURCE_URL"]),
                                     tenancy=tenancy_from_env(False))
    server.run(transport="streamable-http", host="127.0.0.1", port=port, stateless_http=True)   # as mcp_server.py runs it
