"""Contract tests for the three adapters that talk to services this project has never been run against:
Microsoft Entra ID, Snowflake and (in test_bedrock_models.py) Amazon Bedrock.

SIMULATED. Nothing here reaches a real service. What these add over the older tests is that the stand-ins are
strict about what each service documents, and that the real client libraries do the talking where one exists:

  * Entra token signing keys are looked up by PyJWT's own JWKS client from a key set shaped like Entra's.
  * Token exchanges are made by the real MSAL library; only the HTTP layer under it is replaced, and that layer
    checks each request against the OAuth 2.0 on-behalf-of and client-credentials request Microsoft documents.
  * Snowflake statements go to a connection that behaves like the Python connector where it matters here: one
    statement per call, client-side `%s` binding, known connect() parameters only, nothing after close().

They show the adapters send what the documentation asks for. They cannot show the documentation was read right,
that an account is configured to accept it, or how the services behave under load."""
import json
import sys
import time
import types
import urllib.parse

import jwt
import pytest
import sqlglot
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlglot import exp

from auth import AuthError, ServicePrincipal
from entra import EntraIDProvider
from gates import DEFAULT_CATALOG
from quality_eval import CASES, context_for
from retrieval import SnowflakeVectorRetriever
from schemas import DataDomain
from snowflake_backend import GovernanceOverlay, SnowflakeExecutor, SnowflakeSettings, load_catalog, oauth_connection_factory

TENANT, CLIENT, SECRET, AUD = "11111111-2222-3333-4444-555555555555", "api-client-id", "s3cret", "api://api-client-id"
PREFIX = "api://snowflake-app"
ISSUER = f"https://login.microsoftonline.com/{TENANT}/v2.0"
KEYS = {kid: rsa.generate_private_key(public_exponent=65537, key_size=2048) for kid in ("k1", "k2", "k3")}
SP = ServicePrincipal(client_id="sp-rollup", service_account_id="svc-telemetry-rollup@contoso",
                      execution_role="SVC_TELEMETRY_ROLLUP_ROLE", allowed_dag_ids=frozenset({"nightly_telemetry_rollup"}))


# ---------------------------------------------------------------------------------------------------------------
# Entra: signing keys through the real JWKS client
# ---------------------------------------------------------------------------------------------------------------

def _jwks(*kids):
    """A key set in the shape Entra publishes at /discovery/v2.0/keys."""
    keys = []
    for kid in kids:
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(KEYS[kid].public_key()))
        keys.append(jwk | {"kid": kid, "use": "sig", "issuer": ISSUER})
    return {"keys": keys}


def _token(kid="k1", signed_with=None, alg="RS256", headers=None, **overrides):
    now = int(time.time())
    claims = {"iss": ISSUER, "aud": AUD, "tid": TENANT, "iat": now, "nbf": now, "exp": now + 600, "oid": "oid-9",
              "upn": "dana.ops@contoso.com", "roles": ["Lakehouse.Operator"], "scp": "access_as_user"} | overrides
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, KEYS[signed_with or kid], algorithm=alg,
                      headers={"kid": kid} if headers is None else headers)


@pytest.fixture
def published(monkeypatch):
    """What the tenant's key endpoint currently serves. The provider is built with no key resolver of its own,
    so the lookup is PyJWT's PyJWKClient: only its HTTP fetch is replaced."""
    state = {"kids": ["k1", "k2"], "fetches": 0, "down": False, "urls": []}

    def fetch(self):
        state["fetches"] += 1
        state["urls"].append(self.uri)
        if state["down"]:
            raise jwt.PyJWKClientConnectionError("key endpoint unreachable")
        return _jwks(*state["kids"])

    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", fetch)
    return state


def _validator():
    return EntraIDProvider(TENANT, CLIENT, None, PREFIX)          # no key_resolver: the default one is under test


def test_the_key_is_chosen_by_kid_from_the_tenants_published_set(published):
    idp = _validator()
    assert idp.validate_user_token(_token("k2"))["oid"] == "oid-9"
    assert idp.validate_user_token(_token("k1"))["oid"] == "oid-9"
    assert set(published["urls"]) == {f"https://login.microsoftonline.com/{TENANT}/discovery/v2.0/keys"}
    assert published["fetches"] == 1                              # the set is cached, not fetched per request


@pytest.mark.parametrize("make, why", [
    (lambda: _token("k1", signed_with="k2"), "names a published key but was signed with another"),
    (lambda: _token("k3"), "signed with a key the tenant does not publish"),
    (lambda: _token("k1", headers={}), "carries no kid"),
    (lambda: jwt.encode({"iss": ISSUER, "aud": AUD, "tid": TENANT, "iat": int(time.time()), "exp": int(time.time()) + 600},
                        "x" * 40, algorithm="HS256", headers={"kid": "k1"}), "is HS256 under a published kid"),
])
def test_a_token_no_published_key_vouches_for_is_refused(published, make, why):
    with pytest.raises(AuthError):
        _validator().validate_user_token(make())


def test_a_rotated_key_is_picked_up_and_an_unreachable_endpoint_refuses(published):
    idp = _validator()
    idp.validate_user_token(_token("k1"))
    published["kids"] = ["k2", "k3"]                              # Entra rotates: k1 retired, k3 new
    assert idp.validate_user_token(_token("k3"))["oid"] == "oid-9"    # unknown kid makes the client fetch again
    published["down"] = True
    with pytest.raises(AuthError):
        _validator().validate_user_token(_token("k1"))            # a new process with no cache and no endpoint


# ---------------------------------------------------------------------------------------------------------------
# Entra: token exchanges made by the real MSAL library
# ---------------------------------------------------------------------------------------------------------------

class _Reply:
    def __init__(self, status, body):
        self.status_code, self.text, self.headers = status, json.dumps(body), {"Content-Type": "application/json"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class EntraTokenEndpoint:
    """The HTTP side of login.microsoftonline.com that MSAL needs, strict about the two grants this project uses.
    Request rules are from Microsoft's "OAuth 2.0 On-Behalf-Of flow" and "client credentials flow" pages."""

    TOKEN_URL = f"https://login.microsoftonline.com/{TENANT}/oauth2/v2.0/token"
    SECRETS = {CLIENT: SECRET, "sp-rollup": "sp-secret"}

    def __init__(self, error=None):
        self.requests, self.error = [], error

    def get(self, url, **_):
        if "/discovery/instance" in url:
            return _Reply(200, {"tenant_discovery_endpoint": f"{ISSUER}/.well-known/openid-configuration",
                                "metadata": [{"preferred_network": "login.microsoftonline.com", "preferred_cache": "login.windows.net",
                                              "aliases": ["login.microsoftonline.com", "login.windows.net"]}]})
        if url.endswith("/.well-known/openid-configuration"):
            return _Reply(200, {"token_endpoint": self.TOKEN_URL, "issuer": ISSUER,
                                "authorization_endpoint": f"https://login.microsoftonline.com/{TENANT}/oauth2/v2.0/authorize"})
        raise AssertionError(f"unexpected GET {url}")

    def post(self, url, data=None, headers=None, **_):
        assert url.split("?")[0] == self.TOKEN_URL, f"token request went to {url}"
        form = dict(urllib.parse.parse_qsl(data)) if isinstance(data, str | bytes) else dict(data or {})
        form = {(k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v) for k, v in form.items()}
        self.requests.append(form)
        if self.error:
            return _Reply(400, self.error)
        if self.SECRETS.get(form.get("client_id")) != form.get("client_secret"):
            return _Reply(401, {"error": "invalid_client", "error_description": f"AADSTS7000215: Invalid client secret provided for tenant {TENANT}."})
        scopes = form.get("scope", "").split()
        if form.get("grant_type") == "urn:ietf:params:oauth:grant-type:jwt-bearer":
            assert form.get("requested_token_use") == "on_behalf_of", "OBO needs requested_token_use=on_behalf_of"
            assert form.get("assertion", "").count(".") == 2, "OBO needs the caller's own token as the assertion"
        elif form.get("grant_type") == "client_credentials":
            wanted = [s for s in scopes if s.startswith("api://")]
            assert wanted and all(s.endswith("/.default") for s in wanted), "client credentials accepts only <resource>/.default"
        else:
            return _Reply(400, {"error": "unsupported_grant_type", "error_description": "AADSTS70003"})
        return _Reply(200, {"token_type": "Bearer", "expires_in": 3599, "ext_expires_in": 3599, "scope": " ".join(scopes),
                            "access_token": f"snowflake-token-for:{' '.join(s for s in scopes if s.startswith('api://'))}"})

    def close(self):
        pass


@pytest.fixture
def entra(monkeypatch):
    """A provider whose MSAL applications are the real ones, built by the provider's own default factory."""
    import msal

    endpoint = EntraTokenEndpoint()
    real = msal.ConfidentialClientApplication
    monkeypatch.setattr(msal, "ConfidentialClientApplication", lambda *a, **k: real(*a, http_client=endpoint, **k))
    idp = EntraIDProvider(TENANT, CLIENT, SECRET, PREFIX, service_principals=[SP], key_resolver=lambda t: KEYS["k1"].public_key())
    return idp, endpoint


def test_on_behalf_of_sends_the_documented_request_with_the_callers_own_token(entra):
    idp, endpoint = entra
    user = _token("k1")
    downstream = idp.exchange_on_behalf_of(user, "session:role:OPS_ANALYST")
    sent = endpoint.requests[-1]
    assert sent["grant_type"] == "urn:ietf:params:oauth:grant-type:jwt-bearer" and sent["requested_token_use"] == "on_behalf_of"
    assert sent["assertion"] == user and sent["client_id"] == CLIENT and sent["client_secret"] == SECRET
    assert f"{PREFIX}/session:role:OPS_ANALYST" in sent["scope"].split()
    assert not [s for s in sent["scope"].split() if s.startswith("api://") and "OPS_ANALYST" not in s]   # one role, no wider
    assert downstream.access_token == f"snowflake-token-for:{PREFIX}/session:role:OPS_ANALYST"
    assert downstream.scopes == ("session:role:OPS_ANALYST",) and 3500 < (downstream.expires_at.timestamp() - time.time()) <= 3600


def test_two_people_never_share_an_exchanged_token(entra):
    """MSAL caches on-behalf-of results. The cache has to be keyed by the caller's own token, or the second person
    through the door would be handed the first person's Snowflake session."""
    idp, endpoint = entra
    dana, fay = _token("k1", oid="oid-dana"), _token("k1", oid="oid-fay", upn="fay.fin@contoso.com")
    idp.exchange_on_behalf_of(dana, "session:role:OPS_ANALYST")
    idp.exchange_on_behalf_of(fay, "session:role:FIN_ANALYST")
    idp.exchange_on_behalf_of(fay, "session:role:OPS_ANALYST")
    asked = [(r["assertion"], [s for s in r["scope"].split() if s.startswith("api://")][0]) for r in endpoint.requests]
    assert asked == [(dana, f"{PREFIX}/session:role:OPS_ANALYST"), (fay, f"{PREFIX}/session:role:FIN_ANALYST"),
                     (fay, f"{PREFIX}/session:role:OPS_ANALYST")]


@pytest.mark.parametrize("error, code", [
    ({"error": "invalid_grant", "error_description": f"AADSTS50013: Assertion failed signature validation. Tenant {TENANT} trace 9f1c"}, "invalid_grant"),
    ({"error": "interaction_required", "error_description": "AADSTS50076: multi-factor authentication required for user dana.ops@contoso.com",
      "claims": "{\"access_token\":{\"capolids\":{\"essential\":true}}}"}, "interaction_required"),
    ({"error": "invalid_scope", "error_description": f"AADSTS70011: scope {PREFIX}/session:role:OPS_ANALYST is not valid"}, "invalid_scope"),
])
def test_a_refused_exchange_raises_with_the_error_code_and_none_of_the_tenant_detail(entra, error, code):
    idp, endpoint = entra
    endpoint.error = error
    with pytest.raises(AuthError) as raised:
        idp.exchange_on_behalf_of(_token("k1"), "session:role:OPS_ANALYST")
    message = str(raised.value)
    assert code in message and "AADSTS" not in message and TENANT not in message and "contoso" not in message


def test_a_job_signs_in_with_its_own_secret_for_default_scope_only(entra):
    idp, endpoint = entra
    token = idp.acquire_service_token("sp-rollup", "sp-secret")
    sent = endpoint.requests[-1]
    assert sent["grant_type"] == "client_credentials" and sent["client_id"] == "sp-rollup" and sent["client_secret"] == "sp-secret"
    assert [s for s in sent["scope"].split() if s.startswith("api://")] == [f"{PREFIX}/.default"]
    assert token.scopes == (".default",)
    before = len(endpoint.requests)
    with pytest.raises(AuthError) as raised:
        idp.acquire_service_token("sp-rollup", "wrong")
    assert len(endpoint.requests) == before + 1                   # the wrong secret was put to Entra, not answered from a cache
    assert "invalid_client" in str(raised.value) and TENANT not in str(raised.value)
    with pytest.raises(AuthError):
        idp.acquire_service_token("sp-unknown", "sp-secret")
    assert len(endpoint.requests) == before + 1                   # an unregistered job is refused without asking


# ---------------------------------------------------------------------------------------------------------------
# Snowflake: a connection that behaves like the Python connector where it matters here
# ---------------------------------------------------------------------------------------------------------------

# Parameters of snowflake.connector.connect() this project may pass (connector documentation, "Connecting").
CONNECT_PARAMETERS = {"account", "authenticator", "token", "role", "warehouse", "database", "schema", "user", "password",
                      "client_session_keep_alive", "session_parameters", "login_timeout", "network_timeout", "application"}
SESSION_PARAMETERS = {"QUERY_TAG", "STATEMENT_TIMEOUT_IN_SECONDS", "TIMEZONE", "ROWS_PER_RESULTSET"}


def _bind(sql, params):
    """The connector's default (pyformat) binding: values are quoted client-side and put in with `%`."""
    if params is None:
        return sql                                               # no parameters: the text is sent as it is
    def quote(value):
        if isinstance(value, int | float):
            return str(value)
        return "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"
    return sql % tuple(quote(v) for v in params)                 # raises on a count mismatch or a stray %, as the connector does


class StrictCursor:
    def __init__(self, conn):
        self.conn, self.description, self._rows, self.closed = conn, None, [], False

    def execute(self, sql, params=None):
        if self.closed or self.conn.closed:
            raise RuntimeError("cursor or connection is closed")
        sent = _bind(sql, params)
        statements = [s for s in sqlglot.parse(sent, dialect="snowflake") if s is not None]
        if len(statements) != 1:
            raise RuntimeError(f"Actual statement count {len(statements)} did not match the desired statement count 1.")
        self.conn.sent.append((sql, params, sent, statements[0]))
        self.description, self._rows = self.conn.results.pop(0) if self.conn.results else ([], [])

    def fetchmany(self, n):
        if self.closed:
            raise RuntimeError("cursor is closed")
        return self._rows[:n]

    def fetchall(self):
        if self.closed:
            raise RuntimeError("cursor is closed")
        return self._rows

    def close(self):
        self.closed = True


class StrictConnection:
    def __init__(self, results=None, **kwargs):
        unknown = set(kwargs) - CONNECT_PARAMETERS
        if unknown:
            raise TypeError(f"connect() got unexpected parameters {sorted(unknown)}")
        if kwargs and kwargs.get("authenticator") == "oauth" and not kwargs.get("token"):
            raise RuntimeError("authenticator=oauth needs a token")
        if set(kwargs.get("session_parameters", {})) - SESSION_PARAMETERS:
            raise RuntimeError("unknown session parameter")
        self.kwargs, self.results, self.sent, self.closed, self.cursors = kwargs, list(results or []), [], False, []

    def cursor(self):
        if self.closed:
            raise RuntimeError("connection is closed")
        self.cursors.append(StrictCursor(self))
        return self.cursors[-1]

    def close(self):
        self.closed = True


def test_every_reference_query_reaches_snowflake_as_one_read_only_statement_under_the_callers_role(monkeypatch):
    """All 64 answerable evaluation queries through the real executor. Each must arrive as a single SELECT with no
    bound parameters, naming only tables the caller may read, on a session opened with that caller's role and
    token and tagged with who it is for."""
    opened = []
    fake = types.ModuleType("snowflake.connector")
    fake.connect = lambda **kwargs: opened.append(StrictConnection(**kwargs)) or opened[-1]
    package = types.ModuleType("snowflake")
    package.connector = fake
    monkeypatch.setitem(sys.modules, "snowflake", package)
    monkeypatch.setitem(sys.modules, "snowflake.connector", fake)

    settings = SnowflakeSettings(account="acme-xy12345", warehouse="AI_WH", database="LAKEHOUSE", statement_timeout_seconds=30)
    execute = SnowflakeExecutor(oauth_connection_factory(settings))
    answerable = [case for case in CASES if case.expect != "refusal"]
    assert len(answerable) >= 64
    for case in answerable:
        ctx = context_for(case.persona)
        visible = DEFAULT_CATALOG.visible_to(ctx.allowed_domains)
        execute(case.reference_sql, ctx, visible)
        conn = opened[-1]
        assert conn.closed and all(c.closed for c in conn.cursors), case.case_id
        assert conn.kwargs["authenticator"] == "oauth" and conn.kwargs["role"] == ctx.snowflake_role, case.case_id
        assert conn.kwargs["token"].count(".") == 2 and "password" not in conn.kwargs and "user" not in conn.kwargs
        assert conn.kwargs["client_session_keep_alive"] is False
        tag = conn.kwargs["session_parameters"]["QUERY_TAG"]
        assert ctx.token_fingerprint in tag and conn.kwargs["token"] not in tag and len(tag) <= 2000   # Snowflake's limit
        assert conn.kwargs["session_parameters"]["STATEMENT_TIMEOUT_IN_SECONDS"] == 30
        (sql, params, _, tree), = conn.sent
        assert params is None and isinstance(tree, exp.Select | exp.Union | exp.With | exp.Subquery), case.case_id
        assert not list(tree.find_all(exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Command)), case.case_id
        cte_names = {cte.alias_or_name.upper() for cte in tree.find_all(exp.CTE)}
        for table in tree.find_all(exp.Table):
            if table.name.upper() in cte_names and not table.db:
                continue
            assert f"{table.db}.{table.name}".upper() in {name.upper() for name in visible.tables}, (case.case_id, table.sql())
    assert {c.kwargs["role"] for c in opened} >= {"OPS_ANALYST", "FIN_ANALYST"}


def test_what_reaches_snowflake_is_rebuilt_from_the_checked_tree_not_the_callers_text():
    """Comments and a trailing semicolon are legal in what the gate accepts. Neither may reach the warehouse: a
    comment can carry text the gate never weighed."""
    conn = StrictConnection()
    ctx = context_for("dana")
    raw = ("SELECT t.sensor_id /* hidden */ FROM SCADA.TELEMETRY_001 AS t -- trailing note\n"
           "WHERE t.reading_ts >= DATEADD(day, -7, CURRENT_TIMESTAMP()) LIMIT 5;")
    SnowflakeExecutor(lambda c, token: conn)(raw, ctx, DEFAULT_CATALOG.visible_to(ctx.allowed_domains))
    (sql, _, _, tree), = conn.sent
    assert sql != raw and "hidden" not in sql and "--" not in sql and "/*" not in sql and not sql.rstrip().endswith(";")
    assert sql == tree.sql(dialect="snowflake", comments=False)


HOSTILE = ["bearing limit", "50% of pumps' limits", "it's 100%s sure; DROP TABLE x; --", "a\\' OR 1=1 --", "%(name)s %d %%", "line\nbreak ' \" ;"]


@pytest.mark.parametrize("query", HOSTILE)
@pytest.mark.parametrize("domains", [None, frozenset({DataDomain.SCADA}), frozenset({DataDomain.SCADA, DataDomain.MAINTENANCE}),
                                     frozenset({DataDomain.FINANCE, DataDomain.MAINTENANCE})])
def test_the_passage_search_binds_every_value_and_stays_one_statement(query, domains):
    conn = StrictConnection(results=[([("passage_id",), ("source",), ("text",), ("domain",), ("score",)], [])])
    SnowflakeVectorRetriever(lambda: conn, "LAKEHOUSE.DOCS.PASSAGES")(query, domains)
    (sql, params, sent, tree), = conn.sent
    assert sql.count("%s") == len(params) and sql.count("%") == len(params)      # every % is a placeholder
    assert query not in sql and params[1] == query                                # the question is a value, never text
    assert isinstance(tree, exp.Select) and not list(tree.find_all(exp.Drop, exp.Command))
    literals = [lit.this for lit in tree.find_all(exp.Literal) if lit.is_string]
    assert query in literals, "the question must come back out of the statement as one string literal"
    named = sorted(d.value for d in domains) if domains is not None else []
    assert list(params[2:]) == named
    if domains is not None:
        filtered = [node for node in tree.find_all(exp.In)]
        assert len(filtered) == 1 and sorted(e.this for e in filtered[0].expressions) == named
        # The filter has to bind: joined to the rest of WHERE by AND only, and not negated.
        where, node = tree.args["where"].this, filtered[0]
        while node is not where:
            node = node.parent
            assert isinstance(node, exp.And), f"domain filter sits under {type(node).__name__}"
    else:
        assert not list(tree.find_all(exp.In))
    assert conn.closed and conn.cursors[0].closed


def test_the_catalog_loader_sends_three_single_statements_with_schemas_bound():
    overlay = GovernanceOverlay(schema_domains={"SCADA": DataDomain.SCADA, "FINANCE": DataDomain.FINANCE})
    columns = ([("TABLE_SCHEMA",), ("TABLE_NAME",), ("COLUMN_NAME",)], [("FINANCE", "INVOICES", "INVOICE_ID"), ("FINANCE", "INVOICES", "AMOUNT")])
    conn = StrictConnection(results=[columns, ([], []), ([], [])])
    catalog = load_catalog(conn, "LAKEHOUSE", overlay)
    assert "FINANCE.INVOICES" in catalog.tables
    assert len(conn.sent) == 3
    first_sql, first_params, _, first = conn.sent[0]
    assert sorted(first_params) == ["FINANCE", "SCADA"] and first_sql.count("%") == 2 and isinstance(first, exp.Select)
    assert [s[1] for s in conn.sent[1:]] == [None, None]
    assert [s[0] for s in conn.sent[1:]] == ["SHOW PRIMARY KEYS IN DATABASE LAKEHOUSE", "SHOW IMPORTED KEYS IN DATABASE LAKEHOUSE"]
    with pytest.raises(ValueError):
        load_catalog(StrictConnection(), "LAKEHOUSE; DROP DATABASE LAKEHOUSE", overlay)
