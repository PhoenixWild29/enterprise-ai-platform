"""runtime.py - Assemble the workflow's dependencies from the environment.

  CATALOG_PATH        JSON catalog exported by snowflake_backend.py (default: demo catalog)
  BASELINES_PATH      healthy baselines for flag_anomalies (default: none, every reading gets the z-score)
  QUESTION_SCOPE      auto (default) | enforce | observe | off    auto enforces for a caller when every table they may read has a description
  QUESTION_SCOPE_MODEL  provider:model_id of a model that also reads the request | off
                      (default: with AGENT_BACKEND=llm the agents' own router model, otherwise none and word matching only)
  AGENT_BACKEND       simulated (default) | llm            needs AGENT_MODEL
  FALLBACK_MODEL      provider:model_id            a second model for when a role's own cannot answer (cost_controls.py)
  TEAM_TOKEN_BUDGETS_JSON  {"ROLE": tokens, "*": tokens}  daily token allowance per team (cost_controls.py)
  MODEL_PROVIDER      bedrock (default) | any provider in model_providers.py
                      bedrock uses bedrock_models.py for per-role models and budgets, and AGENT_MODEL must be a
                      Bedrock model id; the others use one model for every role, with no budget
  SYNTHESIS_MODE      extractive (default) | abstractive   see llm_agents.LLMSynthesizer
  WAREHOUSE_BACKEND   simulated (default) | snowflake      needs SNOWFLAKE_ACCOUNT, SNOWFLAKE_WAREHOUSE
  RETRIEVER_BACKEND   keyword (default) | vector | hybrid | snowflake
                      vector, hybrid: CORPUS_PATH (JSONL); snowflake: PASSAGES_TABLE, SNOWFLAKE_CONNECTION_NAME

Settings are validated at startup; optional client libraries (anthropic,
snowflake-connector-python) are imported on first use.
"""

import os
from dataclasses import dataclass, replace

from gates import DEFAULT_CATALOG
from graph import KNOWLEDGE_BASE, AgentDeps
from schemas import Catalog


@dataclass(frozen=True)
class RuntimeConfig:
    agent_backend: str
    warehouse_backend: str
    retriever_backend: str
    catalog_source: str
    synthesis_mode: str = "extractive"
    corpus_path: str | None = None
    model_provider: str = "bedrock"

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        return cls(
            agent_backend=os.environ.get("AGENT_BACKEND", "simulated").lower(),
            warehouse_backend=os.environ.get("WAREHOUSE_BACKEND", "simulated").lower(),
            retriever_backend=os.environ.get("RETRIEVER_BACKEND", "keyword").lower(),
            catalog_source=os.environ.get("CATALOG_PATH") or "demo",
            synthesis_mode=os.environ.get("SYNTHESIS_MODE", "extractive").lower(),
            corpus_path=os.environ.get("CORPUS_PATH") or None,
            model_provider=os.environ.get("MODEL_PROVIDER", "bedrock").lower(),
        )

    def production_problems(self) -> list[str]:
        """Development stand-ins that a production process must not run on."""
        problems: list[str] = []
        if self.agent_backend == "simulated":
            problems.append("AGENT_BACKEND=llm (the simulated SQL generator passes raw SQL through)")
        if self.warehouse_backend == "simulated":
            problems.append("WAREHOUSE_BACKEND=snowflake (the simulated executor returns synthetic rows)")
        if self.retriever_backend == "keyword":
            problems.append("RETRIEVER_BACKEND=vector or snowflake (the keyword retriever uses sample passages)")
        if self.retriever_backend in ("vector", "hybrid") and not self.corpus_path:
            problems.append("CORPUS_PATH (without it the vector retriever indexes the sample passages)")
        if self.agent_backend == "llm" and self.model_provider != "bedrock":
            problems.append("MODEL_PROVIDER=bedrock (models must run inside your own AWS account)")
        if self.synthesis_mode != "extractive":
            problems.append("SYNTHESIS_MODE=extractive (abstractive mode releases model-written text)")
        if self.catalog_source == "demo":
            problems.append("CATALOG_PATH (the demo catalog is generated, not your lakehouse)")
        return problems


def _single_model_completion(provider: str):
    """One model for every role, from any provider model_providers.py knows other than Bedrock. AGENT_MODEL
    is a model id for MODEL_PROVIDER; written as `provider:model_id` it names its provider itself."""
    from model_providers import lazy_completion, spec_from_setting

    model = os.environ.get("AGENT_MODEL")
    if not model:
        raise RuntimeError("AGENT_BACKEND=llm requires AGENT_MODEL.")
    return lazy_completion(spec_from_setting(model, provider))


def model_completions(config: "RuntimeConfig") -> dict[str, object]:
    """Completion functions by role for the configured model provider. With FALLBACK_MODEL set
    (`provider:model_id`, any provider), each role falls back to that model when its own cannot answer; see
    cost_controls.with_fallback for exactly when. Every call is traced when tracing is configured."""
    from cost_controls import FALLBACKS, with_fallback
    from model_providers import ModelSpec, lazy_completion
    from telemetry import record_fallback, traced_completion

    by_role = _primary_completions(config)
    setting = os.environ.get("FALLBACK_MODEL", "").strip()
    if setting:
        spec = ModelSpec.parse(setting)                   # a malformed name stops start-up, not the first outage
        second = traced_completion(lazy_completion(spec), str(spec), "fallback")
        return {role: with_fallback(traced_completion(first, _model_label(config, role), role), second, FALLBACKS, record_fallback)
                for role, first in by_role.items()}
    return {role: traced_completion(first, _model_label(config, role), role) for role, first in by_role.items()}


def _model_label(config: "RuntimeConfig", role: str) -> str:
    """The model's name for a trace. Never a secret: it is the id from configuration."""
    if config.model_provider == "bedrock":
        from bedrock_models import ModelPortfolio

        try:
            return f"bedrock:{ModelPortfolio.from_env().model_for(role)}"
        except Exception:  # noqa: BLE001 - a label must not stop start-up
            return "bedrock"
    return f"{config.model_provider}:{os.environ.get('AGENT_MODEL', '')}"


def _primary_completions(config: "RuntimeConfig") -> dict[str, object]:
    from model_providers import providers

    if config.model_provider == "bedrock":
        from bedrock_models import ModelPortfolio, portfolio_completions

        # On Bedrock a model setting is a Bedrock model id and nothing else. A provider prefix here would be sent
        # to Bedrock as part of the id and fail on the first request, so it is refused at startup instead.
        for name in ("AGENT_MODEL", "MODEL_ROUTER", "MODEL_SQL", "MODEL_SYNTH", "MODEL_VERIFIER"):
            prefix, colon, _ = os.environ.get(name, "").partition(":")
            if colon and prefix.strip().lower() in providers():
                raise RuntimeError(f"{name} names the '{prefix.strip()}' provider but MODEL_PROVIDER is bedrock, where a model "
                                   "setting is a bare Bedrock model id. Remove the prefix, or set MODEL_PROVIDER to that provider.")

        return portfolio_completions(ModelPortfolio.from_env())
    if config.model_provider in providers():
        single = _single_model_completion(config.model_provider)
        return {role: single for role in ("router", "sql", "synth", "verifier", "judge")}
    raise RuntimeError(f"Unknown MODEL_PROVIDER '{config.model_provider}' (use one of: {', '.join(providers())}).")


def load_catalog(config: RuntimeConfig) -> Catalog:
    if config.catalog_source == "demo":
        return DEFAULT_CATALOG
    from snowflake_backend import load_catalog_file

    return load_catalog_file(config.catalog_source)


def catalog_problems(config: RuntimeConfig, catalog: Catalog) -> list[str]:
    """Catalog checks a production process must pass."""
    problems: list[str] = []
    demo = DEFAULT_CATALOG.tables.keys()
    if len(catalog.tables.keys() & demo) > len(demo) // 2:
        problems.append("a catalog exported from your lakehouse (CATALOG_PATH holds the demo catalog)")
    if config.warehouse_backend == "snowflake":
        database = os.environ.get("SNOWFLAKE_DATABASE", "LAKEHOUSE").upper()
        if catalog.database.upper() != database:
            problems.append(f"SNOWFLAKE_DATABASE to match the catalog's database ({catalog.database})")
    return problems


AGENTS_OWN_MODEL = "the agents' own model (router role)"   # the name /v1/config shows for a checker nobody named


def build_agent_deps(config: RuntimeConfig | None = None) -> AgentDeps:
    config = config or RuntimeConfig.from_env()
    catalog = load_catalog(config)

    match config.agent_backend:
        case "simulated":
            deps = AgentDeps(catalog=catalog)
        case "llm":
            from llm_agents import build_llm_deps

            mode = config.synthesis_mode
            if mode not in ("extractive", "abstractive"):
                raise RuntimeError(f"Unknown SYNTHESIS_MODE '{mode}' (use extractive or abstractive).")
            models = model_completions(config)
            deps = build_llm_deps(
                models["synth"], catalog, synthesis_mode=mode, router_complete=models["router"],
                sql_complete=models["sql"], verifier_complete=models["verifier"],
            )
            if not (os.environ.get("QUESTION_SCOPE_MODEL") or "").strip():
                # Nobody named a checker and nobody said off, and this service has models: the question-scope
                # gate asks one of them. It is the very completion the router uses (the small model on Bedrock,
                # metered and budgeted like every other call), so it needs no settings of its own, and it can
                # only be down when the agents are down too. Measured 2026-12-11: with the check on, every
                # must-refuse case was refused in three repeats on two models and no answerable question was.
                from question_scope import ModelScopeCheck

                deps = replace(deps, scope_verifier=ModelScopeCheck(models["router"], name=AGENTS_OWN_MODEL))
        case other:
            raise RuntimeError(f"Unknown AGENT_BACKEND '{other}' (use simulated or llm).")

    if os.environ.get("BASELINES_PATH"):
        from anomaly import load_baselines

        deps = replace(deps, baselines=load_baselines(os.environ["BASELINES_PATH"]))  # unreadable file: startup fails

    match config.warehouse_backend:
        case "simulated":
            pass
        case "snowflake":
            from snowflake_backend import SnowflakeExecutor, SnowflakeSettings, oauth_connection_factory

            deps = replace(deps, executor=SnowflakeExecutor(oauth_connection_factory(SnowflakeSettings.from_env())))
        case other:
            raise RuntimeError(f"Unknown WAREHOUSE_BACKEND '{other}' (use simulated or snowflake).")

    match config.retriever_backend:
        case "keyword":
            pass
        case "vector":
            from retrieval import HashingEmbedder, VectorIndex, VectorRetriever, load_corpus

            index = VectorIndex(HashingEmbedder())
            index.add(load_corpus(config.corpus_path) if config.corpus_path else list(KNOWLEDGE_BASE))
            deps = replace(deps, retriever=VectorRetriever(index))
        case "hybrid":
            from retrieval import BM25Index, HashingEmbedder, HybridRetriever, VectorIndex, load_corpus

            corpus = load_corpus(config.corpus_path) if config.corpus_path else list(KNOWLEDGE_BASE)
            dense, sparse = VectorIndex(HashingEmbedder()), BM25Index()
            dense.add(corpus)
            sparse.add(corpus)
            deps = replace(deps, retriever=HybridRetriever(dense, sparse))
        case "snowflake":
            from retrieval import SnowflakeVectorRetriever
            from snowflake_backend import service_connection

            table = os.environ.get("PASSAGES_TABLE")
            if not table or not os.environ.get("SNOWFLAKE_CONNECTION_NAME"):
                raise RuntimeError("RETRIEVER_BACKEND=snowflake requires PASSAGES_TABLE and SNOWFLAKE_CONNECTION_NAME.")
            deps = replace(deps, retriever=SnowflakeVectorRetriever(service_connection, table))
        case other:
            raise RuntimeError(f"Unknown RETRIEVER_BACKEND '{other}' (use keyword, vector, hybrid or snowflake).")
    return deps
