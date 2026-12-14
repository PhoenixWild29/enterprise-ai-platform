"""Bedrock Converse adapter, model portfolio and budgets, against a stubbed boto3 client."""
import boto3
import pytest
from botocore.stub import Stubber

from bedrock_models import (
    BudgetExceeded, ModelPortfolio, ModelPrice, UsageMeter, bedrock_completion, load_prices, portfolio_completions, request_budget,
)
from llm_agents import LLMRouter
from schemas import Route

MODEL = "us.example.model-v1:0"


def _client():
    return boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y")


def _reply(text, tokens_in=120, tokens_out=30):
    return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}}, "stopReason": "end_turn",
            "usage": {"inputTokens": tokens_in, "outputTokens": tokens_out, "totalTokens": tokens_in + tokens_out},
            "metrics": {"latencyMs": 10}}


def _expect(prompt, model=MODEL):
    return {"modelId": model, "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": 1024, "temperature": 0}}


def test_converse_request_shape_metering_and_cost():
    client, meter = _client(), UsageMeter({MODEL: ModelPrice(input_per_mtok=3.0, output_per_mtok=15.0)})
    with Stubber(client) as stub:
        stub.add_response("converse", _reply("sql"), _expect("classify this"))
        complete = bedrock_completion(MODEL, role="router", client=client, meter=meter)
        with request_budget(10_000) as budget:
            assert complete("classify this") == "sql"
        stub.assert_no_pending_responses()
    assert budget.summary() == {"model_calls": 1, "input_tokens": 120, "output_tokens": 30, "total_tokens": 150,
                                "estimated_cost_usd": round((120 * 3 + 30 * 15) / 1e6, 6), "budget_tokens": 10_000}
    assert meter.report() == [{"role": "router", "model_id": MODEL, "priced": True, "calls": 1, "input_tokens": 120,
                               "output_tokens": 30, "cost_usd": round((120 * 3 + 30 * 15) / 1e6, 6)}]


def test_unpriced_model_reports_tokens_but_no_invented_cost():
    client, meter = _client(), UsageMeter({})
    with Stubber(client) as stub:
        stub.add_response("converse", _reply("ok"), _expect("p"))
        with request_budget() as budget:
            bedrock_completion(MODEL, client=client, meter=meter)("p")
    assert budget.summary()["estimated_cost_usd"] is None and budget.total_tokens == 150


def test_budget_stops_further_model_calls_and_agents_fail_closed():
    client, meter = _client(), UsageMeter({})
    with Stubber(client) as stub:
        stub.add_response("converse", _reply("rag", tokens_in=900, tokens_out=200), _expect("first"))
        complete = bedrock_completion(MODEL, client=client, meter=meter)
        with request_budget(1_000):
            complete("first")
            with pytest.raises(BudgetExceeded):
                complete("second")  # no request is sent: the stub has no second response queued
            assert LLMRouter(complete)("where is the pump manual?") is Route.REFUSE
        stub.assert_no_pending_responses()


def test_portfolio_routes_roles_to_models(monkeypatch):
    for name in ("AGENT_MODEL", "MODEL_ROUTER", "MODEL_SQL", "MODEL_SYNTH", "MODEL_VERIFIER"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="AGENT_MODEL"):
        ModelPortfolio.from_env()
    monkeypatch.setenv("AGENT_MODEL", "strong-model")
    monkeypatch.setenv("MODEL_ROUTER", "cheap-model")
    portfolio = ModelPortfolio.from_env()
    assert portfolio.model_for("router") == "cheap-model" and portfolio.model_for("sql") == "strong-model"

    client, meter = _client(), UsageMeter({})
    with Stubber(client) as stub:
        stub.add_response("converse", _reply("sql"), _expect("route me", "cheap-model"))
        stub.add_response("converse", _reply("SELECT 1"), _expect("write sql", "strong-model"))
        completions = portfolio_completions(portfolio, client=client, meter=meter)
        assert completions["router"]("route me") == "sql" and completions["sql"]("write sql") == "SELECT 1"
    assert [(r["role"], r["model_id"]) for r in meter.report()] == [("router", "cheap-model"), ("sql", "strong-model")]


def test_price_configuration(monkeypatch):
    assert load_prices("") == {}
    assert load_prices('{"m": {"input_per_mtok": 1, "output_per_mtok": 2}}')["m"].cost(1_000_000, 500_000) == 2.0
    with pytest.raises(RuntimeError, match="MODEL_PRICES_JSON"):
        load_prices('{"m": {"input_per_mtok": -1, "output_per_mtok": 2}}')
    with pytest.raises(RuntimeError):
        load_prices("not json")


# -- The Converse contract beyond the happy path (2026-12-14) ------------------------------------------------------
#
# botocore's Stubber checks every request against the AWS service model and every reply against the response
# shape, so these hold the adapter to what Bedrock documents. They do not show that a real model or account
# behaves this way: nothing here has been sent to AWS.

from botocore.exceptions import ClientError  # noqa: E402

from model_providers import Declined, EmptyReply, Truncated  # noqa: E402


def _stopped(reason, text="partial or replaced text"):
    reply = _reply(text)
    reply["stopReason"] = reason
    return reply


@pytest.mark.parametrize("reason, raised", [
    ("guardrail_intervened", Declined),     # the text is the guardrail's message, not the model's answer
    ("content_filtered", Declined),
    ("max_tokens", Truncated),              # half a query can be a valid query with conditions missing
    ("model_context_window_exceeded", Truncated),
    ("malformed_model_output", EmptyReply),
    ("malformed_tool_use", EmptyReply),
    ("tool_use", EmptyReply),               # no tools are offered, so this is not an answer either
    ("a_reason_added_next_year", EmptyReply),
])
def test_a_reply_that_is_not_the_models_whole_answer_is_never_returned_as_one(reason, raised):
    client, meter = _client(), UsageMeter({})
    with Stubber(client) as stub:
        stub.add_response("converse", _stopped(reason), _expect("q"))
        with pytest.raises(raised):
            bedrock_completion(MODEL, client=client, meter=meter)("q")
    assert meter.report()[0]["input_tokens"] == 120       # the call was made and is metered all the same


def test_an_empty_reply_and_a_reply_with_no_text_blocks_are_errors():
    client = _client()
    empty = _reply("")
    thinking_only = _reply("x")
    thinking_only["output"]["message"]["content"] = [{"reasoningContent": {"reasoningText": {"text": "hmm"}}}]
    with Stubber(client) as stub:
        stub.add_response("converse", empty, _expect("q"))
        stub.add_response("converse", thinking_only, _expect("q"))
        complete = bedrock_completion(MODEL, client=client, meter=UsageMeter({}))
        for _ in range(2):
            with pytest.raises(EmptyReply):
                complete("q")


def test_text_is_taken_from_text_blocks_only_and_ordinary_stops_pass():
    client = _client()
    mixed = _reply("x")
    mixed["output"]["message"]["content"] = [{"reasoningContent": {"reasoningText": {"text": "SECRET PLAN"}}}, {"text": "SELECT 1"}]
    with Stubber(client) as stub:
        stub.add_response("converse", mixed, _expect("q"))
        stub.add_response("converse", _stopped("stop_sequence", "ok then"), _expect("q"))
        complete = bedrock_completion(MODEL, client=client, meter=UsageMeter({}))
        assert complete("q") == "SELECT 1" and complete("q") == "ok then"


@pytest.mark.parametrize("code, status", [
    ("ThrottlingException", 429), ("AccessDeniedException", 403), ("ValidationException", 400),
    ("ModelNotReadyException", 429), ("ModelTimeoutException", 408), ("ServiceUnavailableException", 503),
    ("ResourceNotFoundException", 404), ("ModelErrorException", 424), ("InternalServerException", 500),
])
def test_a_service_error_becomes_a_refusal_that_tells_the_caller_nothing_about_aws(code, status):
    """Each error Converse documents, through the whole graph: the caller is refused and sees no AWS detail.
    Run twice: once with every agent on Bedrock (the router fails first), once with a scripted router so the
    failure lands in the SQL writer."""
    from graph import build_graph, run_query
    from llm_agents import build_llm_deps
    from quality_eval import context_for

    client = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="y",
                          config=__import__("botocore.config", fromlist=["Config"]).Config(retries={"max_attempts": 1}))
    with Stubber(client) as stub:
        for _ in range(6):
            stub.add_client_error("converse", service_error_code=code, http_status_code=status,
                                  service_message=f"arn:aws:bedrock:us-east-1:123456789012:inference-profile/{MODEL} is not available")
        complete = bedrock_completion(MODEL, client=client, meter=UsageMeter({}))
        with pytest.raises(ClientError):
            complete("q")                                   # the adapter itself does not swallow it
        question = "Show the 10 most recent readings from well pad 001 in the last 7 days."
        outcomes = [run_query(question, context_for("dana"), build_graph(build_llm_deps(complete))),
                    run_query(question, context_for("dana"), build_graph(build_llm_deps(complete, router_complete=lambda _: 'sql')))]
    for outcome in outcomes:
        released = " ".join(str(outcome.get(key)) for key in ("final_response", "refusal_reason", "citations"))
        assert outcome["gate_status"].value == "REFUSED"
        assert "123456789012" not in released and "arn:aws" not in released and code not in released
    assert outcomes[0]["route"] is Route.REFUSE and outcomes[1]["route"] is Route.TEXT_TO_SQL   # the second fails in the SQL writer


def test_the_adapters_own_request_is_validated_against_the_service_model():
    """botocore validates every request against the Converse model before sending, so a misspelt field in the
    adapter fails here and not in AWS. Shown by letting the adapter send a value of the wrong type."""
    from botocore.exceptions import ParamValidationError

    client = _client()
    with Stubber(client) as stub:
        stub.add_response("converse", _reply("unused"))        # queued, never reached: validation fails first
        with pytest.raises(ParamValidationError):
            bedrock_completion(MODEL, client=client, meter=UsageMeter({}), max_output_tokens="many")("q")
