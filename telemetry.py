"""telemetry.py - Export the workflow's audit trail as OpenTelemetry spans.

Every gate and tool call already records an AuditEvent. This turns one run
into a trace: a root span for the request and a child span per event, with
the gate status, refusal reason and token usage as attributes. With the
OTLP exporter pointed at the AWS Distro for OpenTelemetry collector, the
traces land in Amazon CloudWatch next to AgentCore's own spans.

  OTEL_EXPORTER_OTLP_ENDPOINT   collector endpoint; when unset, nothing is exported
  OTEL_SERVICE_NAME             defaults to enterprise-ai-platform

Span attributes carry decisions, counts, table names, role names and job
identifiers (service account, DAG, run). They never carry a person's
identity, query text, SQL, gate messages, results or passage text: a gate
message can quote what a caller or a model wrote, so only the name of the
gate that refused is exported.
"""

import os
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Status, StatusCode

from schemas import AuditEvent, GateStatus

_SAFE_DETAIL_KEYS = frozenset({
    "auth_path", "snowflake_role", "service_account_id", "airflow_dag_id", "airflow_dag_run_id", "route",
    "passage_count", "avg_confidence", "tables", "sensor_tables", "limit", "citations_checked", "rls_applied",
    "security_violation", "ticket", "retrieved", "dropped_by_entitlement", "readings_scanned", "readings_fetched", "machines_with_baseline", "baseline_alarms", "tool", "call_id",
})


def build_tracer_provider(exporter: SpanExporter | None = None) -> TracerProvider | None:
    """Provider that exports to `exporter`, or to OTLP when an endpoint is configured."""
    if exporter is None:
        if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            return None
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "enterprise-ai-platform")}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


def _attributes(event: AuditEvent) -> dict[str, Any]:
    attrs: dict[str, Any] = {"platform.node": event.node, "platform.event_type": event.event_type}
    if event.status is not None:
        attrs["platform.gate_status"] = event.status.value
    if event.status is GateStatus.REFUSED and event.event_type in ("gate", "security"):
        attrs["platform.refused_by"] = event.node  # the gate's name only; its message can quote caller or model text
    for key, value in event.detail.items():
        if key in _SAFE_DETAIL_KEYS and isinstance(value, (str, int, float, bool)):
            attrs[f"platform.{key}"] = value
        elif key in _SAFE_DETAIL_KEYS and isinstance(value, list):
            attrs[f"platform.{key}"] = [str(v) for v in value]
    return attrs


_DEFAULT_PROVIDER: TracerProvider | None = None
_DEFAULT_BUILT = False


def default_provider() -> TracerProvider | None:
    """The process-wide provider, built once from the environment."""
    global _DEFAULT_PROVIDER, _DEFAULT_BUILT
    if not _DEFAULT_BUILT:
        try:
            _DEFAULT_PROVIDER = build_tracer_provider()
        except Exception:  # noqa: BLE001 - telemetry cannot stop the service
            _DEFAULT_PROVIDER = None
        _DEFAULT_BUILT = True
    return _DEFAULT_PROVIDER


def export_run(outcome: dict[str, Any], provider: TracerProvider | None, usage: dict[str, Any] | None = None,
               team: str | None = None, duration_ms: float | None = None) -> str | None:
    """Emit one trace for a finished run. Returns the trace id, or None when
    export is not configured. Never raises: telemetry cannot fail a request."""
    if provider is None:
        return None
    try:
        tracer = provider.get_tracer("enterprise_ai_platform")
        status = outcome.get("gate_status")
        status_value = status.value if isinstance(status, GateStatus) else str(status)
        route = outcome.get("route")
        with tracer.start_as_current_span("platform.request") as root:
            root.set_attribute("platform.gate_status", status_value)
            root.set_attribute("platform.route", getattr(route, "value", str(route)))
            root.set_attribute("platform.trace_ref", str(outcome.get("trace_id", "")))
            if team:
                root.set_attribute("platform.team", team)             # a warehouse role, never a person
            if duration_ms is not None:
                # These spans are written after the run, so their own timing means nothing: the measured time is here.
                root.set_attribute("platform.duration_ms", round(float(duration_ms), 1))
            for key, value in (usage or outcome.get("usage") or {}).items():
                if isinstance(value, (int, float)):
                    root.set_attribute(f"gen_ai.usage.{key}", value)
            if status_value != GateStatus.PASSED.value:
                root.set_status(Status(StatusCode.ERROR, status_value))
            for event in outcome.get("audit_telemetry", []):
                with tracer.start_as_current_span(f"{event.event_type}.{event.node}") as span:
                    span.set_attributes(_attributes(event))
                    if event.status is GateStatus.REFUSED:
                        span.set_status(Status(StatusCode.ERROR, "REFUSED"))
            return format(root.get_span_context().trace_id, "032x")
    except Exception:  # noqa: BLE001
        return None


# -- Live spans: these wrap the work as it happens, so their duration is the real latency --------------------------

def traced_completion(complete, model: str, role: str, provider_fn=None):
    """`complete`, with one span per model call: which model, for which agent role, how long, how many tokens
    (where the request is metered) and how it ended. The prompt and the reply are never attached.

    Token counts are the change in the request's budget across the call. If two model calls of one request ran
    at the same moment each span would include the other's tokens; the request total is the reliable number."""
    def traced(prompt: str) -> str:
        cm = span = budget = before = None
        try:                              # setting a span up must never fail the call it describes
            provider = (provider_fn or default_provider)()
            if provider is not None:
                from bedrock_models import current_budget

                budget = current_budget()
                before = (budget.input_tokens, budget.output_tokens) if budget else None
                # OpenTelemetry would attach an exception's message and stack to the span by default. A provider's
                # error can quote the prompt, so that is switched off and only the kind of error is recorded.
                cm = provider.get_tracer("enterprise_ai_platform").start_as_current_span(
                    "gen_ai.chat", record_exception=False, set_status_on_exception=False)
                span = cm.__enter__()
                span.set_attribute("gen_ai.operation.name", "chat")
                span.set_attribute("gen_ai.request.model", model)
                span.set_attribute("platform.agent_role", role)
        except Exception:  # noqa: BLE001
            cm = span = None
        if span is None:
            return complete(prompt)
        failed: str | None = None
        try:
            return complete(prompt)
        except Exception as err:
            failed = _kind(err)
            raise
        finally:
            try:
                if failed:
                    span.set_attribute("error.type", failed)
                    span.set_status(Status(StatusCode.ERROR, failed))
                if budget and before is not None:
                    span.set_attribute("gen_ai.usage.input_tokens", budget.input_tokens - before[0])
                    span.set_attribute("gen_ai.usage.output_tokens", budget.output_tokens - before[1])
                cm.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
    return traced


def _kind(err: BaseException) -> str:
    """An error's class name, if it looks like one. A class can be created with any name, so anything that is
    not a plain identifier is not exported."""
    name = type(err).__name__
    return name if name.isidentifier() and len(name) <= 64 else "Error"


def record_fallback(kind: str) -> None:
    """Mark the span that is open (the model call's own, see runtime.model_completions): the primary model failed
    with `kind` and the fallback model is being tried."""
    try:
        span = trace.get_current_span()
        span.set_attribute("platform.model_fallback", True)
        span.add_event("platform.model_fallback", {"error.type": kind if kind.isidentifier() else "Error"})
    except Exception:  # noqa: BLE001 - telemetry cannot fail a request
        pass


class tool_span:
    """One live span around an MCP tool call. Attributes: the tool, the partner (an organisation, not a person),
    how it ended and how many rows it returned. Never the request text or the caller's identity."""

    def __init__(self, tool: str, partner: str | None, provider: TracerProvider | None) -> None:
        self._tool, self._partner, self._provider, self._cm, self.span = tool, partner, provider, None, None

    def __enter__(self) -> "tool_span":
        if self._provider is not None:
            try:
                self._cm = self._provider.get_tracer("enterprise_ai_platform").start_as_current_span(
                    "mcp.tool", record_exception=False, set_status_on_exception=False)
                self.span = self._cm.__enter__()
                self.span.set_attribute("platform.tool", self._tool)
                self.span.set_attribute("platform.partner", self._partner or "internal")
            except Exception:  # noqa: BLE001
                self._cm = self.span = None
        return self

    def finish(self, outcome: str, rows: int, audit: list[AuditEvent]) -> None:
        if self.span is None:
            return
        try:
            self.span.set_attribute("platform.outcome", outcome)
            self.span.set_attribute("platform.rows", rows)
            if outcome != "ok":
                self.span.set_status(Status(StatusCode.ERROR, outcome))
            tracer = self._provider.get_tracer("enterprise_ai_platform")
            for event in audit:
                with tracer.start_as_current_span(f"{event.event_type}.{event.node}") as child:
                    child.set_attributes(_attributes(event))
                    if event.status is GateStatus.REFUSED:
                        child.set_status(Status(StatusCode.ERROR, "REFUSED"))
        except Exception:  # noqa: BLE001
            pass

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._cm is not None:
            try:
                if exc_type is not None and self.span is not None:
                    self.span.set_attribute("platform.outcome", "error")
                    self.span.set_attribute("error.type", _kind(exc))
                    self.span.set_status(Status(StatusCode.ERROR, _kind(exc)))
                self._cm.__exit__(None, None, None)       # the exception is recorded by kind above, not by message
            except Exception:  # noqa: BLE001
                pass
        return False
