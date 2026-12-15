"""lambda_tools.py - Tools that need no caller identity, as an AWS Lambda function behind AgentCore Gateway.

A gateway calls a Lambda target with its own IAM role. The tool's arguments arrive as the event, and the tool's
name arrives in the client context as `<target name>___<tool name>`. The caller's token is not part of that.
(The gateway API has settings for passing chosen request headers to a target; none is configured in
infra/terraform/lambda.tf, and whether they apply to Lambda targets has not been checked.) A tool here therefore
does not run as the caller, and so must not be trusted with anything the caller's role decides.

That is the rule for what goes where:
  * governed data (find_tables, search_manuals, run_sql) stays on the MCP server (mcp_server.py), which checks
    the caller's token on every call
  * a tool goes here only if its whole input is in its arguments and its output depends on nothing else

Two tools meet that:
  score_readings   flags unusual readings among the numbers the caller sends (median and MAD, anomaly.py)
  tool_contract    the names and contract version of the platform's tools

NOT RUN ON AWS. The event and context shapes follow the AgentCore Gateway developer guide ("AWS Lambda function
targets"), read 2026-12-15. tests/test_lambda_tools.py calls the handler the way that page describes.
"""

import json
import math
from typing import Any

from anomaly import MIN_READINGS, ROBUST_Z_THRESHOLD, robust_z_anomalies

CONTRACT_VERSION = "2026-12-15"
MAX_READINGS = 5000
MAX_TEXT = 128
MAX_MAGNITUDE = 1e15        # far beyond any sensor, and small enough that the arithmetic cannot overflow

# What the gateway is told these tools are (infra/terraform/lambda.tf repeats it; a test holds the two together).
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "score_readings",
        "description": ("Flag unusual readings among the numbers you send, per sensor, by modified z-score (median and MAD). "
                        f"Needs at least {MIN_READINGS} readings per sensor. Reads no stored data."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "readings": {"type": "array", "description": f"Up to {MAX_READINGS} readings.", "items": {
                    "type": "object",
                    "properties": {"sensor_id": {"type": "string"}, "value": {"type": "number"}, "reading_ts": {"type": "string"}},
                    "required": ["sensor_id", "value"]}},
                "threshold": {"type": "number", "description": f"Modified z-score cut-off, default {ROBUST_Z_THRESHOLD}."},
            },
            "required": ["readings"],
        },
    },
    {
        "name": "tool_contract",
        "description": "The contract version and the names of the platform's tools.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
]
TOOL_NAMES = tuple(tool["name"] for tool in TOOL_SCHEMAS)


class BadRequest(ValueError):
    """The arguments are not what the tool's schema allows. The message is safe to return: it never echoes a value."""


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise BadRequest(f"'{name}' must be text of 1 to {MAX_TEXT} characters.")
    return value


def _number(value: Any, name: str, low: float, high: float) -> float:
    """A real number in [low, high]. Not a bool, not NaN or infinity, not an integer too large to be a float."""
    try:
        ok = not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value) and low <= value <= high
    except OverflowError:
        ok = False
    if not ok:
        raise BadRequest(f"'{name}' must be a number between {low:g} and {high:g}.")
    return float(value)


def score_readings(arguments: dict[str, Any]) -> dict[str, Any]:
    if set(arguments) - {"readings", "threshold"}:
        raise BadRequest("Only 'readings' and 'threshold' are accepted.")
    readings = arguments.get("readings")
    if not isinstance(readings, list) or not readings:
        raise BadRequest("'readings' must be a non-empty list.")
    if len(readings) > MAX_READINGS:
        raise BadRequest(f"At most {MAX_READINGS} readings per call.")
    threshold = _number(arguments.get("threshold", ROBUST_Z_THRESHOLD), "threshold", 0.1, 100)
    rows = []
    for reading in readings:
        if not isinstance(reading, dict) or set(reading) - {"sensor_id", "value", "reading_ts"}:
            raise BadRequest("Each reading is an object with 'sensor_id', 'value' and optionally 'reading_ts'.")
        row = {"SENSOR_ID": _text(reading.get("sensor_id"), "sensor_id"),
               "VALUE": _number(reading.get("value"), "value", -MAX_MAGNITUDE, MAX_MAGNITUDE)}
        if reading.get("reading_ts") is not None:
            row["READING_TS"] = _text(reading["reading_ts"], "reading_ts")
        rows.append(row)
    return robust_z_anomalies(rows, threshold=threshold)


def tool_contract(arguments: dict[str, Any]) -> dict[str, Any]:
    if arguments:
        raise BadRequest("This tool takes no arguments.")
    return {"contract_version": CONTRACT_VERSION, "tools": list(TOOL_NAMES),
            "governed_tools": ["find_tables", "search_manuals", "run_sql"],
            "note": "Governed tools are served by the MCP server and need the caller's own token."}


TOOLS = {"score_readings": score_readings, "tool_contract": tool_contract}


def tool_name(context: Any) -> str | None:
    """The tool the gateway is calling. The name comes prefixed with the target's name and a run of underscores;
    the tool is the known name the full name ends with, so the prefix and the exact separator do not matter."""
    custom = getattr(getattr(context, "client_context", None), "custom", None) or {}
    full = custom.get("bedrockAgentCoreToolName") if isinstance(custom, dict) else None
    if not isinstance(full, str):
        return None
    matches = [name for name in TOOL_NAMES if full == name or full.endswith("__" + name)]
    return max(matches, key=len) if matches else None


def handler(event: Any, context: Any) -> dict[str, Any]:
    """Never raises: an exception would hand the gateway a stack trace to pass on. Errors say what was wrong with
    the request and nothing about this function."""
    name = tool_name(context)
    if name is None:
        return {"error": "Unknown tool."}
    if not isinstance(event, dict):
        return {"error": "The arguments must be an object."}
    try:
        reply = TOOLS[name](event)
        json.dumps(reply, allow_nan=False)      # a reply Lambda cannot turn into valid JSON is a failure, found here
        return reply
    except BadRequest as err:
        return {"error": str(err)}
    except Exception:  # noqa: BLE001
        return {"error": "The tool failed."}
