"""The Lambda tools, called the way the AgentCore Gateway guide says a gateway calls a Lambda target: arguments as
the event, the tool name in the client context with the target's name in front. Simulated: never run on AWS."""
import json
import re
import types
from pathlib import Path

import pytest

import lambda_tools
from lambda_tools import MAX_READINGS, handler

TF = Path(__file__).resolve().parents[1] / "infra" / "terraform"


def ctx(full_name):
    return types.SimpleNamespace(client_context=types.SimpleNamespace(custom={"bedrockAgentCoreToolName": full_name, "bedrockAgentCoreGatewayId": "gw-1"}))


def steady(sensor, n=12, value=50.0):
    return [{"sensor_id": sensor, "value": value + (i % 3) * 0.1, "reading_ts": f"2026-12-01T00:{i:02d}:00Z"} for i in range(n)]


@pytest.mark.parametrize("full", ["platform-tools___score_readings", "platform-tools__score_readings", "score_readings", "a___b___score_readings"])
def test_the_tool_is_found_whatever_the_target_is_called(full):
    out = handler({"readings": steady("p1") + [{"sensor_id": "p1", "value": 90.0}]}, ctx(full))
    assert [a["sensor"] for a in out["anomalies"]] == ["p1"] and out["anomalies"][0]["value"] == 90.0 and out["readings_scanned"] == 13


def test_scoring_matches_the_platforms_own_detector_and_reports_what_it_could_not_assess():
    from anomaly import robust_z_anomalies

    readings = steady("p1") + [{"sensor_id": "p1", "value": 90.0}] + steady("p2", n=3) + steady("flat", value=1.0)[:0] + [
        {"sensor_id": "flat", "value": 7} for _ in range(10)]
    out = handler({"readings": readings, "threshold": 3.5}, ctx("t___score_readings"))
    rows = [{"SENSOR_ID": r["sensor_id"], "VALUE": float(r["value"])} | ({"READING_TS": r["reading_ts"]} if "reading_ts" in r else {}) for r in readings]
    assert out == robust_z_anomalies(rows, threshold=3.5)
    assert sorted(out["sensors_not_assessed"]) == ["flat", "p2"]          # too few readings, or no spread: never "normal"
    json.dumps(out)                                                        # a Lambda reply must be JSON


@pytest.mark.parametrize("event", [
    {}, {"readings": []}, {"readings": "p1"}, {"readings": [1, 2]}, {"readings": [{"sensor_id": "p", "value": "9"}]},
    {"readings": [{"sensor_id": "p", "value": float("nan")}]}, {"readings": [{"sensor_id": "p", "value": float("inf")}]},
    {"readings": [{"sensor_id": "p", "value": True}]}, {"readings": [{"sensor_id": "", "value": 1}]},
    {"readings": [{"sensor_id": "p" * 129, "value": 1}]}, {"readings": [{"sensor_id": "p", "value": 1, "sql": "DROP TABLE x"}]},
    {"readings": [{"sensor_id": "p", "value": 1}], "threshold": 0}, {"readings": [{"sensor_id": "p", "value": 1}], "threshold": "3"},
    {"readings": [{"sensor_id": "p", "value": 1}], "table": "SCADA.TELEMETRY_001"},
    {"readings": [{"sensor_id": "p", "value": 1}] * (MAX_READINGS + 1)}, [1], "text", None,
])
def test_anything_outside_the_schema_is_refused_without_echoing_it(event):
    out = handler(event, ctx("t___score_readings"))
    assert set(out) == {"error"} and "DROP" not in out["error"] and "SCADA" not in out["error"] and "Traceback" not in out["error"]


def test_an_unknown_or_missing_tool_name_and_a_crash_are_plain_errors(monkeypatch):
    for context in (ctx("t___run_sql"), ctx("t___score_readings_v2"), ctx(""), ctx(None), types.SimpleNamespace(), None,
                    types.SimpleNamespace(client_context=types.SimpleNamespace(custom=None))):
        assert handler({"readings": steady("p")}, context) == {"error": "Unknown tool."}
    monkeypatch.setitem(lambda_tools.TOOLS, "score_readings", lambda arguments: 1 / 0)
    assert handler({"readings": steady("p")}, ctx("t___score_readings")) == {"error": "The tool failed."}


def test_the_contract_tool_names_the_tools_and_takes_no_arguments():
    out = handler({}, ctx("t___tool_contract"))
    assert out["contract_version"] == lambda_tools.CONTRACT_VERSION and out["tools"] == ["score_readings", "tool_contract"]
    assert handler({"x": 1}, ctx("t___tool_contract")) == {"error": "This tool takes no arguments."}


def test_the_function_can_touch_nothing_but_its_arguments():
    """The reason these tools may sit behind a gateway without the caller's token: the module imports no data
    access, identity, model or network code."""
    import ast

    imported = set()
    for module in ("lambda_tools.py", "anomaly.py"):
        for node in ast.walk(ast.parse((TF.parents[1] / module).read_text())):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
    assert imported <= {"math", "typing", "anomaly", "json", "numbers", "statistics", "collections", "dataclasses", "datetime", "decimal", "pathlib"}, imported


def test_the_terraform_tells_the_gateway_about_exactly_these_tools_and_packages_exactly_these_files():
    text = (TF / "lambda.tf").read_text()
    declared = re.findall(r'inline_payload\s*\{\s*name\s*=\s*"([a-z_]+)"', text)
    assert declared == list(lambda_tools.TOOL_NAMES)
    assert sorted(re.findall(r'filename\s*=\s*"([a-z_]+\.py)"', text)) == ["anomaly.py", "lambda_tools.py"]
    assert re.search(r'handler\s*=\s*"lambda_tools\.handler"', text)
    for name, schema in ((t["name"], t["inputSchema"]) for t in lambda_tools.TOOL_SCHEMAS):
        block = text[text.index(f'name        = "{name}"'):]
        for prop in schema["properties"]:
            assert re.search(rf'property\s*\{{\s*name\s*=\s*"{prop}"', block), (name, prop)


def test_the_services_that_keep_state_in_memory_cannot_be_scaled_out_by_a_variable():
    """Human-review holds, team budgets and partner allowances live in one process. Until they move to a shared
    store, a second replica would double every limit, so the Terraform refuses a count other than one."""
    variables = (TF / "variables.tf").read_text()
    for name in ("api_desired_count", "mcp_desired_count"):
        block = variables[variables.index(f'variable "{name}"'):]
        block = block[:block.index("\n}\n")]
        assert "validation" in block and f"var.{name} == 1" in block, name
    ecs = (TF / "ecs.tf").read_text()
    assert "aws_appautoscaling" not in ecs
    assert len(re.findall(r"readonlyRootFilesystem\s*=\s*true", ecs)) == 2 and len(re.findall(r'user\s*=\s*"10001"', ecs)) == 2
