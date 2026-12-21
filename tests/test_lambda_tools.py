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
    {"readings": [{"sensor_id": "   ", "value": 1}]}, {"readings": [{"sensor_id": "p", "value": 1, "reading_ts": 20261201}]},
    {"readings": [{"sensor_id": "p", "value": 1, "reading_ts": "DROP" * 40}]}, {"readings": [{"sensor_id": "p", "value": 10**400}]},
    {"readings": [{"sensor_id": "p", "value": 1e16}]}, {"readings": [{"sensor_id": "p", "value": -1e300}]},
    {"readings": [{"sensor_id": "p", "value": 1}], "threshold": 101}, {"readings": [{"sensor_id": "p", "value": 1}], "threshold": float("inf")},
    {"readings": [{"sensor_id": "p", "value": 1}], "threshold": True}, {"readings": [{"sensor_id": "p", "value": 1}], "threshold": 10**400},
    {"readings": [{"sensor_id": "DROP SCADA", "value": "DROP SCADA"}]},
])
def test_anything_outside_the_schema_is_refused_without_echoing_it(event):
    out = handler(event, ctx("t___score_readings"))
    assert set(out) == {"error"} and "DROP" not in out["error"] and "SCADA" not in out["error"] and "Traceback" not in out["error"]


def test_an_unknown_or_missing_tool_name_and_a_crash_are_plain_errors(monkeypatch):
    for context in (ctx("t___run_sql"), ctx("t___score_readings_v2"), ctx("xscore_readings"), ctx("t_score_readings"), ctx(""), ctx(None), types.SimpleNamespace(), None,
                    types.SimpleNamespace(client_context=types.SimpleNamespace(custom=None))):
        assert handler({"readings": steady("p")}, context) == {"error": "Unknown tool."}
    def broken(arguments):
        raise RuntimeError("stack detail that must not be returned")

    monkeypatch.setitem(lambda_tools.TOOLS, "score_readings", broken)
    assert handler({"readings": steady("p")}, ctx("t___score_readings")) == {"error": "The tool failed."}
    monkeypatch.setitem(lambda_tools.TOOLS, "score_readings", lambda arguments: {"robust_z": float("inf")})
    assert handler({"readings": steady("p")}, ctx("t___score_readings")) == {"error": "The tool failed."}      # not valid JSON


def test_the_threshold_is_used_and_numbers_at_the_edge_of_arithmetic_are_never_called_normal():
    readings = steady("p1") + [{"sensor_id": "p1", "value": 50.6}]
    strict = handler({"readings": readings, "threshold": 2}, ctx("t___score_readings"))
    loose = handler({"readings": readings, "threshold": 50}, ctx("t___score_readings"))
    assert strict["anomalies"] and not loose["anomalies"] and strict["threshold"] == 2.0
    from anomaly import robust_z_anomalies
    # Inside the detector itself: values whose spread overflows are reported as not assessed.
    huge = [{"SENSOR_ID": "h", "VALUE": v} for v in [1.7e308] * 6 + [1.6e308] * 4]
    tiny = [{"SENSOR_ID": "t", "VALUE": v} for v in [0.0] * 5 + [5e-324] * 5 + [1e308]]
    for rows, sensor in ((huge, "h"), (tiny, "t")):
        out = robust_z_anomalies(rows)
        json.dumps(out, allow_nan=False)
        assert out["sensors_not_assessed"] == [sensor] and out["anomalies"] == []


def test_the_contract_tool_names_the_tools_and_takes_no_arguments():
    out = handler({}, ctx("t___tool_contract"))
    assert out["contract_version"] == lambda_tools.CONTRACT_VERSION and out["tools"] == ["score_readings", "tool_contract"]
    assert handler({"x": 1}, ctx("t___tool_contract")) == {"error": "This tool takes no arguments."}


def test_the_tools_open_no_file_read_no_environment_and_make_no_connection(monkeypatch):
    """The reason these tools may sit behind a gateway that does not run them as the caller. Checked two ways: by
    running them with files, the environment and sockets booby-trapped, and by what the two packaged files import.
    (anomaly.py also holds baseline load and save functions that do read files; the tools never call them.)"""
    import ast
    import builtins
    import os
    import socket

    def trap(*a, **k):
        raise AssertionError("the tool reached outside its arguments")

    class NoEnviron(dict):
        __getitem__ = get = __contains__ = trap

    monkeypatch.setattr(builtins, "open", trap)
    monkeypatch.setattr(socket, "socket", trap)
    monkeypatch.setattr(os, "environ", NoEnviron())
    monkeypatch.setattr(os, "getenv", trap)
    assert handler({"readings": steady("p1") + [{"sensor_id": "p1", "value": 90.0}]}, ctx("t___score_readings"))["anomalies"]
    assert handler({}, ctx("t___tool_contract"))["tools"]
    monkeypatch.undo()

    imported, dynamic = set(), []
    for module in ("lambda_tools.py", "anomaly.py"):
        for node in ast.walk(ast.parse((TF.parents[1] / module).read_text())):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") in {"__import__", "eval", "exec"}:
                dynamic.append(module)
    assert imported <= {"math", "typing", "anomaly", "json", "numbers", "statistics", "collections", "dataclasses", "datetime", "decimal", "pathlib"}, imported
    assert not dynamic


def test_the_terraform_tells_the_gateway_about_exactly_these_tools_and_packages_exactly_these_files():
    text = (TF / "lambda.tf").read_text()
    declared = re.findall(r'inline_payload\s*\{\s*name\s*=\s*"([a-z_]+)"', text)
    assert declared == list(lambda_tools.TOOL_NAMES)
    assert sorted(re.findall(r'filename\s*=\s*"([a-z_]+\.py)"', text)) == ["anomaly.py", "lambda_tools.py"]
    assert len(re.findall(r"\n  source \{", text)) == 2, "exactly two files go into the function"
    assert re.search(r'handler\s*=\s*"lambda_tools\.handler"', text)
    for name, schema in ((t["name"], t["inputSchema"]) for t in lambda_tools.TOOL_SCHEMAS):
        block = text[text.index(f'name        = "{name}"'):]
        for prop, spec in schema["properties"].items():
            found = re.search(rf'property\s*\{{\s*name\s*=\s*"{prop}"\s*type\s*=\s*"([a-z]+)"(.*?)\n              \}}', block, re.S)
            assert found and found.group(1) == spec["type"], (name, prop)
            assert ("required    = true" in found.group(2)) == (prop in schema["required"]), (name, prop)
            for item, item_spec in spec.get("items", {}).get("properties", {}).items():
                inner = re.search(rf'name\s*=\s*"{item}"\s*type\s*=\s*"([a-z]+)"(\s*required\s*=\s*true)?', found.group(2))
                assert inner and inner.group(1) == item_spec["type"] and bool(inner.group(2)) == (item in spec["items"]["required"]), (prop, item)


def test_the_services_can_only_be_scaled_out_with_the_stores_they_must_share():
    """One task by default. More than one would double every limit unless what the tasks must agree on is shared,
    so the Terraform allows it only then, tells each service its count (they check again when they start), and
    opens the way to those stores. Read from the text: no Terraform run has evaluated these rules above one task."""
    variables = (TF / "variables.tf").read_text()
    blocks = {}
    for name in ("api_desired_count", "mcp_desired_count"):
        block = variables[variables.index(f'variable "{name}"'):]
        blocks[name] = block = block[:block.index("\n}\n")]
        assert "validation" in block and re.search(r"default\s*=\s*1\b", block), name
        assert f"var.{name} == 1 ||" in block and f"var.{name} <= 10" in block, name
        assert 'var.state_store != "memory"' in block, name
    assert 'var.checkpoint_backend == "postgres"' in blocks["api_desired_count"]
    assert 'required_version = ">= 1.9"' in (TF / "versions.tf").read_text(), "these rules refer to other variables"
    ecs = (TF / "ecs.tf").read_text()
    assert "aws_appautoscaling" not in ecs
    assert re.findall(r"^\s*desired_count\s*=\s*(\S+)", ecs, re.M) == ["var.api_desired_count", "var.mcp_desired_count"]
    assert re.findall(r"deployment_maximum_percent\s*=\s*(.+)", ecs) == [
        "var.api_desired_count == 1 ? 100 : 200", "var.mcp_desired_count == 1 ? 100 : 200"], "with one task, never two at once"
    assert "API_REPLICAS            = tostring(var.api_desired_count)" in ecs and "MCP_REPLICAS     = tostring(var.mcp_desired_count)" in ecs
    assert 'resource "aws_vpc_security_group_egress_rule" "tasks_stores"' in ecs and 'variable "store_egress"' in variables
    assert 'contains(keys(var.service_secret_arns), "ENTRA_CLIENT_SECRET")' in ecs
    # The API gets every secret; the MCP server is not given the credential of the database that holds withheld answers.
    assert ecs.count("secrets                = local.service_secrets") == 1 and ecs.count("secrets                = local.mcp_secrets") == 1
    assert 'if name != "CHECKPOINT_DSN"' in ecs
    assert "MCP_PARTNERS_FILE" in (TF / "main.tf").read_text(), "the AgentCore runtime must know the partners too"
    assert len(re.findall(r"readonlyRootFilesystem\s*=\s*true", ecs)) == 2 and len(re.findall(r'user\s*=\s*"10001"', ecs)) == 2
