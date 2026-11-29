"""The flag_anomalies tool judging a machine against its healthy baseline, with pump speed as one more sensor."""
import copy
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta
from decimal import Decimal

import pytest

import fit_baselines as fb
import telemetry_model as tm
from anomaly import Baseline, ContextModel, baseline_scan, load_baselines, robust_z_anomalies, save_baselines
from auth import IDP, authenticate_user
from graph import AgentDeps
from platform_tools import PlatformTools, RunLedger
from scripted_model import ScriptedModel
from strands_agent import run_strands_query

SQL = ("SELECT t.equipment_id, t.sensor_id, t.reading_ts, t.value, t.quality_flag FROM SCADA.TELEMETRY_001 AS t "
       "WHERE t.reading_ts >= DATEADD(day, -7, CURRENT_TIMESTAMP()) LIMIT 1000")


@pytest.fixture(scope="module")
def baseline():
    return fb.fit_demo_baseline()


@pytest.fixture(scope="module")
def runs():
    return {"healthy": tm.generate(3, fault=None, seed="test-healthy"), "bearing": tm.generate(3, fault="bearing", seed="test-bearing"),
            "cooling": tm.generate(3, fault="cooling", seed="test-cooling")}


def _scan(rows, baseline):
    reports, rest = baseline_scan(rows, {baseline.equipment_id: baseline})
    return (reports[0] if reports else None), rest


def _tools(rows, baseline=None):
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="q", ctx=ctx, trace_id="t")
    deps = AgentDeps(executor=lambda sql, c, cat: [dict(r, _table="SCADA.TELEMETRY_001") for r in rows],
                     baselines={baseline.equipment_id: baseline} if baseline else {})
    tools = PlatformTools(deps, ledger)
    assert "REFUSED" not in tools.run_sql(SQL)
    return tools, ledger


def _report(ledger):
    return json.loads(next(p for p in ledger.passages if p.passage_id == "anomaly-scan-1").text)


# -- the reason this exists -------------------------------------------------------------------------


def test_a_fault_is_an_alarm_and_a_healthy_run_is_not(baseline, runs):
    for kind in ("bearing", "cooling"):
        for run in runs[kind]:
            report, rest = _scan(fb.telemetry_rows(run), baseline)
            onset = (fb.START + timedelta(seconds=fb.INTERVAL_SECONDS * run.onset)).isoformat()
            assert report["status"] == "alarm" and report["first_alarm_time"] >= onset and not rest
            assert report["sensor"] in (fb.VIBRATION, fb.TEMPERATURE) and report["sensor"] in report["meaning"]
            assert "simulated" in report["baseline_source"] and "not real equipment" in report["baseline_source"]
    assert {(_scan(fb.telemetry_rows(run), baseline))[0]["sensor"] for run in runs["cooling"]} == {fb.TEMPERATURE}   # cooling loss never shows in vibration
    for run in runs["healthy"]:
        report, _ = _scan(fb.telemetry_rows(run), baseline)
        assert report["status"] == "no alarm" and "note" not in report and report["judged_steps"] == tm.STEPS - tm.WINDOW + 1


def test_the_z_score_calls_a_change_of_speed_a_fault_and_the_baseline_does_not(baseline):
    """The same healthy pump, sped up halfway through: more vibration, nothing wrong."""
    run = next(r for r in tm.generate(40, fault=None, seed="test-healthy")
               if robust_z_anomalies([row for row in fb.telemetry_rows(r) if row["SENSOR_ID"] == fb.VIBRATION])["anomalies"])
    tools, ledger = _tools(fb.telemetry_rows(run))
    tools.flag_anomalies()
    assert _report(ledger)["anomaly_count"] > 0 and "baseline" not in _report(ledger)
    tools, ledger = _tools(fb.telemetry_rows(run), baseline)
    tools.flag_anomalies()
    report = _report(ledger)
    assert report["anomaly_count"] == 0 and report["readings_scanned"] == 0
    assert report["baseline"]["machines"][0]["status"] == "no alarm" and report["baseline"]["alarm_count"] == 0


# -- through the tool -------------------------------------------------------------------------------


def test_the_tool_judges_a_machine_with_a_baseline_and_gives_everything_else_the_z_score(baseline, runs):
    other = [{"EQUIPMENT_ID": "P-101", "SENSOR_ID": "s-1", "READING_TS": f"2026-11-16T08:{i:02d}:00Z", "VALUE": v, "QUALITY_FLAG": "GOOD"}
             for i, v in enumerate([70, 71, 69, 70, 72, 71, 70, 140, 69, 70])]
    twin = fb.telemetry_rows(runs["bearing"][0], equipment="P-999")     # the same readings on a machine with no baseline
    tools, ledger = _tools(fb.telemetry_rows(runs["bearing"][0])[:720] + other, baseline)
    out = tools.flag_anomalies()
    report = _report(ledger)
    assert report["baseline"]["alarm_count"] == 1 and report["baseline"]["machines"][0]["equipment"] == "P-201"
    assert [(a["sensor"], a["value"]) for a in report["anomalies"]] == [("s-1", 140.0)] and report["readings_scanned"] == 10
    assert out.startswith('<passage id="anomaly-scan-1">') and len(next(p for p in ledger.passages if p.passage_id == "anomaly-scan-1").text) < 1500
    event = ledger.audit[-1]
    assert event.detail == {"readings_scanned": 730, "machines_with_baseline": 1, "baseline_alarms": 1} and "1 baseline alarm" in event.message

    reports, rest = baseline_scan(twin, {baseline.equipment_id: baseline})
    assert reports == [] and rest == twin


def test_without_baselines_the_tool_is_exactly_the_old_one(runs):
    rows = fb.telemetry_rows(runs["bearing"][0])
    tools, ledger = _tools(rows)
    tools.flag_anomalies()
    expected = robust_z_anomalies(rows)
    report = _report(ledger)
    assert "baseline" not in report and report["readings_scanned"] == expected["readings_scanned"] and report["anomaly_count"] == len(expected["anomalies"])


def test_the_model_cannot_choose_the_detector():
    import inspect
    assert list(inspect.signature(PlatformTools.flag_anomalies).parameters) == ["self"]


def test_the_agent_cites_the_alarm_and_cannot_reword_it(baseline, runs):
    rows = [dict(r, _table="SCADA.TELEMETRY_001") for r in fb.telemetry_rows(runs["bearing"][0])]
    deps = AgentDeps(executor=lambda sql, c, cat: rows, baselines={baseline.equipment_id: baseline})
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)

    def ask(quote):
        answer = {"tool": ("EvidenceAnswer", {"evidence": [{"passage_id": "anomaly-scan-1", "quote": quote}]})}
        model = ScriptedModel([{"tool": ("run_sql", {"sql": SQL})}, {"tool": ("flag_anomalies", {})}, answer, {"text": "done"}])
        return run_strands_query("Is pump P-201 running abnormally?", ctx, deps, model)

    out = ask('"status": "alarm"')
    assert out["gate_status"] == "PASSED" and "ran above its healthy baseline" in out["final_response"] and "not real equipment" in out["final_response"]
    assert ask('"status": "no alarm"')["gate_status"] != "PASSED"


# -- what it will not call healthy -------------------------------------------------------------------


def test_a_machine_whose_driving_sensor_was_not_fetched_is_not_assessed_and_still_gets_the_z_score(baseline, runs):
    rows = [r for r in fb.telemetry_rows(runs["bearing"][0]) if r["SENSOR_ID"] != fb.SPEED]
    report, rest = _scan(rows, baseline)
    assert report["status"] == "not assessed" and fb.SPEED in report["note"] and "EQUIPMENT_ID" in report["note"] and rest == rows
    tools, ledger = _tools(rows, baseline)
    tools.flag_anomalies()
    assert _report(ledger)["readings_scanned"] == len(rows) and _report(ledger)["baseline"]["alarm_count"] == 0


@pytest.mark.parametrize("damage", ["bad flag", "text value", "missing row", "none value"])
def test_a_reading_that_cannot_be_used_cuts_the_run_and_the_verdict_is_inconclusive(baseline, runs, damage):
    rows = copy.deepcopy(fb.telemetry_rows(runs["healthy"][0]))
    at = next(i for i, r in enumerate(rows) if r["SENSOR_ID"] == fb.VIBRATION and r["READING_ID"] > 300)
    if damage == "bad flag":
        rows[at]["QUALITY_FLAG"] = "BAD"
    elif damage == "text value":
        rows[at]["VALUE"] = "3.2"
    elif damage == "none value":
        rows[at]["VALUE"] = None
    else:
        del rows[at]
    report, rest = _scan(rows, baseline)
    assert report["status"] == "inconclusive" and "2 stretch(es)" in report["note"] and not rest
    assert report["judged_steps"] == tm.STEPS - 1 - 2 * (tm.WINDOW - 1)


def test_a_gap_does_not_hide_a_fault_that_outlasts_it(baseline, runs):
    run = runs["bearing"][0]
    rows = [r for r in fb.telemetry_rows(run) if r["READING_TS"] != (fb.START + timedelta(minutes=run.onset + 5)).isoformat()]
    report, _ = _scan(rows, baseline)
    assert report["status"] == "alarm" and "stretch(es)" in report["note"]


def test_readings_at_the_wrong_spacing_or_without_real_times_are_never_judged_healthy(baseline, runs):
    rows = fb.telemetry_rows(runs["healthy"][0])
    every_other = [r for r in rows if (r["READING_ID"] - 1) // 3 % 2 == 0]
    report, _ = _scan(every_other, baseline)
    assert report["status"] == "inconclusive" and report["judged_steps"] == 0

    numbered = [dict(r, READING_TS=i // 3) for i, r in enumerate(rows)]
    report, rest = _scan(numbered, baseline)
    assert report["status"] == "not assessed" and "READING_TS" in report["note"] and rest == numbered

    zulu = [dict(r, READING_TS=r["READING_TS"].replace("+00:00", "Z")) for r in rows]
    assert _scan(zulu, baseline)[0]["status"] == "no alarm"
    stamps = [dict(r, READING_TS=datetime.fromisoformat(r["READING_TS"])) for r in rows]
    assert _scan(stamps, baseline)[0]["status"] == "no alarm"
    naive = [dict(r, READING_TS=datetime.fromisoformat(r["READING_TS"]).replace(tzinfo=None)) for r in rows]
    assert _scan(naive, baseline)[0]["status"] == "no alarm"
    assert _scan(rows[:30], baseline)[0]["status"] == "inconclusive"            # ten minutes: too short to raise an alarm


def test_an_error_code_and_a_contradiction_are_not_assessed(baseline, runs):
    rows = copy.deepcopy(fb.telemetry_rows(runs["healthy"][0]))
    at = next(i for i, r in enumerate(rows) if r["SENSOR_ID"] == fb.TEMPERATURE and r["READING_ID"] > 300)
    coded = copy.deepcopy(rows)
    coded[at]["VALUE"] = 9999.0
    report, rest = _scan(coded, baseline)
    assert report["status"] == "not assessed" and "9999" in report["note"] and fb.TEMPERATURE in report["note"] and rest == coded

    twice = rows + [dict(rows[at], VALUE=rows[at]["VALUE"] + 1.0)]
    report, _ = _scan(twice, baseline)
    assert report["status"] == "not assessed" and "two different readings" in report["note"]
    assert _scan(rows + [dict(rows[at])], baseline)[0]["status"] == "no alarm"     # the same reading twice is one reading


def test_warehouse_decimals_are_readings(baseline, runs):
    rows = [dict(r, VALUE=Decimal(repr(r["VALUE"]))) for r in fb.telemetry_rows(runs["bearing"][0])]
    assert _scan(rows, baseline)[0]["status"] == "alarm"


def test_many_machines_keep_the_evidence_small_and_alarms_first(baseline, runs):
    fleet, rows = {}, []
    for i in range(6):
        name = f"P-30{i}"
        fleet[name] = Baseline(equipment_id=name, interval_seconds=60, model=baseline.model, source=baseline.source)
        rows += fb.telemetry_rows(runs["bearing" if i == 4 else "healthy"][0], equipment=name)[:150]
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="q", ctx=ctx, trace_id="t")
    ledger.rows.extend(rows)
    PlatformTools(AgentDeps(baselines=fleet), ledger).flag_anomalies()
    report = _report(ledger)["baseline"]
    assert report["machines_count"] == 6 and len(report["machines"]) == 3
    assert len(next(p for p in ledger.passages if p.passage_id == "anomaly-scan-1").text) < 2600


# -- the file ---------------------------------------------------------------------------------------


def test_the_committed_baseline_is_what_the_script_fits(baseline, tmp_path):
    saved = load_baselines(fb.DEFAULT_PATH)[fb.EQUIPMENT]
    assert saved.source == baseline.source and saved.interval_seconds == 60 and saved.sensors == (fb.SPEED, fb.VIBRATION, fb.TEMPERATURE)
    assert math.isclose(saved.model.threshold, baseline.model.threshold, rel_tol=1e-6)
    for name in baseline.model.targets:
        assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) for a, b in zip(saved.model.weights[name], baseline.model.weights[name]))
    save_baselines([baseline], tmp_path / "b.json")
    again = load_baselines(tmp_path / "b.json")[fb.EQUIPMENT]
    assert again.model == baseline.model and again == baseline


def test_a_damaged_baseline_file_is_refused_whole(baseline, tmp_path):
    good = {"baselines": [baseline.to_dict()]}

    def refuses(change):
        data = copy.deepcopy(good)
        change(data)
        path = tmp_path / "damaged.json"
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Cannot load baselines"):
            load_baselines(path)

    refuses(lambda d: d["baselines"].clear())
    refuses(lambda d: d["baselines"].append(copy.deepcopy(d["baselines"][0])))
    refuses(lambda d: d["baselines"][0]["model"]["weights"][fb.VIBRATION].pop())
    refuses(lambda d: d["baselines"][0]["model"]["weights"].pop(fb.TEMPERATURE))
    refuses(lambda d: d["baselines"][0]["model"]["weights"][fb.VIBRATION].__setitem__(0, float("nan")))
    refuses(lambda d: d["baselines"][0]["model"]["weights"][fb.VIBRATION].__setitem__(0, "0.1"))
    refuses(lambda d: d["baselines"][0]["model"]["sigma"].__setitem__(fb.VIBRATION, 0))
    refuses(lambda d: d["baselines"][0]["model"].__setitem__("threshold", None))
    refuses(lambda d: d["baselines"][0]["model"].__setitem__("threshold", float("inf")))
    refuses(lambda d: d["baselines"][0]["model"].__setitem__("driver_range", [1.0, 0.0]))
    refuses(lambda d: d["baselines"][0]["model"]["limits"].pop(fb.SPEED))
    refuses(lambda d: d["baselines"][0]["model"].__setitem__("calibrated_on", 0))
    refuses(lambda d: d["baselines"][0].__setitem__("interval_seconds", 0))
    refuses(lambda d: d["baselines"][0].__setitem__("source", ""))
    refuses(lambda d: d["baselines"][0].pop("model"))
    refuses(lambda d: d.pop("baselines"))
    (tmp_path / "damaged.json").write_text("not json")
    with pytest.raises(ValueError, match="Cannot load baselines"):
        load_baselines(tmp_path / "damaged.json")
    with pytest.raises(ValueError, match="Cannot load baselines"):
        load_baselines(tmp_path / "absent.json")
    with pytest.raises(ValueError, match="fitted and calibrated"):
        ContextModel(driver="a", targets=("b",), limits={"a": (0, 1), "b": (0, 1)}).to_dict()


def test_the_service_loads_baselines_at_startup_or_does_not_start(tmp_path, monkeypatch):
    import runtime
    monkeypatch.delenv("BASELINES_PATH", raising=False)
    assert runtime.build_agent_deps(runtime.RuntimeConfig.from_env()).baselines == {}
    monkeypatch.setenv("BASELINES_PATH", str(fb.DEFAULT_PATH))
    assert list(runtime.build_agent_deps(runtime.RuntimeConfig.from_env()).baselines) == [fb.EQUIPMENT]
    monkeypatch.setenv("BASELINES_PATH", str(tmp_path / "absent.json"))
    with pytest.raises(ValueError, match="Cannot load baselines"):
        runtime.build_agent_deps(runtime.RuntimeConfig.from_env())


def test_the_script_reports_how_the_baseline_does_on_runs_it_never_saw(tmp_path):
    out = subprocess.run([sys.executable, "fit_baselines.py", "--out", str(tmp_path / "b.json")], capture_output=True, text=True, check=True).stdout
    assert "0 false alarm(s) in 100" in out and "bearing fault: found 100 of 100" in out and "cooling fault: found 100 of 100" in out
    assert "say nothing about a real pump" in out and load_baselines(tmp_path / "b.json")
