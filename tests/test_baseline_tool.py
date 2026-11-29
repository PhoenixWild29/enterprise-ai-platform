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
            assert report["highest_sensor"] in (fb.VIBRATION, fb.TEMPERATURE) and report["highest_sensor"] in report["meaning"]
            assert "simulated" in report["baseline_source"] and "not real equipment" in report["baseline_source"]
    assert {(_scan(fb.telemetry_rows(run), baseline))[0]["highest_sensor"] for run in runs["cooling"]} == {fb.TEMPERATURE}   # cooling loss never shows in vibration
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
    assert report["baseline"]["machines"][0]["status"] == "no alarm" and report["baseline"]["status_counts"]["alarm"] == 0


# -- through the tool -------------------------------------------------------------------------------


def test_the_tool_judges_a_machine_with_a_baseline_and_gives_everything_else_the_z_score(baseline, runs):
    other = [{"EQUIPMENT_ID": "P-101", "SENSOR_ID": "s-1", "READING_TS": f"2026-11-16T08:{i:02d}:00Z", "VALUE": v, "QUALITY_FLAG": "GOOD"}
             for i, v in enumerate([70, 71, 69, 70, 72, 71, 70, 140, 69, 70])]
    twin = fb.telemetry_rows(runs["bearing"][0], equipment="P-999")     # the same readings on a machine with no baseline
    tools, ledger = _tools(fb.telemetry_rows(runs["bearing"][0])[:720] + other, baseline)
    out = tools.flag_anomalies()
    report = _report(ledger)
    assert report["baseline"]["status_counts"] == {"alarm": 1, "not assessed": 0, "inconclusive": 0, "no alarm": 0}
    assert report["baseline"]["machines"][0]["equipment"] == "P-201" and report["baseline"]["readings_without_equipment_id"] == 0
    assert [(a["sensor"], a["value"]) for a in report["anomalies"]] == [("s-1", 140.0)] and report["readings_scanned"] == 10
    assert out.startswith('<passage id="anomaly-scan-1">') and len(next(p for p in ledger.passages if p.passage_id == "anomaly-scan-1").text) < 1800
    event = ledger.audit[-1]
    assert event.detail == {"readings_fetched": 730, "machines_with_baseline": 1, "baseline_alarms": 1} and "1 baseline alarm" in event.message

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
    assert out["gate_status"] == "PASSED" and "above its healthy baseline" in out["final_response"] and "not real equipment" in out["final_response"]
    assert ask('"status": "no alarm"')["gate_status"] != "PASSED"


# -- what it will not call healthy -------------------------------------------------------------------


def test_a_machine_whose_driving_sensor_was_not_fetched_is_not_assessed_and_still_gets_the_z_score(baseline, runs):
    rows = [r for r in fb.telemetry_rows(runs["bearing"][0]) if r["SENSOR_ID"] != fb.SPEED]
    report, rest = _scan(rows, baseline)
    assert report["status"] == "not assessed" and fb.SPEED in report["note"] and "EQUIPMENT_ID" in report["note"] and rest == rows
    tools, ledger = _tools(rows, baseline)
    tools.flag_anomalies()
    assert _report(ledger)["readings_scanned"] == len(rows) and _report(ledger)["baseline"]["status_counts"]["not assessed"] == 1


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

    def respaced(seconds):
        return [dict(r, READING_TS=(fb.START + timedelta(seconds=seconds * ((r["READING_ID"] - 1) // 3))).isoformat()) for r in rows]

    for seconds in (54, 66):                       # each gap further off than the tolerance
        assert _scan(respaced(seconds), baseline)[0]["judged_steps"] == 0
    for seconds in (57.5, 62.5):                   # each gap inside the tolerance, and the whole run a different sampling rate
        report, _ = _scan(respaced(seconds), baseline)
        assert report["status"] == "inconclusive" and "drifts" in report["note"]
    jittered = [dict(r, READING_TS=(datetime.fromisoformat(r["READING_TS"]) + timedelta(seconds=[0, 1, -1][(r["READING_ID"] - 1) // 3 % 3])).isoformat()) for r in rows]
    assert _scan(jittered, baseline)[0]["status"] == "no alarm"      # a second either way is the same run

    numbered = [dict(r, READING_TS=i // 3) for i, r in enumerate(rows)]
    report, rest = _scan(numbered, baseline)
    assert report["status"] == "not assessed" and "720 without a readable time" in report["note"] and rest == numbered
    one_untimed = [dict(r, READING_TS="yesterday") if r["READING_ID"] == 400 else r for r in rows]
    report, _ = _scan(one_untimed, baseline)
    assert report["status"] == "inconclusive" and "1 without a readable time" in report["note"]

    zulu = [dict(r, READING_TS=r["READING_TS"].replace("+00:00", "Z")) for r in rows]
    assert _scan(zulu, baseline)[0]["status"] == "no alarm"
    stamps = [dict(r, READING_TS=datetime.fromisoformat(r["READING_TS"])) for r in rows]
    assert _scan(stamps, baseline)[0]["status"] == "no alarm"
    naive = [dict(r, READING_TS=datetime.fromisoformat(r["READING_TS"]).replace(tzinfo=None)) for r in rows]
    assert _scan(naive, baseline)[0]["status"] == "no alarm"
    assert _scan(rows[:30], baseline)[0]["status"] == "inconclusive"            # ten minutes: too short to raise an alarm
    skewed = [dict(r, READING_TS=r["READING_TS"].replace("+00:00", ".500000+00:00")) if r["SENSOR_ID"] == fb.VIBRATION else r for r in rows]
    report, _ = _scan(skewed, baseline)                                         # sensors stamped half a second apart share no moment
    assert report["status"] == "not assessed" and "at the same time" in report["note"]


def test_the_quality_flag_must_be_fetched_and_must_say_good(baseline, runs):
    """Review finding: with the column left out of the SELECT, a run the historian flagged throughout came back 'no alarm'."""
    rows = fb.telemetry_rows(runs["healthy"][0])
    unflagged = [{k: v for k, v in r.items() if k != "QUALITY_FLAG"} for r in rows]
    report, rest = _scan(unflagged, baseline)
    assert report["status"] == "not assessed" and "QUALITY_FLAG was not fetched" in report["note"] and rest == unflagged
    lower = [{("quality_flag" if k == "QUALITY_FLAG" else k): v for k, v in r.items()} for r in rows]
    assert _scan(lower, baseline)[0]["status"] == "not assessed"
    for flag in ("BAD", "SUSPECT", "", " GOOD", None, True, 192):
        assert _scan([dict(r, QUALITY_FLAG=flag) for r in rows], baseline)[0]["status"] == "not assessed", flag
    assert _scan([dict(r, QUALITY_FLAG="good") for r in rows], baseline)[0]["status"] == "no alarm"
    tools, ledger = _tools(unflagged, baseline)
    tools.flag_anomalies()
    assert _report(ledger)["baseline"]["status_counts"] == {"alarm": 0, "not assessed": 1, "inconclusive": 0, "no alarm": 0}


def test_rows_without_an_equipment_id_are_counted_not_passed_over_in_silence(baseline, runs):
    rows = [{k: v for k, v in r.items() if k != "EQUIPMENT_ID"} for r in fb.telemetry_rows(runs["bearing"][0])]
    tools, ledger = _tools(rows, baseline)
    tools.flag_anomalies()
    report = _report(ledger)
    assert report["baseline"]["machines_count"] == 0 and report["baseline"]["readings_without_equipment_id"] == 720 and report["readings_scanned"] == 720


def test_an_unusable_reading_never_removes_an_alarm_and_never_allows_a_clean_verdict(baseline, runs):
    """Review finding: one error code after a real fault turned an alarm into 'not assessed'."""
    faulty, healthy = fb.telemetry_rows(runs["bearing"][0]), copy.deepcopy(fb.telemetry_rows(runs["healthy"][0]))
    at = next(i for i, r in enumerate(healthy) if r["SENSOR_ID"] == fb.TEMPERATURE and r["READING_ID"] > 300)
    damage = {
        "outside the sensor's range": lambda rows: rows[:-1] + [dict(rows[-1], VALUE=9999.0)],
        "without a readable time": lambda rows: rows[:-1] + [dict(rows[-1], READING_TS="soon")],
        "contradicting another reading": lambda rows: rows + [dict(rows[4], VALUE=rows[4]["VALUE"] + 1.0)],
        "flagged, unflagged or not a number": lambda rows: rows[:-1] + [dict(rows[-1], VALUE=True)],
    }
    for what, change in damage.items():
        report, rest = _scan(change(faulty), baseline)
        assert report["status"] == "alarm" and f"1 {what}" in report["note"] and not rest, what
        report, _ = _scan(change(healthy), baseline)
        assert report["status"] == "inconclusive" and f"1 {what}" in report["note"], what
    coded = copy.deepcopy(healthy)
    coded[at]["VALUE"] = 9999.0
    report, _ = _scan(coded, baseline)
    assert report["status"] == "inconclusive" and "2 stretch(es)" in report["note"] and "9999" not in report["note"]
    assert _scan(healthy + [dict(healthy[at])], baseline)[0]["status"] == "no alarm"     # the same reading twice is one reading


def test_second_review_findings(baseline, runs):
    faulty, healthy = fb.telemetry_rows(runs["bearing"][0]), fb.telemetry_rows(runs["healthy"][0])
    clean_alarm = _scan(faulty, baseline)[0]["first_alarm_time"]
    strip = lambda r: {k: v for k, v in r.items() if k != "QUALITY_FLAG"}

    # One row without the historian's flag is one reading set aside. It does not remove an alarm.
    report, _ = _scan([strip(r) if r["READING_ID"] == 10 else r for r in faulty], baseline)
    assert report["status"] == "alarm" and report["first_alarm_time"] == clean_alarm and "1 flagged, unflagged" in report["note"]
    assert _scan([strip(r) if r["READING_ID"] == 10 else r for r in healthy], baseline)[0]["status"] == "inconclusive"
    # The agent fetched the machine without the flag, was told so, and fetched it again whole: the second fetch is judged.
    for first in ([strip(r) for r in faulty], [strip(r) for r in faulty if r["SENSOR_ID"] == fb.VIBRATION]):
        report, _ = _scan(first + faulty, baseline)
        assert report["status"] == "alarm" and report["first_alarm_time"] == clean_alarm and "note" not in report
        assert _scan(faulty + first, baseline)[0] == report
    assert _scan([strip(r) for r in healthy] + healthy, baseline)[0]["status"] == "no alarm"
    # ... but an unflagged row that says something different from the flagged one is not waved through.
    report, _ = _scan(healthy + [dict(strip(healthy[30]), VALUE=healthy[30]["VALUE"] + 1)], baseline)
    assert report["status"] == "inconclusive"

    # A sensor missing at the end or the start of a run is a moment that could not be judged, with one stretch or several.
    for cut in (lambda r: r["SENSOR_ID"] == fb.TEMPERATURE and r["READING_ID"] > 705, lambda r: r["SENSOR_ID"] == fb.TEMPERATURE and r["READING_ID"] < 15):
        report, _ = _scan([r for r in healthy if not cut(r)], baseline)
        assert report["status"] == "inconclusive" and "1 stretch(es)" in report["note"] and "without a usable reading from every sensor" in report["note"]

    # The earliest alarm is reported, whichever stretch it is in.
    onset_step = (datetime.fromisoformat(clean_alarm) - fb.START).seconds // 60
    late_gap = [r for r in faulty if (r["READING_ID"] - 1) // 3 != onset_step + 20]
    report, _ = _scan(late_gap, baseline)
    assert report["status"] == "alarm" and report["first_alarm_time"] == clean_alarm and "2 stretch(es)" in report["note"]
    assert report["first_reading_time"] == fb.START.isoformat() and report["last_reading_time"] == (fb.START + timedelta(minutes=239)).isoformat()

    # A reading exactly at a declared limit is a reading; just past either limit it is not.
    low, high = baseline.model.limits[fb.TEMPERATURE]
    for value, status in ((high, "alarm"), (high + 0.001, "inconclusive"), (low - 0.001, "inconclusive")):
        rows = [dict(r, VALUE=value) if r["READING_ID"] == 720 else r for r in healthy]
        assert _scan(rows, baseline)[0]["status"] in (status, "no alarm" if value == high else status), value
        assert ("outside the sensor's range" in _scan(rows, baseline)[0].get("note", "")) == (value != high), value

    # A sensor the baseline does not name is the z-score's, even on a machine that has a baseline.
    extra = [dict(healthy[0], SENSOR_ID="PT-201", READING_ID=9000 + i, VALUE=1.0) for i in range(5)]
    reports, rest = baseline_scan(healthy + extra, {baseline.equipment_id: baseline})
    assert rest == extra and reports[0]["status"] == "no alarm" and reports[0]["readings"] == 720

    # Equipment ids match the way the loader compares them, and a NULL id is counted as missing.
    assert _scan([dict(r, EQUIPMENT_ID=" p-201 ") for r in faulty], baseline)[0]["status"] == "alarm"
    tools, ledger = _tools([dict(r, EQUIPMENT_ID=None) for r in faulty], baseline)
    tools.flag_anomalies()
    assert _report(ledger)["baseline"]["readings_without_equipment_id"] == 720

    # Notes stay bounded however much is wrong.
    mess = [dict(r, VALUE=9999.0) if r["READING_ID"] % 50 == 0 else dict(r, READING_TS="x" * 5000) if r["READING_ID"] % 70 == 0 else r for r in healthy]
    assert len(_scan(mess, baseline)[0]["note"]) <= 320
    assert len(_scan([dict(r, QUALITY_FLAG="BAD") for r in healthy], baseline)[0]["note"]) <= 320

    # A run at another rate is not judged clean even when each gap is inside the tolerance and the total length is right.
    def at(offsets):
        return [dict(r, READING_TS=(fb.START + timedelta(seconds=offsets[(r["READING_ID"] - 1) // 3])).isoformat()) for r in healthy]
    wave = [62 * i if i <= 120 else 62 * 120 + 58 * (i - 120) for i in range(240)]
    report, _ = _scan(at(wave), baseline)
    assert report["status"] == "inconclusive" and "drifts" in report["note"]
    assert _scan(at([60 * i + (3 if i % 2 else 0) for i in range(240)]), baseline)[0]["status"] == "no alarm"   # jitter, not drift

    # A file written by save_baselines always loads, even when the model was built from a shared table of limits.
    shared = ContextModel.from_dict(baseline.model.to_dict())
    shared.limits = dict(shared.limits) | {"PT-999": (0.0, 10.0)}
    assert ContextModel.from_dict(shared.to_dict()) == baseline.model
    twins = baseline.model.to_dict()
    twins["targets"] = [fb.VIBRATION, fb.VIBRATION.lower()]
    with pytest.raises(ValueError, match="Not a saved context model"):
        ContextModel.from_dict(twins)


def test_a_stretch_that_cannot_be_scored_does_not_remove_an_alarm_from_another(baseline, runs, monkeypatch):
    rows = [r for r in fb.telemetry_rows(runs["bearing"][0]) if (r["READING_ID"] - 1) // 3 != 20]
    real, calls = ContextModel.scan, []

    def first_stretch_fails(self, run):
        calls.append(len(run[fb.SPEED]))
        if len(calls) == 1:
            raise ValueError("this stretch cannot be scored")
        return real(self, run)

    monkeypatch.setattr(ContextModel, "scan", first_stretch_fails)
    report, _ = _scan(rows, baseline)
    assert report["status"] == "alarm" and "this stretch cannot be scored" in report["note"]
    monkeypatch.setattr(ContextModel, "scan", lambda self, run: (_ for _ in ()).throw(ValueError("nothing can be scored")))
    assert _scan(rows, baseline)[0]["status"] == "not assessed"


def test_only_the_latest_scan_can_be_cited(baseline, runs):
    """Review finding: a 'no alarm' on the first hour stayed citable after a later scan of the whole run alarmed, or failed."""
    rows = [dict(r, _table="SCADA.TELEMETRY_001") for r in fb.telemetry_rows(runs["bearing"][0])]
    batches = iter([rows[:180], rows[180:], [dict(rows[0], READING_TS=10 ** 5000, SENSOR_ID="other", EQUIPMENT_ID="X")]])
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="q", ctx=ctx, trace_id="t")
    tools = PlatformTools(AgentDeps(executor=lambda sql, c, cat: next(batches), baselines={baseline.equipment_id: baseline}), ledger)
    scans = lambda: {p.passage_id: json.loads(p.text)["baseline"]["machines"][0]["status"] for p in ledger.passages if p.passage_id.startswith("anomaly-scan-")}
    tools.run_sql(SQL); tools.flag_anomalies()  # noqa: E702
    assert scans() == {"anomaly-scan-1": "no alarm"}
    tools.run_sql(SQL); tools.flag_anomalies()  # noqa: E702
    assert scans() == {"anomaly-scan-2": "alarm"}
    ledger.rows.append(dict(rows[0], SENSOR_ID=10 ** 5000))
    assert tools.flag_anomalies().startswith("REFUSED") and scans() == {}

    deps = AgentDeps(executor=lambda sql, c, cat, it=iter([rows[:180], rows[180:]]): next(it), baselines={baseline.equipment_id: baseline})
    stale = {"tool": ("EvidenceAnswer", {"evidence": [{"passage_id": "anomaly-scan-1", "quote": '"status": "no alarm"'}]})}
    model = ScriptedModel([{"tool": ("run_sql", {"sql": SQL})}, {"tool": ("flag_anomalies", {})}, {"tool": ("run_sql", {"sql": SQL})},
                           {"tool": ("flag_anomalies", {})}, stale, {"text": "done"}])
    out = run_strands_query("Is pump P-201 running abnormally?", ctx, deps, model)
    assert out["gate_status"] != "PASSED" and "no alarm" not in out["final_response"]


def test_a_machine_driven_outside_the_fitted_range_is_inconclusive(baseline, runs):
    """A baseline fitted only on mid-range speeds says nothing about a pump run faster or slower than that."""
    import dataclasses
    narrow = dataclasses.replace(baseline, model=dataclasses.replace(baseline.model, driver_range=(0.45, 0.6)))
    report, _ = _scan(fb.telemetry_rows(runs["healthy"][0]), narrow)
    assert report["status"] == "inconclusive" and "not judged" in report["note"] and report["judged_steps"] < tm.STEPS - tm.WINDOW + 1


def test_the_alarm_names_the_highest_sensor_without_claiming_it_ran_high_alone(baseline, runs):
    """Review finding: vibration and temperature taking turns above baseline was reported as one sensor running high three times."""
    rows = copy.deepcopy(fb.telemetry_rows(runs["healthy"][0]))
    for step, sensor in ((100, fb.VIBRATION), (101, fb.TEMPERATURE), (102, fb.VIBRATION)):
        row = next(r for r in rows if r["SENSOR_ID"] == sensor and (r["READING_ID"] - 1) // 3 == step)
        row["VALUE"] += 3.0 if sensor == fb.VIBRATION else 12.0
    report, _ = _scan(rows, baseline)
    assert report["status"] == "alarm" and report["highest_sensor"] == fb.VIBRATION
    assert "a target sensor was above" in report["meaning"] and "ran above" not in report["meaning"]
    assert report["first_alarm_time"] == (fb.START + timedelta(minutes=102)).isoformat()


def test_a_scan_report_repeats_a_rows_own_text_only_up_to_a_bound():
    values = [70, 71, 69, 70, 72, 71, 70, 140, 69, 70]
    rows = [{"SENSOR_ID": "s" * 20000, "READING_TS": "t" * 20000, "VALUE": v} for v in values] + [{"SENSOR_ID": "f" * 20000, "READING_TS": 1, "VALUE": 1}]
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="q", ctx=ctx, trace_id="t")
    ledger.rows.extend(rows)
    PlatformTools(AgentDeps(), ledger).flag_anomalies()
    assert _report(ledger)["anomaly_count"] == 1 and len(next(p for p in ledger.passages if p.passage_id == "anomaly-scan-1").text) < 700


def test_the_tool_refuses_instead_of_crashing_on_a_reading_nothing_can_take_in(baseline, runs):
    rows = fb.telemetry_rows(runs["healthy"][0])[:30]
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="q", ctx=ctx, trace_id="t")
    ledger.rows.extend(rows + [dict(rows[0], EQUIPMENT_ID=10 ** 5000)])
    out = PlatformTools(AgentDeps(baselines={baseline.equipment_id: baseline}), ledger).flag_anomalies()
    assert out.startswith("REFUSED") and "Nothing was judged" in out and not any(p.passage_id.startswith("anomaly-scan") for p in ledger.passages)


def test_warehouse_decimals_are_readings(baseline, runs):
    rows = [dict(r, VALUE=Decimal(repr(r["VALUE"]))) for r in fb.telemetry_rows(runs["bearing"][0])]
    assert _scan(rows, baseline)[0]["status"] == "alarm"


def test_many_machines_keep_the_evidence_small_and_none_goes_unreported(baseline, runs):
    """Review finding: with more than three machines, ones that were never fully judged vanished from the report."""
    fleet, rows = {}, []
    kinds = {1: "inconclusive", 3: "not assessed", 4: "alarm", 5: "alarm"}
    for i in range(7):
        name = f"P-30{i}"
        fleet[name] = Baseline(equipment_id=name, interval_seconds=60, model=baseline.model, source=baseline.source)
        mine = fb.telemetry_rows(runs["bearing" if kinds.get(i) == "alarm" else "healthy"][0], equipment=name)
        if kinds.get(i) == "inconclusive":
            mine = mine[:300] + mine[303:]
        if kinds.get(i) == "not assessed":
            mine = [r for r in mine if r["SENSOR_ID"] != fb.SPEED]
        rows += mine
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="q", ctx=ctx, trace_id="t")
    ledger.rows.extend(rows)
    PlatformTools(AgentDeps(baselines=fleet), ledger).flag_anomalies()
    report = _report(ledger)["baseline"]
    assert report["machines_count"] == 7 and report["status_counts"] == {"alarm": 2, "not assessed": 1, "inconclusive": 1, "no alarm": 3}
    assert [(m["equipment"], m["status"]) for m in report["machines"]] == [("P-304", "alarm"), ("P-305", "alarm"), ("P-303", "not assessed")]
    assert report["other_machines"] == {"P-301": "inconclusive", "P-300": "no alarm", "P-302": "no alarm", "P-306": "no alarm"}
    assert report["other_machines_not_named"] == 0

    big = {f"Q-{i:02d}": Baseline(equipment_id=f"Q-{i:02d}", interval_seconds=60, model=baseline.model, source=baseline.source) for i in range(20)}
    ledger = RunLedger(query="q", ctx=ctx, trace_id="t")
    for i, name in enumerate(big):
        ledger.rows.extend(fb.telemetry_rows(runs["bearing" if i >= 16 else "healthy"][0], equipment=name)[:(600 if i >= 16 else 60)])
    PlatformTools(AgentDeps(baselines=big), ledger).flag_anomalies()
    report = _report(ledger)["baseline"]
    assert report["status_counts"]["alarm"] == 4 and len(report["other_machines"]) == 10 and report["other_machines_not_named"] == 7
    assert sorted(report["other_machines"].values()) == ["alarm"] + ["no alarm"] * 9 and sum(report["status_counts"].values()) == 20   # the fourth alarm is named before any clean machine
    assert len(next(p for p in ledger.passages if p.passage_id == "anomaly-scan-1").text) < 3200


def test_what_a_baseline_file_can_put_into_the_evidence_is_bounded(baseline):
    for change in (dict(source="x" * 201), dict(source=" padded"), dict(equipment_id="P" * 65), dict(equipment_id=" P-201"), dict(equipment_id="")):
        with pytest.raises(ValueError, match="A baseline needs"):
            Baseline(**(dict(equipment_id="P-1", interval_seconds=60, model=baseline.model, source="s") | change))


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
    # Review findings: files that loaded and then could never match a machine, or never alarm.
    refuses(lambda d: d["baselines"][0].__setitem__("equipment_id", " P-201"))
    refuses(lambda d: d["baselines"].append(copy.deepcopy(d["baselines"][0]) | {"equipment_id": "p-201"}))
    refuses(lambda d: d["baselines"][0]["model"].__setitem__("driver", "ST-201 "))
    refuses(lambda d: d["baselines"][0]["model"]["targets"].pop())                     # weights left behind for a target no longer named
    refuses(lambda d: d["baselines"][0]["model"]["limits"].__setitem__("XT-9", [0, 1]))
    refuses(lambda d: d["baselines"][0].__setitem__("source", "x" * 201))
    refuses(lambda d: d.pop("baselines"))
    (tmp_path / "damaged.json").write_text("not json")
    with pytest.raises(ValueError, match="Cannot load baselines"):
        load_baselines(tmp_path / "damaged.json")
    with pytest.raises(ValueError, match="Cannot load baselines"):
        load_baselines(tmp_path / "absent.json")
    with pytest.raises(ValueError, match="fitted and calibrated"):
        ContextModel(driver="a", targets=("b",), limits={"a": (0, 1), "b": (0, 1)}).to_dict()


def test_weights_that_give_no_finite_score_are_not_a_quiet_detector(baseline, runs):
    """Review finding: weights of 1e308 loaded, scored inf, and every run came back 'no alarm'."""
    data = baseline.model.to_dict()
    data["weights"][fb.VIBRATION] = [1e308] * len(data["weights"][fb.VIBRATION])
    broken = Baseline(equipment_id=fb.EQUIPMENT, interval_seconds=60, model=ContextModel.from_dict(data), source="s")
    report, _ = baseline_scan(fb.telemetry_rows(runs["bearing"][0]), {fb.EQUIPMENT: broken})
    assert report[0]["status"] == "not assessed" and "finite score" in report[0]["note"]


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
