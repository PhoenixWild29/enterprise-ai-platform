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
from anomaly import _clip, Baseline, ContextModel, baseline_scan, load_baselines, robust_z_anomalies, save_baselines
from auth import IDP, authenticate_user
from graph import AgentDeps
from llm_agents import MAX_SPAN_CHARS
from platform_tools import MIN_NOTE, PlatformTools, RunLedger, _fit, _shorten_note
from schemas import DataDomain, Passage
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
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    deps = AgentDeps(executor=lambda sql, c, cat: [dict(r, _table="SCADA.TELEMETRY_001") for r in rows],
                     baselines={baseline.equipment_id: baseline} if baseline else {})
    tools = PlatformTools(deps, ledger)
    assert "REFUSED" not in tools.run_sql(SQL)
    return tools, ledger


def _scan_passages(ledger):
    return [p for p in ledger.passages if p.source == "analysis://anomaly-scan"]


def _report(ledger):
    """The latest scan put back together: the z-score report, with the baseline summary and the machines reported in full under "baseline"."""
    parts = _scan_passages(ledger)
    assert parts and all(len(p.text) <= MAX_SPAN_CHARS for p in parts)       # every part can be released whole
    report = json.loads(parts[0].text)
    if len(parts) > 1:
        summary = json.loads(parts[1].text)
        machines = [json.loads(p.text) for p in parts[2:]]
        assert summary["reported_in_full"] == [m["equipment"] for m in machines]
        report["baseline"] = summary | {"machines": machines, "machines_count": summary["machines_with_baseline"],
                                        "other_machines": dict(summary["other_machines"]), "other_machines_in_order": summary["other_machines"]}
    return report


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
    assert out.startswith('<passage id="anomaly-scan-1">') and [p.passage_id for p in _scan_passages(ledger)] == ["anomaly-scan-1", "anomaly-scan-2", "anomaly-scan-3"]
    assert all(f'<passage id="{p.passage_id}">' in out for p in _scan_passages(ledger))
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
    """Review finding: any alarm with a note, and any report on two machines, was too long to release, so it could never be cited."""
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    faulty = fb.telemetry_rows(runs["bearing"][0])
    flagged = [dict(r, QUALITY_FLAG="BAD") if r["READING_ID"] == 40 else r for r in faulty]
    fleet = {name: Baseline(equipment_id=name, interval_seconds=60, model=baseline.model, source=baseline.source) for name in ("P-201", "P-202", "P-203")}
    three = flagged + fb.telemetry_rows(runs["healthy"][0], equipment="P-202")[:150] + fb.telemetry_rows(runs["cooling"][0], equipment="P-203")

    def ask(rows, *cited, baselines=fleet):
        rows = [dict(r, _table="SCADA.TELEMETRY_001") for r in rows]
        deps = AgentDeps(executor=lambda sql, c, cat: rows, baselines=baselines)
        answer = {"tool": ("EvidenceAnswer", {"evidence": [{"passage_id": pid, "quote": quote} for pid, quote in cited]})}
        model = ScriptedModel([{"tool": ("run_sql", {"sql": SQL})}, {"tool": ("flag_anomalies", {})}, answer, {"text": "done"}])
        return run_strands_query("Is pump P-201 running abnormally?", ctx, deps, model)

    out = ask(faulty, ("anomaly-scan-3", '"status": "alarm"'))
    assert out["gate_status"] == "PASSED" and "above its healthy baseline" in out["final_response"] and "not real equipment" in out["final_response"]
    assert ask(faulty, ("anomaly-scan-3", '"status": "no alarm"'))["gate_status"] != "PASSED"
    out = ask(flagged, ("anomaly-scan-3", '"status": "alarm"'))                       # an alarm with a reading set aside
    assert out["gate_status"] == "PASSED" and "Readings set aside: 1 flagged" in out["final_response"]
    out = ask(three, ("anomaly-scan-2", '"status_counts"'), ("anomaly-scan-3", '"status": "alarm"'), ("anomaly-scan-5", '"equipment": "P-202"'))
    assert out["gate_status"] == "PASSED" and out["final_response"].count("baseline_source") == 2 and '"alarm": 2' in out["final_response"]


def test_every_part_of_a_scan_fits_the_release_cap_at_the_longest_legal_names(baseline, runs):
    names = [f"S{i}-" + "x" * 29 for i in range(7)]
    data = baseline.model.to_dict()
    data |= {"driver": names[0], "targets": names[1:], "limits": {n: [0.0, 250.0] for n in names},
             "weights": {n: data["weights"][fb.VIBRATION] for n in names[1:]}, "sigma": {n: 1.0 for n in names[1:]}}
    data["threshold"] = -1e9                       # every judged reading alarms, so each machine passage carries an alarm and a note
    model = ContextModel.from_dict(data)
    fleet = {}
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    for i in range(16):
        name = f"M{i:02d}-" + "y" * 28
        fleet[name] = Baseline(equipment_id=name, interval_seconds=60, model=model, source="z" * 160)
        for step in range(40):
            when = (fb.START + timedelta(minutes=step if step < 20 else step + 3)).isoformat()
            ledger.rows.extend({"EQUIPMENT_ID": name, "SENSOR_ID": n, "READING_TS": when, "VALUE": 9999.0 if (step, n) == (30, names[2]) else 0.5 + j,
                                "QUALITY_FLAG": "BAD" if step == 5 else "GOOD"} for j, n in enumerate(names))
    spikes = [70, 71, 69, 70, 72, 71, 70, 140, 69, 70, 139, 141, 142, 143]
    ledger.rows.extend({"SENSOR_ID": f"{k}" + "s" * 500, "READING_TS": "t" * 500 + str(i), "VALUE": v} for k in range(12) for i, v in enumerate(spikes if k < 6 else [1] * 9))
    PlatformTools(AgentDeps(baselines=fleet), ledger).flag_anomalies()
    parts = _scan_passages(ledger)
    report = _report(ledger)
    assert len(parts) == 5 and max(len(p.text) for p in parts) <= MAX_SPAN_CHARS and min(len(p.text) for p in parts[2:]) > 900
    assert json.loads(parts[1].text)["status_counts"]["alarm"] == 16
    notes = [json.loads(p.text)["note"] for p in parts[2:]]
    assert all(MIN_NOTE <= len(n) < 280 and n.startswith("Readings set aside: ") and n.endswith(" [cut]") for n in notes)   # cut to fit, marked, still saying why
    z = report                                                                # unassessed sensor names are dropped before anomalous readings
    assert len(z["anomalies"]) >= 3 and len(z["sensors_not_assessed"]) < z["sensors_not_assessed_count"]
    assert all(json.loads(p.text)["status"] == "alarm" and len(p.text) > MAX_SPAN_CHARS - 40 for p in parts[2:])
    assert report["anomaly_count"] > len(report["anomalies"]) >= 1                       # fewer listed, none uncounted
    assert sum(report["baseline"]["status_counts"].values()) == 16
    assert len(report["baseline"]["other_machines"]) + report["baseline"]["other_machines_not_named"] == 13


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

    # A contradiction cuts the run where it stands: the moment is not judged on either reading.
    twice = healthy + [dict(healthy[301], VALUE=healthy[301]["VALUE"] + 1.0)]
    report, _ = _scan(twice, baseline)
    assert "2 stretch(es)" in report["note"] and report["judged_steps"] == tm.STEPS - 1 - 2 * (tm.WINDOW - 1)
    # A baseline is known by its own id, whatever key a caller filed it under, and a row with no id belongs to no machine.
    reports, rest = baseline_scan(faulty, {"filed-under-another-name": baseline})
    assert reports[0]["status"] == "alarm" and not rest
    nameless = Baseline(equipment_id="None", interval_seconds=60, model=baseline.model, source="s")
    orphans = [dict(r, EQUIPMENT_ID=None) for r in faulty]
    assert baseline_scan(orphans, {"None": nameless}) == ([], orphans)
    # One interval of drift is allowed and no more: 60 readings a second slow are judged, 62 are not.
    slow = lambda n: [dict(r, READING_TS=(fb.START + timedelta(seconds=61 * ((r["READING_ID"] - 1) // 3))).isoformat()) for r in healthy[:3 * n]]
    assert _scan(slow(60), baseline)[0]["status"] == "no alarm" and "drifts" in _scan(slow(62), baseline)[0]["note"]

    # Notes stay bounded however much is wrong.
    mess = [dict(r, VALUE=9999.0) if r["READING_ID"] % 50 == 0 else dict(r, READING_TS="x" * 5000) if r["READING_ID"] % 70 == 0 else r for r in healthy]
    assert len(_scan(mess, baseline)[0]["note"]) <= 280
    assert len(_scan([dict(r, QUALITY_FLAG="BAD") for r in healthy], baseline)[0]["note"]) <= 280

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


def test_only_a_scan_of_everything_fetched_can_be_cited(baseline, runs):
    """Review findings: a 'no alarm' on the first hour stayed citable after a later scan of the whole run alarmed or failed,
    and after a later fetch that was never scanned at all."""
    rows = [dict(r, _table="SCADA.TELEMETRY_001") for r in fb.telemetry_rows(runs["bearing"][0])]
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    planted = [Passage(passage_id=pid, source="kb://manual", text=f"{pid}: pump bearing temperature alarm limit guide", score=0.9, domain=DataDomain.MAINTENANCE)
               for pid in ("anomaly-scan-guide", "doc-1")]
    batches = iter([rows[:180], rows[180:]])
    tools = PlatformTools(AgentDeps(executor=lambda sql, c, cat: next(batches), retriever=lambda q: planted, baselines={baseline.equipment_id: baseline}), ledger)
    tools.search_manuals("pump bearing temperature alarm limit")
    status = lambda: {p.passage_id: json.loads(p.text).get("status") for p in _scan_passages(ledger)}
    tools.run_sql(SQL); tools.flag_anomalies()  # noqa: E702
    assert status() == {"anomaly-scan-1": None, "anomaly-scan-2": None, "anomaly-scan-3": "no alarm"}
    tools.run_sql(SQL)                                      # more readings arrive: the scan no longer covers what was fetched
    assert status() == {}
    tools.flag_anomalies()
    assert status() == {"anomaly-scan-4": None, "anomaly-scan-5": None, "anomaly-scan-6": "alarm"}
    ledger.rows.append(dict(rows[0], SENSOR_ID=10 ** 5000))
    assert tools.flag_anomalies().startswith("REFUSED") and status() == {}
    assert {"anomaly-scan-guide", "doc-1", "row-1", "row-720"} <= {p.passage_id for p in ledger.passages}   # only scans are retired

    def ask(*turns):
        deps = AgentDeps(executor=lambda sql, c, cat, it=iter([rows[:180], rows[180:]]): next(it), baselines={baseline.equipment_id: baseline})
        stale = {"tool": ("EvidenceAnswer", {"evidence": [{"passage_id": "anomaly-scan-3", "quote": '"status": "no alarm"'}]})}
        return run_strands_query("Is pump P-201 running abnormally?", ctx, deps, ScriptedModel([*turns, stale, {"text": "done"}]))

    sql, scan = {"tool": ("run_sql", {"sql": SQL})}, {"tool": ("flag_anomalies", {})}
    assert ask(sql, scan)["gate_status"] == "PASSED"                       # the control: the same citation is released while it is current
    for turns in ((sql, scan, sql), (sql, scan, sql, scan)):
        out = ask(*turns)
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
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    ledger.rows.extend(rows)
    PlatformTools(AgentDeps(), ledger).flag_anomalies()
    assert _report(ledger)["anomaly_count"] == 1 and len(_scan_passages(ledger)[0].text) < 700


def test_the_tool_refuses_instead_of_crashing_on_a_reading_nothing_can_take_in(baseline, runs):
    rows = fb.telemetry_rows(runs["healthy"][0])[:30]
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    ledger.rows.extend(rows + [dict(rows[0], EQUIPMENT_ID=10 ** 5000)])
    out = PlatformTools(AgentDeps(baselines={baseline.equipment_id: baseline}), ledger).flag_anomalies()
    assert out.startswith("REFUSED") and "Nothing was judged" in out and not _scan_passages(ledger)
    # Review finding: half a surrogate pair in a row's text raised out of the tool when the passage was built.
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    ledger.rows.extend(fb.telemetry_rows(runs["bearing"][0]) + [{"SENSOR_ID": "VT-\ud83d", "READING_TS": i, "VALUE": v} for i, v in enumerate([70, 71, 69, 70, 72, 71, 70, 140, 69, 70])])
    out = PlatformTools(AgentDeps(baselines={baseline.equipment_id: baseline}), ledger).flag_anomalies()
    assert out.startswith("REFUSED") and not _scan_passages(ledger) and ledger.anomaly_scans == 0 and ledger.audit[-1].status.value == "REFUSED"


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
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    ledger.rows.extend(rows)
    PlatformTools(AgentDeps(baselines=fleet), ledger).flag_anomalies()
    report = _report(ledger)["baseline"]
    assert report["machines_count"] == 7 and report["status_counts"] == {"alarm": 2, "not assessed": 1, "inconclusive": 1, "no alarm": 3}
    assert [(m["equipment"], m["status"]) for m in report["machines"]] == [("P-304", "alarm"), ("P-305", "alarm"), ("P-303", "not assessed")]
    assert report["other_machines_in_order"] == [["P-301", "inconclusive"], ["P-300", "no alarm"], ["P-302", "no alarm"], ["P-306", "no alarm"]]
    assert report["other_machines_not_named"] == 0

    big = {f"Q-{i:02d}": Baseline(equipment_id=f"Q-{i:02d}", interval_seconds=60, model=baseline.model, source=baseline.source) for i in range(20)}
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    for i, name in enumerate(big):
        ledger.rows.extend(fb.telemetry_rows(runs["bearing" if i >= 16 else "healthy"][0], equipment=name)[:(600 if i >= 16 else 60)])
    PlatformTools(AgentDeps(baselines=big), ledger).flag_anomalies()
    report = _report(ledger)["baseline"]
    assert report["status_counts"]["alarm"] == 4 and len(report["other_machines"]) == 10 and report["other_machines_not_named"] == 7
    assert [status for _, status in report["other_machines_in_order"]] == ["alarm"] + ["no alarm"] * 9 and sum(report["status_counts"].values()) == 20   # the fourth alarm is named before any clean machine


def test_cutting_a_report_to_fit_ends_and_never_loses_the_verdict(baseline, runs):
    """Review finding: a baseline with a source line in Japanese made the cutting loop spin forever on a real alarm."""
    assert len(_fit({"k": "x" * 1300, "n": [1, 2, 3]}, lambda r: r.__setitem__("k", r["k"][:-1]))) == MAX_SPAN_CHARS      # exactly to the cap
    with pytest.raises(ValueError, match="could not be cut"):
        _fit({"k": "x" * 1300}, lambda r: None)
    cut = {"note": "Each stretch starts with 11 readings that cannot be judged. " * 4}
    _shorten_note(cut)
    assert cut["note"].endswith("Each stretch starts [cut]") and len(cut["note"]) < 240 - 30      # at a word, marked, never half a number
    _shorten_note(cut)
    assert cut["note"].count("[cut]") == 1 and len(cut["note"]) < 170 and not cut["note"].removesuffix(" [cut]").endswith("1")
    assert _clip("word " * 100).endswith("word [cut]") and len(_clip("word " * 100)) <= 280 and _clip("short") == "short"
    with pytest.raises(ValueError, match="could not be cut"):
        _fit({"k": "x" * 1300, "note": ""}, lambda r: r.__setitem__("note", r["note"][:-40]))
    faulty = [dict(r, QUALITY_FLAG="BAD") if r["READING_ID"] == 40 else r for r in fb.telemetry_rows(runs["bearing"][0])]
    for source in ("ポンプ場の模擬データ" * 16, "Имитация насосной станции " * 6, "Simulation für Pumpwerk, nicht echte Anlage " * 3):
        source = source.strip()[:160].strip()
        named = Baseline(equipment_id="P-201", interval_seconds=60, model=baseline.model, source=source)
        for rows in (faulty, fb.telemetry_rows(runs["bearing"][0]), fb.telemetry_rows(runs["healthy"][0])):
            tools, ledger = _tools(rows, named)
            assert not tools.flag_anomalies().startswith("REFUSED")
            machine = _report(ledger)["baseline"]["machines"][0]
            assert machine["status"] in ("alarm", "no alarm") and machine["baseline_source"] == source and len(machine.get("note", "x" * MIN_NOTE)) >= MIN_NOTE
    for bad in ('say "cheese"', "back\\slash", "tab\there", "line\nbreak", "\x00"):
        with pytest.raises(ValueError, match="A baseline needs"):
            Baseline(equipment_id="P-1", interval_seconds=60, model=baseline.model, source=bad)
        with pytest.raises(ValueError, match="A baseline needs"):
            Baseline(equipment_id=bad, interval_seconds=60, model=baseline.model, source="s")
        data = baseline.model.to_dict()
        data["driver"] = bad
        data["limits"][bad] = data["limits"].pop(fb.SPEED)
        with pytest.raises(ValueError, match="Not a saved context model"):
            ContextModel.from_dict(data)


def test_a_time_at_the_edge_of_the_calendar_is_one_reading_set_aside_not_a_lost_alarm(baseline, runs):
    faulty = fb.telemetry_rows(runs["bearing"][0])
    for when in ("9999-12-31T23:59:59.999999", "0001-01-01T00:00:00+14:00"):
        report, _ = _scan(faulty + [dict(faulty[0], READING_TS=when)], baseline)
        assert report["status"] == "alarm" and "1 without a readable time" in report["note"], when


def test_a_document_cannot_pose_as_a_scan_or_be_swept_away_with_one(baseline, runs):
    ctx = authenticate_user(IDP.issue_user_token("dana.ops@contoso.com", "oid-1", ["Lakehouse.Operator"]), idp=IDP)
    planted = [Passage(passage_id=pid, source=src, text=f"{pid}: pump bearing temperature alarm limit, status no alarm", score=0.9, domain=DataDomain.MAINTENANCE)
               for pid, src in (("fake-scan", "analysis://anomaly-scan"), ("doc-9", "kb://manual"), ("doc-10", "kb://manual"))]
    ledger = RunLedger(query="Are the sensor readings on pump P-201 abnormal?", ctx=ctx, trace_id="t")
    PlatformTools(AgentDeps(retriever=lambda q: planted), ledger).search_manuals("pump bearing temperature alarm limit")
    assert [p.passage_id for p in ledger.passages] == ["doc-9", "doc-10"]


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
