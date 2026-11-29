"""fit_baselines.py - Fit the healthy baseline the flag_anomalies tool judges a machine against.

In production this is an offline job: pull a machine's healthy history from
the warehouse, fit, calibrate, check the false-alarm rate on history that was
not used, and write a file the service loads at startup (BASELINES_PATH).
Nobody has that history here, so this fits one pump of the simulated pump
station (plant_sim.py) and writes baselines/pump_station_sim.json.

The pump is P-201 in the telemetry table's own terms: its speed is sensor
ST-201, its vibration VT-201 and its bearing temperature TT-201, one reading
a minute. `telemetry_rows` turns a simulated run into rows of that table, so
the tests and this script judge the baseline the way the tool does.

The baseline is a fact about the simulator. Loading it does not make the
service able to judge a real pump, and it is not loaded by default.

Run it:  python fit_baselines.py     (a few seconds; rewrites the file and prints how the baseline does on runs it never saw)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from anomaly import Baseline, ContextModel, baseline_scan, save_baselines
from telemetry_model import CONSECUTIVE, FAULT_KINDS, WINDOW, Run, generate

EQUIPMENT, SPEED, VIBRATION, TEMPERATURE = "P-201", "ST-201", "VT-201", "TT-201"
INTERVAL_SECONDS = 60
# What each sensor can physically read. A value outside these is a failed sensor, not a reading.
LIMITS = {SPEED: (0.0, 1.0), VIBRATION: (0.0, 25.0), TEMPERATURE: (-40.0, 250.0)}
SIZES = {"fit": 60, "held_out": 40, "calibrate": 100}
SOURCE = ("simulated pump station (plant_sim.py), not real equipment: "
          f"{SIZES['fit'] + SIZES['held_out']} healthy runs to fit, {SIZES['calibrate']} to calibrate")
DEFAULT_PATH = Path("baselines/pump_station_sim.json")
START = datetime(2026, 11, 1, tzinfo=timezone.utc)


def _series(run: Run) -> dict[str, list[float]]:
    return {SPEED: run.speeds, VIBRATION: run.vibration, TEMPERATURE: run.temperature}


def telemetry_rows(run: Run, equipment: str = EQUIPMENT, start: datetime = START) -> list[dict[str, Any]]:
    """A simulated run as rows of the telemetry table, as a warehouse executor returns them: one row per
    sensor per minute, with the time as ISO 8601 text."""
    rows = []
    for step in range(len(run.speeds)):
        when = (start + timedelta(seconds=INTERVAL_SECONDS * step)).isoformat()
        for sensor, values in _series(run).items():
            rows.append({"READING_ID": len(rows) + 1, "EQUIPMENT_ID": equipment, "SENSOR_ID": sensor, "READING_TS": when,
                         "VALUE": values[step], "QUALITY_FLAG": "GOOD"})
    return rows


def fit_demo_baseline() -> Baseline:
    fit, held_out = generate(SIZES["fit"], fault=None, seed="train"), generate(SIZES["held_out"], fault=None, seed="validation")
    calibrate = generate(SIZES["calibrate"], fault=None, seed="calibration")
    model = ContextModel(driver=SPEED, targets=(VIBRATION, TEMPERATURE), limits=LIMITS, window=WINDOW, consecutive=CONSECUTIVE)
    model.fit([_series(r) for r in fit], [_series(r) for r in held_out]).calibrate([_series(r) for r in calibrate])
    return Baseline(equipment_id=EQUIPMENT, interval_seconds=INTERVAL_SECONDS, model=model, source=SOURCE)


def check(baseline: Baseline, count: int = 100) -> dict[str, Any]:
    """How the baseline does on simulated runs it never saw, judged through `baseline_scan` exactly as the tool judges them."""
    def status(run: Run) -> dict[str, Any]:
        (report,), rest = baseline_scan(telemetry_rows(run), {baseline.equipment_id: baseline})
        assert not rest
        return report

    healthy = [status(run) for run in generate(count, fault=None, seed="test-healthy")]
    out: dict[str, Any] = {"healthy_runs": count, "false_alarms": sum(r["status"] == "alarm" for r in healthy),
                           "healthy_not_judged": sum(r["status"] not in ("alarm", "no alarm") for r in healthy)}
    for kind in FAULT_KINDS:
        runs = generate(count, fault=kind, seed=f"test-{kind}")
        reports = [status(run) for run in runs]
        found = [r for r, run in zip(reports, runs) if r["status"] == "alarm" and r["first_alarm_time"] >= (START + timedelta(seconds=INTERVAL_SECONDS * run.onset)).isoformat()]
        out[kind] = {"runs": count, "found_after_onset": len(found), "alarm_before_onset": sum(r["status"] == "alarm" for r in reports) - len(found)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    baseline = fit_demo_baseline()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_baselines([baseline], args.out)
    print(f"Wrote {args.out}: {baseline.equipment_id}, threshold {baseline.model.threshold:.2f}, calibrated on {baseline.model.calibrated_on} runs.")
    result = check(baseline)
    print(f"Healthy runs it never saw: {result['false_alarms']} false alarm(s) in {result['healthy_runs']}, {result['healthy_not_judged']} not fully judged.")
    for kind in FAULT_KINDS:
        print(f"{kind} fault: found {result[kind]['found_after_onset']} of {result[kind]['runs']}; {result[kind]['alarm_before_onset']} alarmed before the fault began.")
    print("These are simulated runs. They say nothing about a real pump.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
