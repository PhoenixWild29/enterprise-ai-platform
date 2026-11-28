"""A learned model of normal pump behaviour, and an honest test of whether it is worth having.

The platform's existing detector (anomaly.py) is a robust z-score per sensor.
It knows nothing about context: a pump that speeds up vibrates more, and a
z-score cannot tell that from a failing bearing. This module trains a small
PyTorch model of what a healthy pump's vibration and bearing temperature
should be given its recent speeds, and raises an alarm when the readings
run above that for several steps in a row.

Three detectors are compared on the same held-out simulated runs:

    robust z-score    the existing detector, on a trailing window, no context
    linear fit        vibration and temperature each against current speed, least squares:
                      the simplest model with context
    linear, history   vibration and temperature from the last WINDOW speeds and their squares,
                      least squares: the same information the network gets, no network
    GRU               this module's network, vibration and temperature from the last WINDOW speeds

The two linear fits are there on purpose. The first shows what context is
worth. The second shows what the network is worth once a plain model has
the same history: if it does as well, the network is not earning its keep
on this data, and the report says so, per kind of fault.

Everything is simulated (plant_sim.py). Two faults are tested: a bearing
that heats and vibrates more as it degrades, and a loss of cooling that
shows only in temperature, which lags speed by several minutes. Scores here say how the detectors compare
on that simulator. They are not evidence about real bearings.

A detector's output is advice for a person. It is never an input to the
action gate and never an actuator command.

Run it:  python telemetry_model.py        (trains in a few seconds on CPU, writes reports/telemetry_model.json)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from action_gate import ActionGate
from anomaly import ROBUST_Z_THRESHOLD, ContextModel
from controllers import BaselineController
from plant_sim import Plant, Scenario

REPORT_DIR = Path("reports")
WINDOW = 12                 # steps of speed history the network sees
STEPS = 240
CONSECUTIVE = 3             # an alarm needs this many steps in a row over the threshold
FALSE_ALARM_TARGET = 0.02   # share of healthy validation runs allowed to alarm when the threshold is set
TRAILING = 60               # readings the z-score looks back over
SPLITS = {"train": 60, "validation": 40, "test_healthy": 100, "test_fault": 100}


@dataclass(frozen=True)
class Run:
    """One pump over one simulated run: what the sensors said, and when (if ever) its bearing started to fail."""

    speeds: list[float]
    vibration: list[float]
    temperature: list[float]
    onset: int | None
    kind: str = "healthy"


FAULT_KINDS = ("bearing", "cooling")


def _scenario(rng: random.Random, name: str, fault: str | None) -> tuple[Scenario, int | None, int]:
    base, swing, period, phase = rng.uniform(1.4, 3.0), rng.uniform(0.2, 0.9), rng.uniform(12, 40), rng.uniform(0, 6.28)
    step_at, step_size = rng.randrange(40, 200), rng.uniform(-0.8, 0.8)

    def inflow(step: int) -> float:
        return max(0.3, min(3.9, base + swing * math.sin(step / period + phase) + (step_size if step >= step_at else 0.0)))

    if not fault:
        return Scenario(name, steps=STEPS, inflow=inflow), None, 0
    onset, length, severity, pump = rng.randrange(60, 150), rng.randrange(40, 90), rng.uniform(0.4, 1.0), 0

    def bearing(step: int) -> tuple[float, float]:
        level = 0.0 if step < onset else min(severity, severity * (step - onset) / length)
        return (level, 0.0)

    if fault == "cooling":
        return Scenario(name, steps=STEPS, inflow=inflow, cooling_fault=bearing), onset, pump
    return Scenario(name, steps=STEPS, inflow=inflow, bearing_fault=bearing), onset, pump


def generate(count: int, *, fault: str | None, seed: str) -> list[Run]:
    """Simulated runs of the duty pump under the baseline controller and the action gate."""
    runs = []
    for i in range(count):
        rng = random.Random(f"telemetry:{seed}:{i}")
        scenario, onset, pump = _scenario(rng, f"{seed}-{i}", fault)
        plant, gate, controller = Plant(scenario, seed=i), ActionGate(), BaselineController()
        speeds, vibration, temperature = [], [], []
        for _ in range(STEPS):
            obs = plant.observe()
            speeds.append(obs.pump_speeds[pump]); vibration.append(obs.vibrations[pump]); temperature.append(obs.temps[pump])  # noqa: E702
            plant.apply(gate.decide(controller.act(obs), obs).applied)
        runs.append(Run(speeds, vibration, temperature, onset, fault or "healthy"))
    return runs


def _first_alarm(over: list[bool]) -> int | None:
    """The step at which `CONSECUTIVE` over-threshold steps in a row is first reached."""
    streak = 0
    for step, flag in enumerate(over):
        streak = streak + 1 if flag else 0
        if streak >= CONSECUTIVE:
            return step
    return None


# ---------------------------------------------------------------------------
# Detectors: each turns a run into one score per step, higher meaning less normal
# ---------------------------------------------------------------------------


def robust_z_scores(run: Run) -> list[float]:
    """The existing method, made causal: each reading against the median and MAD of the TRAILING readings before it."""
    scores = []
    for step, value in enumerate(run.vibration):
        past = run.vibration[max(0, step - TRAILING):step]
        if len(past) < 8:
            scores.append(0.0)
            continue
        median = statistics.median(past)
        mad = statistics.median(abs(v - median) for v in past)
        scores.append(0.0 if mad == 0 else 0.6745 * (value - median) / mad)
    return scores


def _least_squares(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    var = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / var if var else 0.0
    intercept = mean_y - slope * mean_x
    return slope, intercept, statistics.pstdev(y - intercept - slope * x for x, y in zip(xs, ys)) or 1.0


@dataclass
class LinearDetector:
    """Vibration and temperature each as a straight line in current speed. It has context but no memory."""

    vibration: tuple[float, float, float] = (0.0, 0.0, 1.0)
    temperature: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def fit(self, runs: list[Run]) -> "LinearDetector":
        xs = [s for r in runs for s in r.speeds]
        self.vibration = _least_squares(xs, [v for r in runs for v in r.vibration])
        self.temperature = _least_squares(xs, [t for r in runs for t in r.temperature])
        return self

    def scores(self, run: Run) -> list[float]:
        out = []
        for speed, vib, temp in zip(run.speeds, run.vibration, run.temperature):
            residuals = [(value - intercept - slope * speed) / sigma
                         for value, (slope, intercept, sigma) in ((vib, self.vibration), (temp, self.temperature))]
            out.append(max(residuals))
        return out


class LaggedLinearDetector:
    """The platform's own context detector (anomaly.ContextModel), scored here exactly as it would be used:
    least squares on the last WINDOW speeds and their squares, everything the network sees, with no network."""

    def __init__(self) -> None:
        # What each signal can physically read. A value outside these is a failed sensor, not a reading.
        limits = {"speed": (0.0, 1.0), "vibration": (0.0, 25.0), "temperature": (-40.0, 250.0)}
        self.model = ContextModel(driver="speed", targets=("vibration", "temperature"), limits=limits, window=WINDOW, consecutive=CONSECUTIVE)

    @staticmethod
    def _series(run: Run) -> dict[str, list[float]]:
        return {"speed": run.speeds, "vibration": run.vibration, "temperature": run.temperature}

    def fit(self, train: list[Run], validation: list[Run]) -> "LaggedLinearDetector":
        self.model.fit([self._series(r) for r in train], [self._series(r) for r in validation])
        return self

    def scores(self, run: Run) -> list[float]:
        # For the like-for-like comparison every detector must give a number at every step, so a step the
        # model declines to judge counts as "nothing seen". On these runs that is only the first WINDOW - 1 steps:
        # no run here is driven outside the training range (checked in the tests).
        return [0.0 if score is None else score for score in self.model.scores(self._series(run))]


class GRUDetector:
    """Predicts a healthy pump's vibration and bearing temperature from its last WINDOW speeds."""

    def __init__(self, hidden: int = 16, epochs: int = 12, seed: int = 0) -> None:
        import torch

        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self._torch = torch
        self.gru = torch.nn.GRU(input_size=1, hidden_size=hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 2)
        self.epochs, self.seed = epochs, seed
        self.mean = torch.zeros(2)
        self.scale = torch.ones(2)
        self.sigma = torch.ones(2)
        self.losses: list[float] = []

    def _windows(self, runs: list[Run]) -> tuple[Any, Any]:
        torch = self._torch
        xs = [r.speeds[t - WINDOW + 1:t + 1] for r in runs for t in range(WINDOW - 1, len(r.speeds))]
        ys = [(r.vibration[t], r.temperature[t]) for r in runs for t in range(WINDOW - 1, len(r.speeds))]
        return torch.tensor(xs, dtype=torch.float32).unsqueeze(-1), torch.tensor(ys, dtype=torch.float32)

    def _predict(self, x: Any) -> Any:
        _, hidden = self.gru(x)
        return self.head(hidden[-1])

    def fit(self, train: list[Run], validation: list[Run]) -> "GRUDetector":
        torch = self._torch
        x, y = self._windows(train)
        self.mean, self.scale = y.mean(0), y.std(0)
        target = (y - self.mean) / self.scale
        optimiser = torch.optim.Adam([*self.gru.parameters(), *self.head.parameters()], lr=0.01)
        order = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            total = 0.0
            for batch in torch.randperm(len(x), generator=order).split(256):
                optimiser.zero_grad()
                loss = torch.nn.functional.mse_loss(self._predict(x[batch]), target[batch])
                loss.backward()
                optimiser.step()
                total += loss.item() * len(batch)
            self.losses.append(total / len(x))
        with torch.no_grad():                       # residual spread on healthy runs the network did not train on
            vx, vy = self._windows(validation)
            self.sigma = ((vy - self.mean) / self.scale - self._predict(vx)).std(0)
        return self

    def scores(self, run: Run) -> list[float]:
        torch = self._torch
        with torch.no_grad():
            x, y = self._windows([run])
            residual = (((y - self.mean) / self.scale) - self._predict(x)) / self.sigma
            worst = residual.max(dim=1).values.tolist()      # only "higher than a healthy pump would be" counts
        return [0.0] * (WINDOW - 1) + worst


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def threshold_for(score_runs: list[list[float]], target: float = FALSE_ALARM_TARGET) -> float:
    """The lowest threshold at which no more than `target` of these healthy runs would alarm. With the 40
    validation runs used here a 2% allowance rounds down to no runs, so the threshold is the highest score any
    healthy validation run sustained."""
    peaks = sorted(max(min(scores[t - CONSECUTIVE + 1:t + 1]) for t in range(CONSECUTIVE - 1, len(scores))) for scores in score_runs)
    allowed = int(target * len(peaks))
    return peaks[len(peaks) - 1 - allowed] + 1e-9


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = passed / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return (max(0.0, centre - half), min(1.0, centre + half))


def score_detector(name: str, scorer: Any, threshold: float, healthy: list[Run], faulty: list[Run]) -> dict[str, Any]:
    false_alarms = sum(_first_alarm([s > threshold for s in scorer(run)]) is not None for run in healthy)
    detected, early, delays, hits = 0, 0, [], []
    for run in faulty:
        alarm = _first_alarm([s > threshold for s in scorer(run)])
        hits.append(alarm is not None and alarm >= run.onset)
        if alarm is None:
            continue
        if alarm < run.onset:                     # an alarm before the fault began is a false alarm, not a detection
            early += 1
            continue
        detected += 1
        delays.append(alarm - run.onset)
    low, high = wilson(detected, len(faulty))
    fa_low, fa_high = wilson(false_alarms, len(healthy))
    return {"detector": name, "threshold": round(threshold, 3), "detected": detected, "faults": len(faulty),
            "detection_rate": round(detected / len(faulty), 3), "detection_interval": [round(low, 3), round(high, 3)],
            "alarms_before_onset": early, "false_alarms": false_alarms, "healthy_runs": len(healthy),
            "false_alarm_rate": round(false_alarms / len(healthy), 3) if healthy else None, "false_alarm_interval": [round(fa_low, 3), round(fa_high, 3)],
            "median_delay_steps": statistics.median(delays) if delays else None, "_hits": hits}


def paired_p(only_first: int, only_second: int) -> float:
    """Exact two-sided sign test on the runs where two detectors disagree."""
    n, k = only_first + only_second, min(only_first, only_second)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def run(sizes: dict[str, int] | None = None, *, epochs: int = 12) -> dict[str, Any]:
    sizes = {**SPLITS, **(sizes or {})}
    train, validation = generate(sizes["train"], fault=None, seed="train"), generate(sizes["validation"], fault=None, seed="validation")
    healthy = generate(sizes["test_healthy"], fault=None, seed="test-healthy")
    faulty = {kind: generate(sizes["test_fault"], fault=kind, seed=f"test-{kind}") for kind in FAULT_KINDS}
    linear = LinearDetector().fit(train)
    lagged = LaggedLinearDetector().fit(train, validation)
    try:
        gru: GRUDetector | None = GRUDetector(epochs=epochs).fit(train, validation)
    except ImportError:                              # PyTorch is only needed for the comparison, never for the detector
        gru = None
    # Every threshold is set the same way, on healthy validation runs, so the comparison is like for like.
    # The z-score is also shown at its usual fixed cut-off, because that is how the platform runs it today.
    detectors = [
        ("robust z-score at 3.5 (as deployed)", robust_z_scores, ROBUST_Z_THRESHOLD),
        ("robust z-score", robust_z_scores, threshold_for([robust_z_scores(r) for r in validation])),
        ("linear fit on speed", linear.scores, threshold_for([linear.scores(r) for r in validation])),
        ("linear fit on speed history", lagged.scores, threshold_for([lagged.scores(r) for r in validation])),
    ]
    if gru is not None:
        detectors.append(("GRU on speed history", gru.scores, threshold_for([gru.scores(r) for r in validation])))
    rows = [{"fault": kind, **score_detector(name, scorer, threshold, healthy, runs)}
            for kind, runs in faulty.items() for name, scorer, threshold in detectors]
    verdicts = {}
    for kind in FAULT_KINDS:
        by = {r["detector"]: r for r in rows if r["fault"] == kind}
        if gru is None:
            verdicts[kind] = "not compared: PyTorch is not installed, so the network was not trained"
            continue
        g, l = by["GRU on speed history"], by["linear fit on speed history"]
        only_g = sum(a and not b for a, b in zip(g["_hits"], l["_hits"]))
        only_l = sum(b and not a for a, b in zip(g["_hits"], l["_hits"]))
        p = paired_p(only_g, only_l)
        counts = f"{g['detected']} against {l['detected']} of {g['faults']}; on the same runs {only_g} only the network caught, {only_l} only the linear fit, p = {p:.3f}"
        if p < 0.05:
            verdicts[kind] = f"the {'network' if only_g > only_l else 'linear fit'} detects more ({counts})"
        else:
            g_delay, l_delay = g["median_delay_steps"], l["median_delay_steps"]
            quicker = "" if g_delay is None or l_delay is None or g_delay == l_delay else (
                f". The {'network' if g_delay < l_delay else 'linear fit'} raises the alarm sooner (median {min(g_delay, l_delay):g} against "
                f"{max(g_delay, l_delay):g} steps after onset)")
            verdicts[kind] = f"no demonstrated difference in how many are detected ({counts}){quicker}"
    for row in rows:
        row.pop("_hits")
    return {"note": "Simulated data. A comparison of detectors on one simulator, not evidence about real bearings.",
            "sizes": sizes, "training_loss": [round(v, 4) for v in gru.losses] if gru else None, "results": rows, "network_against_linear_fit_on_the_same_history": verdicts}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the telemetry model")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args(argv)
    report = run(epochs=args.epochs)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "telemetry_model.json").write_text(json.dumps(report, indent=2))
    print("SIMULATED DATA: a comparison of detectors on one simulator, not evidence about real bearings.\n")
    for kind in FAULT_KINDS:
        print(f"{kind + ' fault':38} {'detected':>10} {'95% interval':>14} {'false alarms':>13} {'early':>6} {'median delay':>13}")
        for row in report["results"]:
            if row["fault"] != kind:
                continue
            low, high = row["detection_interval"]
            print(f"  {row['detector']:36} {row['detected']:>4}/{row['faults']:<5} {f'{low:.0%} to {high:.0%}':>14} "
                  f"{row['false_alarms']:>6}/{row['healthy_runs']:<6} {row['alarms_before_onset']:>6} {str(row['median_delay_steps']):>13}")
        print(f"  Network against a linear fit on the same history: {report['network_against_linear_fit_on_the_same_history'][kind]}.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
