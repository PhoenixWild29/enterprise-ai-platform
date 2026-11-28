"""anomaly.py - Classical anomaly detection for sensor readings.

High-frequency telemetry is a statistics problem, not a language problem.
The language model never judges whether a reading is abnormal; it only cites
the result. Two detectors live here, both deterministic and explainable:

    robust_z_anomalies   a robust z-score (median and MAD) per sensor. It needs
                         nothing but the readings, and it knows nothing about
                         context: a pump that speeds up vibrates more, and this
                         cannot tell that from a failing bearing.
    ContextModel         what a healthy machine's readings should be, given the
                         recent history of what is driving it (a pump's last
                         few speeds), fitted by least squares. An alarm is
                         readings running above that for several steps.

ContextModel is the detector to use where a driving signal is recorded. On
the simulated pump station it finds 99 and 100 of 100 faults with no false
alarms, where the z-score finds 6 and 0, and a neural network given the same
history does no better (telemetry_model.py runs that comparison). It is pure
Python: nothing to install and nothing to train beyond one least-squares fit.

It is not wired into the flag_anomalies tool. The warehouse telemetry in
this prototype has no column for what drives each sensor, and a context
model without context is the z-score again.
"""

import numbers
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

ROBUST_Z_THRESHOLD = 3.5  # Iglewicz and Hoaglin's recommended cut-off for the modified z-score
MIN_READINGS = 8
_MAD_SCALE = 0.6745


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def robust_z_anomalies(
    rows: list[dict[str, Any]],
    value_column: str = "VALUE",
    sensor_column: str = "SENSOR_ID",
    time_column: str = "READING_TS",
    threshold: float = ROBUST_Z_THRESHOLD,
) -> dict[str, Any]:
    """Flag readings whose modified z-score exceeds the threshold, per sensor.
    Sensors with too few readings or no spread are reported as not assessed
    rather than as normal."""
    by_sensor: dict[str, list[tuple[Any, float]]] = defaultdict(list)
    for row in rows:
        value = _number(row.get(value_column))
        if value is not None:
            by_sensor[str(row.get(sensor_column, "all"))].append((row.get(time_column), value))

    anomalies: list[dict[str, Any]] = []
    not_assessed: list[str] = []
    for sensor, readings in sorted(by_sensor.items()):
        values = [v for _, v in readings]
        if len(values) < MIN_READINGS:
            not_assessed.append(sensor)
            continue
        median = statistics.median(values)
        mad = statistics.median(abs(v - median) for v in values)
        if mad == 0:
            not_assessed.append(sensor)
            continue
        for timestamp, value in readings:
            z = _MAD_SCALE * (value - median) / mad
            if abs(z) > threshold:
                anomalies.append({"sensor": sensor, "time": timestamp, "value": value, "median": median, "robust_z": round(z, 2)})
    return {
        "method": "modified z-score (median and MAD) per sensor",
        "threshold": threshold,
        "readings_scanned": sum(len(r) for r in by_sensor.values()),
        "sensors_not_assessed": not_assessed,
        "anomalies": sorted(anomalies, key=lambda a: -abs(a["robust_z"])),
    }


# ---------------------------------------------------------------------------
# Readings in context
# ---------------------------------------------------------------------------

type Series = dict[str, list[float]]   # one run of one machine: equal-length lists by signal name
MAX_HEALTHY_PEAK = 25.0                # spreads above the model that no healthy run sustains
RARE = 0.05                            # a value seen in fewer readings than this, and far from the rest, may be an error code
CODE_RATIO = 100.0                     # how many times the typical error away a reading must be to be called one


def _solve(matrix: list[list[float]], columns: list[list[float]]) -> list[list[float]]:
    """Solve `matrix x = column` for each column, by Gaussian elimination with partial pivoting."""
    n = len(matrix)
    rows = [list(matrix[i]) + [column[i] for column in columns] for i in range(n)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: abs(rows[r][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        if abs(rows[i][i]) < 1e-300:
            raise ValueError("The readings do not determine a model: the driving signal never varies.")
        for r in range(i + 1, n):
            factor = rows[r][i] / rows[i][i]
            if factor:
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[i])]
    solutions = []
    for k in range(len(columns)):
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            x[i] = (rows[i][n + k] - sum(rows[i][j] * x[j] for j in range(i + 1, n))) / rows[i][i]
        solutions.append(x)
    return solutions


@dataclass
class ContextModel:
    """Healthy readings as a function of the last `window` values of a driving signal and their squares.

    fit        least squares on healthy runs, then the spread of its own error on healthy runs it did not see
    scores     per step, how far the worst reading runs ABOVE what a healthy machine would show, in those spreads
    calibrate  the threshold no healthy run reaches for `consecutive` steps in a row
    scan       where a run first stays over the threshold for `consecutive` steps, how much of the run was
               judged, and whether an alarm was possible at all
    first_alarm   the step of the first alarm, or None for a run that was judged throughout and stayed quiet

    "No alarm" must never be mistaken for "healthy", so it will not do these quietly:
      - Score a reading that is missing or not a number. A dead sensor would otherwise look exactly like a
        healthy one, so it raises and names the signal and the step. Text is not a number, even "3.2".
      - Judge a machine driven outside the range it was fitted on. The fit says nothing there, so those steps
        are reported as not assessed instead of being scored.
      - Report a run too short to raise an alarm, or with stretches it could not judge, as quiet. `scan` says
        so in its result, and `first_alarm` raises instead of returning None.
      - Be fitted on a driving signal that never varies, or fitted or calibrated on readings that include a
        sensor's error code. One 9999 among the healthy readings is enough to blind the detector.

    What it cannot catch, and so still relies on the data being what it is said to be:
      - An error code repeated on more than about one reading in twenty of the healthy data is not
        recognised as one. It is fitted as if it were real, and the detector can then miss every fault
        without saying so. Checking the healthy data is still somebody's job.
      - A wrong value that sits within about a hundred times the usual noise of what the model expects.
      - A fault confined to the first `window - 1` readings of a run.
      - A reading that runs low.
    And one thing it does that may surprise: a genuine reading that is rare (under one in twenty) and more
    than about a hundred times the usual noise from the model is refused as an error code.

    Only "higher than healthy" counts. Lower readings are not treated as faults; a detector for those would
    score the other tail.
    """

    driver: str
    targets: tuple[str, ...]
    window: int = 12
    consecutive: int = 3
    weights: dict[str, list[float]] = field(default_factory=dict)
    sigma: dict[str, float] = field(default_factory=dict)
    threshold: float | None = None
    driver_range: tuple[float, float] | None = None
    calibrated_on: int = 0   # healthy runs that could be scored and so contributed to the threshold

    def __post_init__(self) -> None:
        whole = all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in (self.window, self.consecutive))
        named = isinstance(self.targets, (tuple, list)) and self.targets and all(isinstance(t, str) for t in self.targets)
        if not whole or not named or self.driver in self.targets:
            raise ValueError("A context model needs a whole-number window and streak of at least 1, and at least one target signal, "
                             "given as a tuple of names, that is not the driving signal itself.")

    # -- input checking ----------------------------------------------------------------

    def _checked(self, run: Series, what: str) -> Series:
        """The run, or a ValueError saying exactly what is wrong with it."""
        names = (self.driver, *self.targets)
        missing = [name for name in names if not isinstance(run, dict) or name not in run]
        if missing:
            raise ValueError(f"A {what} run has no '{missing[0]}' signal.")
        length, clean = len(run[self.driver]), {}
        for name in names:
            if len(run[name]) != length:
                raise ValueError(f"In a {what} run '{name}' has {len(run[name])} readings and '{self.driver}' has {length}.")
            values = []
            for step, value in enumerate(run[name]):
                # A number, and nothing that merely converts to one: text, bytes and true/false are refused.
                real = isinstance(value, numbers.Real) and not isinstance(value, bool) and type(value).__name__ != "bool_"
                if not real or _number(value) is None:
                    raise ValueError(f"In a {what} run '{name}' has no usable reading at step {step}. A missing reading cannot be scored as healthy.")
                values.append(float(value))
            clean[name] = values
        return clean

    def _refuse_wild_driver(self, runs: list[Series], what: str) -> None:
        """An error code in the driving signal would stretch the fitted range to include it, which switches
        off the out-of-range guard. Values far beyond where nearly all the others lie are refused, as long as
        they are rare enough (under RARE of the readings) to be a fault and not a second way of running."""
        values = sorted(v for run in runs for v in run[self.driver])
        cut = int(len(values) * RARE)
        low, high = values[cut], values[-1 - cut]
        reach = 50.0 * max(high - low, 1e-6 * max(1.0, abs(high)))
        far = [(i, step, v) for i, run in enumerate(runs) for step, v in enumerate(run[self.driver]) if v > high + reach or v < low - reach]
        if far:
            i, step, v = far[0]
            raise ValueError(f"In {what} run {i} '{self.driver}' reads {v:g} at step {step}, far outside the other readings "
                             f"({low:g} to {high:g}). It looks like an error code. Remove it before fitting.")

    def _refuse_error_codes(self, name: str, errors: list[float], where: list[tuple[int, int]], what: str) -> None:
        """A sensor's error code (9999, 65535) is a finite number, so it passes every other check, and among
        the healthy readings it inflates the model's error until nothing looks abnormal.

        `errors` are each reading's distance from a model fitted WITHOUT the least typical RARE of the
        readings, so the codes cannot bend the yardstick they are measured against. A reading is refused
        when it stands more than CODE_RATIO times the typical error of the rest away from that model.

        Judging by the model's error, not the raw values, leaves ordinary data alone: a machine that idles
        most of the time, or runs at two settings, is explained by its driving signal or is common enough to
        count as typical. Rare sensor spikes a few dozen times the usual noise are also left alone."""
        ranked = sorted(range(len(errors)), key=lambda k: abs(errors[k]))
        kept = ranked[:max(1, len(ranked) - int(len(ranked) * RARE))]
        typical = (sum(errors[k] ** 2 for k in kept) / len(kept)) ** 0.5
        worst = ranked[-1]
        if abs(errors[worst]) > CODE_RATIO * max(typical, 1e-9):
            run, step = where[worst]
            raise ValueError(f"In {what} run {run} '{name}' at step {step} is {abs(errors[worst]) / max(typical, 1e-9):.0f} times further from "
                             f"what the other readings imply than they are from each other. It looks like an error code. Remove it before fitting.")

    def _features(self, history: list[float]) -> list[float]:
        return [*history, *(v * v for v in history), 1.0]

    def _rows(self, runs: list[Series], what: str) -> tuple[list[list[float]], dict[str, list[float]]]:
        features: list[list[float]] = []
        readings: dict[str, list[float]] = {name: [] for name in self.targets}
        for run in runs:
            drive = run[self.driver]
            for t in range(self.window - 1, len(drive)):
                features.append(self._features(drive[t - self.window + 1:t + 1]))
                for name in self.targets:
                    readings[name].append(run[name][t])
        return features, readings

    def _where(self, runs: list[Series]) -> list[tuple[int, int]]:
        return [(i, t) for i, run in enumerate(runs) for t in range(self.window - 1, len(run[self.driver]))]

    # -- fitting -----------------------------------------------------------------------

    def fit(self, healthy: list[Series], held_out: list[Series]) -> "ContextModel":
        healthy = [self._checked(run, "training") for run in healthy]
        held_out = [self._checked(run, "held-out") for run in held_out]
        features, readings = self._rows(healthy, "training")
        if len(features) < 10 * (2 * self.window + 1):
            raise ValueError("Too few healthy readings to fit a model.")
        check_features, check_readings = self._rows(held_out, "held-out")
        if len(check_features) < 30:
            raise ValueError("Too few held-out healthy readings to measure the model's error.")
        self._refuse_wild_driver(healthy, "training")
        self._refuse_wild_driver(held_out, "held-out")
        drive = [value for run in healthy for value in run[self.driver]]
        low, high = min(drive), max(drive)
        if high - low < 1e-3 * max(1.0, abs(high)):
            raise ValueError("The driving signal never varies in the training runs, so they determine no model.")
        self.driver_range = (low, high)
        size = len(features[0])
        gram = [[0.0] * size for _ in range(size)]
        moments = {name: [0.0] * size for name in self.targets}
        for index, row in enumerate(features):
            for i, a in enumerate(row):
                if a:
                    line = gram[i]
                    for j in range(i, size):
                        line[j] += a * row[j]
                    for name in self.targets:
                        moments[name][i] += a * readings[name][index]
        for i in range(size):
            for j in range(i):
                gram[i][j] = gram[j][i]
        # A machine held at one speed for a while makes its lagged speeds nearly identical, so the fit is steadied
        # with a very small penalty on the size of the coefficients. It changes predictions by far less than sensor noise.
        ridge = 1e-8 * sum(gram[i][i] for i in range(size)) / size
        for i in range(size - 1):
            gram[i][i] += ridge
        solved = _solve(gram, [moments[name] for name in self.targets])
        self.weights = dict(zip(self.targets, solved))

        def distances(weights: list[float], rows: list[list[float]], values: list[float]) -> list[float]:
            return [value - sum(w * f for w, f in zip(weights, row)) for row, value in zip(rows, values)]

        for name in self.targets:
            # Look for error codes against a model that has not seen the least typical readings: take out the
            # worst RARE of the rows from the sums, solve again, and measure every reading against that.
            first = distances(self.weights[name], features, readings[name])
            dropped = sorted(range(len(first)), key=lambda k: abs(first[k]))[len(first) - int(len(first) * RARE):]
            trimmed, trimmed_moments = [list(line) for line in gram], list(moments[name])
            for k in dropped:
                row = features[k]
                for i, a in enumerate(row):
                    if a:
                        line = trimmed[i]
                        for j, b in enumerate(row):
                            line[j] -= a * b
                        trimmed_moments[i] -= a * readings[name][k]
            clean = _solve(trimmed, [trimmed_moments])[0]
            self._refuse_error_codes(name, distances(clean, features, readings[name]), self._where(healthy), "training")
            self._refuse_error_codes(name, distances(clean, check_features, check_readings[name]), self._where(held_out), "held-out")
            errors = distances(self.weights[name], check_features, check_readings[name])
            scale = max(1.0, max(abs(v) for v in check_readings[name]))
            self.sigma[name] = max(statistics.pstdev(errors), 1e-6 * scale)   # a floor, so a perfectly steady signal cannot make every blip infinite
        return self

    # -- scoring -----------------------------------------------------------------------

    def _assessable(self, history: list[float]) -> bool:
        low, high = self.driver_range or (float("-inf"), float("inf"))
        margin = 0.1 * (high - low)
        return low - margin <= min(history) and max(history) <= high + margin

    def scores(self, run: Series) -> list[float | None]:
        """One score per reading. None where the machine cannot be judged: before a full window of history,
        or while it is being driven outside the range the model was fitted on."""
        if not self.weights:
            raise ValueError("Fit the model first.")
        run = self._checked(run, "scored")
        drive = run[self.driver]
        out: list[float | None] = [None] * min(self.window - 1, len(drive))
        for t in range(self.window - 1, len(drive)):
            history = drive[t - self.window + 1:t + 1]
            if not self._assessable(history):
                out.append(None)
                continue
            row = self._features(history)
            out.append(max((run[name][t] - sum(w * f for w, f in zip(self.weights[name], row))) / self.sigma[name] for name in self.targets))
        return out

    def _sustained_peak(self, scores: list[float | None]) -> float | None:
        k, best = self.consecutive, None
        for t in range(k - 1, len(scores)):
            span = scores[t - k + 1:t + 1]
            if all(v is not None for v in span):
                low = min(span)  # type: ignore[type-var]
                best = low if best is None or low > best else best
        return best

    def calibrate(self, healthy: list[Series]) -> "ContextModel":
        """Set the threshold just above the highest score any of these healthy runs sustained. The false-alarm
        rate this buys is only as good as the number of runs: a handful gives a threshold that healthy runs
        will cross. Use dozens, and check the rate on healthy runs that were not used here."""
        peaks = [peak for run in healthy if (peak := self._sustained_peak(self.scores(run))) is not None]
        if not peaks:
            raise ValueError("Calibration needs healthy runs long enough, and inside the fitted range, to be scored.")
        typical = statistics.median(peaks)
        if max(peaks) > MAX_HEALTHY_PEAK or (len(peaks) >= 5 and typical > 0 and max(peaks) > 10.0 * typical):
            # A healthy run does not sit dozens of spreads above the model. Taking it at its word would set a
            # threshold no fault could reach, and the detector would then report every faulty run as quiet.
            raise ValueError(f"Calibration run {peaks.index(max(peaks))} of those that could be scored sustains {max(peaks):.3g} spreads above "
                             f"what the model expects, where a typical healthy run here sustains {typical:.3g}. It is not healthy, or it "
                             "holds an error code. Remove it before calibrating.")
        self.threshold = max(peaks) + 1e-9 * max(1.0, abs(max(peaks)))
        self.calibrated_on = len(peaks)   # runs that could not be scored at all are not counted; compare with len(healthy)
        return self

    def scan(self, run: Series) -> dict[str, Any]:
        """Where the run first stays over the threshold, how much of it could be judged, and whether an alarm
        was possible at all. `conclusive` is False whenever "no alarm" would not mean "looked healthy after
        warm-up". The first `window - 1` readings of any run can never be judged, because the model needs that
        much history; they are counted in `warm_up_steps`, and a fault confined to them is not seen."""
        if self.threshold is None:
            raise ValueError("Calibrate the model first.")
        scores, streak, judged_run, could_alarm, alarm = self.scores(run), 0, 0, False, None
        for step, score in enumerate(scores):
            judged_run = judged_run + 1 if score is not None else 0
            could_alarm = could_alarm or judged_run >= self.consecutive
            streak = streak + 1 if score is not None and score > self.threshold else 0
            if streak >= self.consecutive and alarm is None:
                alarm = step
        judged = sum(score is not None for score in scores)
        unjudged = [step for step, score in enumerate(scores) if score is None and step >= self.window - 1]
        notes = []
        if not could_alarm:
            notes.append(f"No stretch of {self.consecutive} judged steps in a row: this run could not have raised an alarm. It needs at least "
                         f"{self.window + self.consecutive - 1} readings inside the fitted range.")
        if unjudged:
            notes.append(f"{len(unjudged)} step(s) were outside the range of the driving signal the model was fitted on and were not judged. "
                         "No alarm there does not mean healthy.")
        return {"first_alarm": alarm, "steps": len(scores), "judged_steps": judged, "not_assessed_steps": unjudged,
                "warm_up_steps": min(self.window - 1, len(scores)),
                "conclusive": alarm is not None or (could_alarm and not unjudged), "note": " ".join(notes)}

    def first_alarm(self, run: Series) -> int | None:
        """The step of the first alarm, or None for a run that was judged throughout after warm-up and stayed quiet. If there
        was no alarm and part of the run could not be judged, that is not a clean bill of health, so this
        raises instead of returning None. Use `scan` to see what was and was not judged."""
        report = self.scan(run)
        if not report["conclusive"]:
            raise ValueError(f"No alarm, but the run was not fully judged. {report['note']}")
        return report["first_alarm"]
