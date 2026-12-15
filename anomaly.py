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
alarms, where the z-score finds 6 and 0, with no demonstrated difference
from a neural network given the same history (telemetry_model.py runs that
comparison). It is pure
Python: nothing to install and nothing to train beyond one least-squares fit.

The flag_anomalies tool uses both. A machine's driving signal is just another
sensor in the telemetry table (a pump's speed is one more SENSOR_ID), so a
Baseline names the driving sensor and the target sensors of one machine and
carries a ContextModel fitted on that machine's healthy history. Readings of
a machine with a baseline are judged against it by `baseline_scan`; every
other reading gets the z-score. The tool takes no arguments, so the language
model cannot name a detector; it can only fetch too little, and a fetch that
leaves out what a baseline needs is reported as such, never as healthy.
"""

import json
import numbers
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

ROBUST_Z_THRESHOLD = 3.5  # Iglewicz and Hoaglin's recommended cut-off for the modified z-score
MIN_READINGS = 8
_MAD_SCALE = 0.6745


def _plain(text: Any) -> bool:
    """Text that takes exactly as much room in a report as it has characters: not blank, not padded, every character
    printable, and no quote or backslash, which JSON would have to escape. Any language is fine."""
    return isinstance(text, str) and bool(text) and text == text.strip() and text.isprintable() and not set(text) & {'"', "\\"}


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
        scores = [(timestamp, value, _MAD_SCALE * (value - median) / mad) for timestamp, value in readings] if mad else []
        if mad == 0 or not all(abs(z) < float("inf") for _, _, z in scores):
            # No spread, or numbers so large or so small that the arithmetic overflowed: not assessed, never "normal".
            not_assessed.append(sensor)
            continue
        for timestamp, value, z in scores:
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
      - Be fitted on a driving signal that never varies. That determines no model.
      - Take a value outside the range a signal can physically take as a reading. Every signal's range is
        declared in `limits`, and a value outside it (a sensor's 9999 or 65535, once or stuck for an hour)
        is refused wherever it appears: fitting, calibrating or scoring.

    The declared range is the whole defence against bad sensor values, on purpose. Earlier versions tried to
    guess error codes from the data, and every rule either missed a stuck code or refused ordinary data: a
    pump that idles, a sensor that spikes, a machine with fixed settings. A range is a fact about the sensor
    that somebody knows; a guess is not.

    What it cannot catch, and so still relies on the healthy data being what it is said to be:
      - A wrong value INSIDE the declared range, such as a sensor stuck at a plausible reading. The weak point
        is calibration: the threshold is the highest score any calibration run sustained, so one run with
        such a value for `consecutive` steps in a row sets a threshold above every fault, and the detector
        then misses them all without a word. Checking the healthy data, the calibration runs above all, is
        still somebody's job, and declaring tight ranges is the cheapest part of it.
      - A fault confined to the first `window - 1` readings of a run.
      - A reading that runs low.

    Only "higher than healthy" counts. Lower readings are not treated as faults; a detector for those would
    score the other tail.
    """

    driver: str
    targets: tuple[str, ...]
    window: int = 12
    consecutive: int = 3
    weights: dict[str, list[float]] = field(default_factory=dict)
    sigma: dict[str, float] = field(default_factory=dict)
    limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    threshold: float | None = None
    driver_range: tuple[float, float] | None = None
    calibrated_on: int = 0   # healthy runs that could be scored and so contributed to the threshold

    def __post_init__(self) -> None:
        whole = all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in (self.window, self.consecutive))
        named = isinstance(self.targets, (tuple, list)) and self.targets and all(isinstance(t, str) for t in self.targets)
        if not whole or not named or self.driver in self.targets:
            raise ValueError("A context model needs a whole-number window and streak of at least 1, and at least one target signal, "
                             "given as a tuple of names, that is not the driving signal itself.")
        for name in (self.driver, *self.targets):
            bounds = self.limits.get(name) if isinstance(self.limits, dict) else None
            ok = (isinstance(bounds, (tuple, list)) and len(bounds) == 2
                  and all(isinstance(b, numbers.Real) and not isinstance(b, bool) and _number(b) is not None for b in bounds) and bounds[0] < bounds[1])
            if not ok:
                raise ValueError(f"Give the range '{name}' can physically take, as limits={{'{name}': (low, high)}}. Without it an error "
                                 "code such as 9999 cannot be told from a reading.")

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
                low, high = self.limits[name]
                if not low <= value <= high:
                    raise ValueError(f"In a {what} run '{name}' reads {float(value):g} at step {step}, outside the range it can take "
                                     f"({low:g} to {high:g}). That is an error code or a failed sensor, not a reading.")
                values.append(float(value))
            clean[name] = values
        return clean

    def _features(self, history: list[float]) -> list[float]:
        return [*history, *(v * v for v in history), 1.0]

    def _rows(self, runs: list[Series]) -> tuple[list[list[float]], dict[str, list[float]]]:
        features: list[list[float]] = []
        readings: dict[str, list[float]] = {name: [] for name in self.targets}
        for run in runs:
            drive = run[self.driver]
            for t in range(self.window - 1, len(drive)):
                features.append(self._features(drive[t - self.window + 1:t + 1]))
                for name in self.targets:
                    readings[name].append(run[name][t])
        return features, readings

    # -- fitting -----------------------------------------------------------------------

    def fit(self, healthy: list[Series], held_out: list[Series]) -> "ContextModel":
        healthy = [self._checked(run, "training") for run in healthy]
        held_out = [self._checked(run, "held-out") for run in held_out]
        features, readings = self._rows(healthy)
        if len(features) < 10 * (2 * self.window + 1):
            raise ValueError("Too few healthy readings to fit a model.")
        check_features, check_readings = self._rows(held_out)
        if len(check_features) < 30:
            raise ValueError("Too few held-out healthy readings to measure the model's error.")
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

        for name in self.targets:
            errors = [value - sum(w * f for w, f in zip(self.weights[name], row)) for row, value in zip(check_features, check_readings[name])]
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
            each = [(run[name][t] - sum(w * f for w, f in zip(self.weights[name], row))) / self.sigma[name] for name in self.targets]
            if any(_number(score) is None for score in each):
                raise ValueError("The model's weights do not give a finite score for every target. It cannot judge anything.")
            out.append(max(each))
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

    def by_target(self, run: Series, step: int) -> dict[str, float]:
        """Each target's own score at one judged step, so an alarm can say which sensor raised it."""
        run = self._checked(run, "scored")
        history = run[self.driver][step - self.window + 1:step + 1]
        if step < self.window - 1 or len(history) != self.window or not self._assessable(history):
            raise ValueError(f"Step {step} was not judged.")
        row = self._features(history)
        return {name: (run[name][step] - sum(w * f for w, f in zip(self.weights[name], row))) / self.sigma[name] for name in self.targets}

    # -- saving and loading ------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """A fitted and calibrated model as plain values, for a file an offline job writes and the service loads."""
        if not self.weights or self.threshold is None or self.driver_range is None:
            raise ValueError("Only a fitted and calibrated model can be saved.")
        return {"driver": self.driver, "targets": list(self.targets), "window": self.window, "consecutive": self.consecutive,
                "limits": {name: list(self.limits[name]) for name in (self.driver, *self.targets)},
                "weights": {name: list(values) for name, values in self.weights.items()}, "sigma": dict(self.sigma),
                "threshold": self.threshold, "driver_range": list(self.driver_range), "calibrated_on": self.calibrated_on}

    @classmethod
    def from_dict(cls, data: Any) -> "ContextModel":
        """The model `to_dict` wrote. Anything missing, misshapen or not a finite number is refused: a detector
        loaded half-right would stay quiet, and quiet is what a healthy machine looks like."""
        def finite(value: Any) -> bool:
            return isinstance(value, numbers.Real) and not isinstance(value, bool) and _number(value) is not None

        try:
            limits = {str(name): (bounds[0], bounds[1]) for name, bounds in data["limits"].items() if len(bounds) == 2}
            model = cls(driver=data["driver"], targets=tuple(data["targets"]), window=data["window"], consecutive=data["consecutive"], limits=limits)
            weights, sigma, low, high = data["weights"], data["sigma"], *data["driver_range"]
            names = (model.driver, *model.targets)
            if any(not _plain(n) or len(n) > MAX_NAME for n in names) or len(names) > MAX_SENSORS:
                raise ValueError(f"a sensor name is blank, padded with spaces, over {MAX_NAME} characters, or holds a quote, a backslash or "
                                 f"a character that does not print; or there are over {MAX_SENSORS} sensors")
            if len({n.casefold() for n in names}) != len(names):
                raise ValueError("two sensors have the same name (letter case ignored)")
            if set(weights) != set(model.targets) or set(sigma) != set(model.targets) or set(limits) != set(names):
                raise ValueError("the weights, spreads and limits must name exactly the model's sensors")
            shaped = all(isinstance(weights.get(name), list) and len(weights[name]) == 2 * model.window + 1 and all(map(finite, weights[name]))
                         and finite(sigma.get(name)) and sigma[name] > 0 for name in model.targets)
            counted = isinstance(data["calibrated_on"], int) and not isinstance(data["calibrated_on"], bool) and data["calibrated_on"] >= 1
            if not (shaped and finite(data["threshold"]) and finite(low) and finite(high) and low < high and counted):
                raise ValueError("a weight, spread, threshold or range is missing or not a finite number")
        except (KeyError, TypeError, IndexError, AttributeError, ValueError) as err:
            raise ValueError(f"Not a saved context model: {err}") from None
        model.weights = {name: [float(v) for v in weights[name]] for name in model.targets}
        model.sigma = {name: float(sigma[name]) for name in model.targets}
        model.threshold, model.driver_range, model.calibrated_on = float(data["threshold"]), (float(low), float(high)), data["calibrated_on"]
        return model

    def first_alarm(self, run: Series) -> int | None:
        """The step of the first alarm, or None for a run that was judged throughout after warm-up and stayed quiet. If there
        was no alarm and part of the run could not be judged, that is not a clean bill of health, so this
        raises instead of returning None. Use `scan` to see what was and was not judged."""
        report = self.scan(run)
        if not report["conclusive"]:
            raise ValueError(f"No alarm, but the run was not fully judged. {report['note']}")
        return report["first_alarm"]


# ---------------------------------------------------------------------------
# Baselines: a context model for one machine, applied to rows from the telemetry table
# ---------------------------------------------------------------------------

GOOD_QUALITY = "GOOD"
SPACING_TOLERANCE = 0.05  # share of the sampling interval two readings may be off by and still be consecutive
MAX_NOTE = 280
CUT_MARK = " [cut]"
MAX_NAME = 32             # characters in an equipment or sensor id
MAX_SOURCE = 160          # characters in a baseline's source line, which is repeated in every report
MAX_SENSORS = 7           # one driving sensor and up to six targets


@dataclass(frozen=True)
class Baseline:
    """One machine's healthy behaviour: a fitted and calibrated ContextModel whose signals are named by sensor id.

    `interval_seconds` is the sampling interval the model was fitted at. The model reads "the last 12 speeds",
    so readings at any other spacing are a different question and are not judged. `source` says where the
    healthy history came from and is repeated in every report, because a baseline is only as good as that."""

    equipment_id: str
    interval_seconds: float
    model: ContextModel
    source: str

    def __post_init__(self) -> None:
        spaced = isinstance(self.interval_seconds, numbers.Real) and not isinstance(self.interval_seconds, bool) and _number(self.interval_seconds) and self.interval_seconds > 0
        named = _plain(self.equipment_id) and _plain(self.source) and len(self.equipment_id) <= MAX_NAME and len(self.source) <= MAX_SOURCE
        if not (spaced and named and isinstance(self.model, ContextModel) and self.model.weights and self.model.threshold is not None):
            raise ValueError(f"A baseline needs an equipment id of at most {MAX_NAME} characters, where its healthy data came from in at most "
                             f"{MAX_SOURCE}, neither padded with spaces nor holding a quote, a backslash or a character that does not print, a sampling interval in seconds above zero, and a fitted and calibrated model.")

    @property
    def sensors(self) -> tuple[str, ...]:
        return (self.model.driver, *self.model.targets)

    def to_dict(self) -> dict[str, Any]:
        return {"equipment_id": self.equipment_id, "interval_seconds": self.interval_seconds, "source": self.source, "model": self.model.to_dict()}


def save_baselines(baselines: list[Baseline], path: str | Path) -> None:
    Path(path).write_text(json.dumps({"baselines": [b.to_dict() for b in baselines]}, indent=1, sort_keys=True) + "\n")


def load_baselines(path: str | Path) -> dict[str, Baseline]:
    """Baselines by equipment id. A file that cannot be read whole is an error, not an empty set: starting
    without a baseline somebody configured would quietly hand that machine back to the weaker detector."""
    try:
        entries = json.loads(Path(path).read_text())["baselines"]
        loaded = [Baseline(equipment_id=e["equipment_id"], interval_seconds=e["interval_seconds"], source=e["source"],
                           model=ContextModel.from_dict(e["model"])) for e in entries]
    except (OSError, KeyError, TypeError, ValueError) as err:
        raise ValueError(f"Cannot load baselines from {path}: {err}") from None
    if not loaded or len({b.equipment_id.casefold() for b in loaded}) != len(loaded):
        raise ValueError(f"Cannot load baselines from {path}: it holds no baseline, or two for the same equipment (letter case ignored).")
    return {b.equipment_id: b for b in loaded}


def _seconds(value: Any) -> float | None:
    """A reading's time as seconds, from a timestamp or ISO 8601 text. A bare number is refused: its unit is a guess."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    try:
        seconds = (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()
        _stamp(seconds)   # a time at the very edge of the calendar can be read and then not written back
    except (ValueError, OverflowError, OSError):
        return None
    return seconds


def _reading(value: Any) -> float | None:
    """A numeric reading as a float. Warehouses return DECIMAL columns as Decimal; text is never a reading."""
    return _number(value) if isinstance(value, (numbers.Real, Decimal)) and not isinstance(value, bool) else None


def _scan_machine(baseline: Baseline, rows: list[dict[str, Any]], columns: dict[str, str]) -> dict[str, Any]:
    model, sensors, interval = baseline.model, baseline.sensors, float(baseline.interval_seconds)
    report: dict[str, Any] = {"equipment": baseline.equipment_id, "driving_sensor": model.driver, "target_sensors": list(model.targets),
                              "baseline_source": baseline.source, "status": "not assessed", "readings": len(rows)}
    needed = ", ".join(columns[key] for key in ("equipment", "sensor", "time", "value", "quality"))

    def stop(note: str) -> dict[str, Any]:
        return report | {"note": _clip(note)}

    present = {str(row.get(columns["sensor"])) for row in rows}
    absent = [s for s in sensors if s not in present]
    if absent:
        return stop(f"No readings from {', '.join(absent)} were fetched. Judging {baseline.equipment_id} needs {', '.join(sensors)} "
                    f"together, with {needed}.")
    if all(columns["quality"] not in row for row in rows):
        # Without the historian's flag a reading it marked bad would be scored as real. Never assume it was good.
        return stop(f"{columns['quality']} was not fetched, so readings the historian marked bad cannot be told from good ones. "
                    f"Judging {baseline.equipment_id} needs {needed}.")

    steps: dict[float, dict[str, float]] = defaultdict(dict)
    broken: set[float] = set()   # moments with a reading that cannot be used; the run is cut there
    aside = {"flagged, unflagged or not a number": 0, "outside the sensor's range": 0, "contradicting another reading": 0, "without a readable time": 0}
    # Rows that carry the historian's flag first. A request can fetch a machine twice, once without the flag;
    # an unflagged row that repeats a reading already taken as good adds nothing and must not undo it.
    for row in sorted(rows, key=lambda r: columns["quality"] not in r):
        when, value, sensor = _seconds(row.get(columns["time"])), _reading(row.get(columns["value"])), str(row.get(columns["sensor"]))
        if when is None:
            aside["without a readable time"] += 1   # it belongs somewhere in the run, and nobody can say where
            continue
        steps[when]   # the moment is counted even if nothing in it can be used
        low, high = model.limits[sensor]
        unflagged = columns["quality"] not in row
        if unflagged and value is not None and steps[when].get(sensor) == value:
            continue
        if value is None or unflagged or str(row[columns["quality"]]).upper() != GOOD_QUALITY:
            aside["flagged, unflagged or not a number"] += 1
        elif not low <= value <= high:
            aside["outside the sensor's range"] += 1   # an error code or a failed sensor, not a reading
        elif steps[when].get(sensor, value) != value:
            aside["contradicting another reading"] += 1
        else:
            steps[when][sensor] = value
            continue
        broken.add(when)
    report["readings_set_aside"] = sum(aside.values())

    whole = sorted(when for when, found in steps.items() if when not in broken and all(s in found for s in sensors))
    segments: list[list[float]] = []
    for when in whole:
        consecutive = segments and abs(when - segments[-1][-1] - interval) <= SPACING_TOLERANCE * interval
        segments[-1].append(when) if consecutive else segments.append([when])
    if not segments:
        return stop(f"No moment has a usable reading from all of {', '.join(sensors)} at the same time. " + _aside_note(aside))

    judged = total = 0
    alarm: tuple[float, list[float], int] | None = None
    notes: list[str] = []
    failed: list[str] = []
    for segment in segments:
        run = {s: [steps[when][s] for when in segment] for s in sensors}
        try:
            scan = model.scan(run)
        except ValueError as err:
            failed.append(str(err))   # this stretch could not be scored; an alarm found in another still stands
            continue
        judged, total = judged + scan["judged_steps"], total + scan["steps"]
        if scan["first_alarm"] is not None and (alarm is None or segment[scan["first_alarm"]] < alarm[0]):
            alarm = (segment[scan["first_alarm"]], segment, scan["first_alarm"])
        if scan["note"] and scan["note"] not in notes:
            notes.append(scan["note"])
        drift = max(abs(when - segment[0] - i * interval) for i, when in enumerate(segment))
        if drift > interval and "drift" not in " ".join(notes):
            notes.append(f"The spacing drifts from the baseline's {interval:g} s: in a stretch of {len(segment)} readings one is {drift:g} s "
                         "from where that spacing puts it. The baseline was not fitted for another sampling rate.")
    if failed and alarm is None:
        return stop(failed[0])
    notes = failed[:1] + notes
    report |= {"steps": total, "judged_steps": judged, "first_reading_time": _stamp(min(steps)), "last_reading_time": _stamp(max(steps))}
    if len(segments) > 1 or len(whole) != len(steps):
        notes.insert(0, f"The readings are not one unbroken run at {interval:g} s spacing: {len(segments)} stretch(es), "
                        f"{len(steps) - len(whole)} moment(s) without a usable reading from every sensor. Each stretch starts with "
                        f"{model.window - 1} readings that cannot be judged.")
    if sum(aside.values()):
        notes.insert(0, _aside_note(aside))
    if alarm is not None:
        when, segment, step = alarm
        scores = model.by_target({s: [steps[w][s] for w in segment] for s in sensors}, step)
        worst = max(scores, key=lambda name: scores[name])
        report |= {"status": "alarm", "first_alarm_time": _stamp(when), "highest_sensor": worst,
                   "meaning": f"at each of {model.consecutive} readings in a row a target sensor was above its healthy baseline; "
                              f"the highest at the alarm was {worst}"}
    else:
        report["status"] = "inconclusive" if notes else "no alarm"
    if notes:
        report["note"] = _clip(" ".join(notes))
    return report


def _clip(note: str) -> str:
    """The note within MAX_NOTE characters, cut at a word and marked as cut, so that half a number is never read as a whole one."""
    return note if len(note) <= MAX_NOTE else note[:MAX_NOTE - len(CUT_MARK)].rsplit(" ", 1)[0] + CUT_MARK


def _stamp(seconds: float) -> str:
    """A time as ISO 8601 in UTC. A reading whose time carried no offset was read as UTC."""
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _aside_note(aside: dict[str, int]) -> str:
    counted = [f"{count} {what}" for what, count in aside.items() if count]
    return f"Readings set aside: {', '.join(counted)}." if counted else ""


def baseline_scan(
    rows: list[dict[str, Any]],
    baselines: dict[str, Baseline],
    value_column: str = "VALUE",
    sensor_column: str = "SENSOR_ID",
    time_column: str = "READING_TS",
    equipment_column: str = "EQUIPMENT_ID",
    quality_column: str = "QUALITY_FLAG",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Judge the readings of every machine that has a baseline. Returns one report per such machine, and
    the rows no baseline judged, which are the z-score's to look at.

    A report's status is one of:
        alarm          a target sensor ran above its healthy baseline for `consecutive` readings in a row
        no alarm       one unbroken run, judged throughout after warm-up, and nothing ran high
        inconclusive   no alarm, but part of the readings could not be judged; the note says which, as far as its length allows
        not assessed   the readings could not be judged at all; the note says why
    Only the first two are verdicts. Rows of a machine that was not assessed are handed back, so they still
    get the z-score instead of nothing.

    A reading that cannot be used (flagged by the historian or carrying no flag, not a number, outside its
    sensor's declared range, contradicting another, or with no readable time) is set aside and cuts the run
    where it stood. The one exception: a row with no flag that repeats, value for value, a reading already
    taken from a row flagged GOOD is the same reading fetched twice and is ignored. It
    never removes an alarm found in the rest, and it always rules out "no alarm". A row is matched to a
    baseline by its equipment column (letter case and surrounding spaces ignored); a row without one cannot
    be matched and is the z-score's. A time with no offset is read as UTC."""
    columns = {"equipment": equipment_column, "sensor": sensor_column, "time": time_column, "value": value_column, "quality": quality_column}
    by_machine: dict[str, tuple[Baseline, list[dict[str, Any]]]] = {}
    rest: list[dict[str, Any]] = []
    # The loader treats letter case as the same machine; so does this. A machine is known by its baseline's own id.
    known = {baseline.equipment_id.casefold(): baseline for baseline in baselines.values()}
    for row in rows:
        equipment = row.get(equipment_column)
        baseline = None if equipment is None else known.get(str(equipment).strip().casefold())
        if baseline is not None and str(row.get(sensor_column)) in baseline.sensors:
            by_machine.setdefault(baseline.equipment_id, (baseline, []))[1].append(row)
        else:
            rest.append(row)
    reports = []
    for _, (baseline, mine) in sorted(by_machine.items()):
        report = _scan_machine(baseline, mine, columns)
        reports.append(report)
        if report["status"] == "not assessed":
            rest.extend(mine)
    return reports, rest
