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
    except (TypeError, ValueError):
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
    first_alarm, alarms   where a run first stays over the threshold for `consecutive` steps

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

    def fit(self, healthy: list[Series], held_out: list[Series]) -> "ContextModel":
        features, readings = self._rows(healthy)
        if len(features) < 10 * (2 * self.window + 1):
            raise ValueError("Too few healthy readings to fit a model.")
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
        # A machine held at one speed makes its lagged speeds nearly identical, so the fit is steadied with a
        # very small penalty on the size of the coefficients. It changes the predictions by far less than sensor noise.
        ridge = 1e-8 * sum(gram[i][i] for i in range(size)) / size
        for i in range(size - 1):
            gram[i][i] += ridge
        solved = _solve(gram, [moments[name] for name in self.targets])
        self.weights = dict(zip(self.targets, solved))
        check_features, check_readings = self._rows(held_out)
        for name in self.targets:
            errors = [value - sum(w * f for w, f in zip(self.weights[name], row)) for row, value in zip(check_features, check_readings[name])]
            self.sigma[name] = statistics.pstdev(errors) or 1.0
        return self

    def scores(self, run: Series) -> list[float]:
        if not self.weights:
            raise ValueError("Fit the model first.")
        drive, out = run[self.driver], [0.0] * (self.window - 1)
        for t in range(self.window - 1, len(drive)):
            row = self._features(drive[t - self.window + 1:t + 1])
            out.append(max((run[name][t] - sum(w * f for w, f in zip(self.weights[name], row))) / self.sigma[name] for name in self.targets))
        return out

    def _sustained_peak(self, scores: list[float]) -> float:
        k = self.consecutive
        return max((min(scores[t - k + 1:t + 1]) for t in range(k - 1, len(scores))), default=0.0)

    def calibrate(self, healthy: list[Series]) -> "ContextModel":
        """Set the threshold just above the highest score any of these healthy runs sustained. The false-alarm
        rate this buys is only as good as the number of runs: a handful gives a threshold that healthy runs
        will cross. Use dozens, and check the rate on healthy runs that were not used here."""
        if not healthy:
            raise ValueError("Calibration needs healthy runs.")
        self.threshold = max(self._sustained_peak(self.scores(run)) for run in healthy) + 1e-9
        return self

    def first_alarm(self, run: Series) -> int | None:
        if self.threshold is None:
            raise ValueError("Calibrate the model first.")
        streak = 0
        for step, score in enumerate(self.scores(run)):
            streak = streak + 1 if score > self.threshold else 0
            if streak >= self.consecutive:
                return step
        return None
