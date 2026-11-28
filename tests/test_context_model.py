"""The context detector in anomaly.py: pure Python, no PyTorch."""
import math
import random
import sys

import pytest

import telemetry_model as tm
from anomaly import ContextModel, _solve


def _run(rng, steps=120, fault_from=None, lag=3):
    """A machine whose reading follows its drive `lag` steps late, with a square term and a little noise."""
    drive = [0.5 + 0.4 * math.sin(i / 7.0 + rng.random()) for i in range(steps)]
    reading = []
    for t in range(steps):
        d = drive[max(0, t - lag)]
        extra = 1.5 if fault_from is not None and t >= fault_from else 0.0
        reading.append(2.0 + 3.0 * d + 1.5 * d * d + extra + rng.gauss(0.0, 0.05))
    return {"drive": drive, "reading": reading}


def test_it_learns_a_lagged_relation_and_alarms_only_on_a_real_change():
    rng = random.Random(3)
    healthy, held_out, more = [_run(rng) for _ in range(12)], [_run(rng) for _ in range(6)], [_run(rng) for _ in range(20)]
    model = ContextModel(driver="drive", targets=("reading",), window=6).fit(healthy, held_out)
    assert 0.03 < model.sigma["reading"] < 0.08                                        # its error on unseen healthy runs is the sensor noise
    few = model.calibrate(held_out).threshold                                          # six runs is too few to set a threshold from
    many = model.calibrate([_run(rng) for _ in range(60)]).threshold
    assert many > few
    assert sum(model.first_alarm(run) is not None for run in more) <= 2                # healthy runs stay quiet
    faulty = [_run(rng, fault_from=60) for _ in range(20)]
    alarms = [model.first_alarm(run) for run in faulty]
    assert all(a is not None and 60 <= a <= 66 for a in alarms), alarms                # caught within a few steps, never before it starts
    assert model.scores(faulty[0])[:5] == [None] * 5 and len(model.scores(faulty[0])) == 120   # no judgement before a full window
    # A reading that runs LOW is not what this detector looks for, and it says nothing.
    low = _run(rng)
    low["reading"] = [v - 1.5 for v in low["reading"]]
    assert model.first_alarm(low) is None


def test_it_refuses_to_be_used_half_built_or_on_nothing():
    model = ContextModel(driver="drive", targets=("reading",), window=6)
    rng = random.Random(1)
    with pytest.raises(ValueError, match="Fit the model first"):
        model.scores(_run(rng))
    with pytest.raises(ValueError, match="Too few"):
        model.fit([_run(rng, steps=20)], [_run(rng)])
    flat = {"drive": [0.5] * 400, "reading": [3.0] * 400}
    with pytest.raises(ValueError, match="never varies"):                              # one speed determines no model
        ContextModel(driver="drive", targets=("reading",), window=6).fit([flat], [flat])
    with pytest.raises(ValueError, match="Too few held-out"):
        ContextModel(driver="drive", targets=("reading",), window=6).fit([_run(rng) for _ in range(8)], [])
    model.fit([_run(rng) for _ in range(8)], [_run(rng)])
    with pytest.raises(ValueError, match="Calibrate the model first"):
        model.first_alarm(_run(rng))
    with pytest.raises(ValueError, match="needs healthy runs"):
        model.calibrate([])
    assert _solve([[2.0, 1.0], [1.0, 3.0]], [[3.0, 5.0]])[0] == pytest.approx([0.8, 1.4])
    with pytest.raises(ValueError, match="never varies"):
        _solve([[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0]])


def test_a_missing_reading_is_an_error_not_a_healthy_machine():
    """Found in review: a NaN reading gave a NaN score, a NaN is never greater than the threshold, and the
    detector stayed silent through a fault. With two signals a dead first sensor even hid a fault on the second."""
    rng = random.Random(5)
    model = ContextModel(driver="drive", targets=("reading",), window=6).fit([_run(rng) for _ in range(12)], [_run(rng) for _ in range(6)])
    model.calibrate([_run(rng) for _ in range(40)])
    faulty = _run(rng, fault_from=60)
    assert model.first_alarm(faulty) is not None
    for bad in (float("nan"), None, float("inf"), "high", True):
        broken = {"drive": list(faulty["drive"]), "reading": list(faulty["reading"])}
        broken["reading"][70] = bad
        with pytest.raises(ValueError, match="'reading' has no usable reading at step 70"):
            model.first_alarm(broken)
        with pytest.raises(ValueError, match="at step 70"):
            model.calibrate([broken])
        with pytest.raises(ValueError, match="training run 'reading' has no usable reading"):
            ContextModel(driver="drive", targets=("reading",), window=6).fit([broken] * 12, [_run(rng)])
    dead_driver = {"drive": [float("nan")] + faulty["drive"][1:], "reading": faulty["reading"]}
    with pytest.raises(ValueError, match="'drive' has no usable reading at step 0"):
        model.scores(dead_driver)
    for shape, why in (({"drive": [0.5] * 30}, "has no 'reading' signal"), ({"drive": [0.5] * 30, "reading": [3.0] * 29}, "29 readings"), ("run", "has no")):
        with pytest.raises(ValueError, match=why):
            model.scores(shape)
    two = ContextModel(driver="drive", targets=("a", "b"), window=6)
    runs = [{"drive": r["drive"], "a": r["reading"], "b": [v + 1.0 for v in r["reading"]]} for r in (_run(rng) for _ in range(14))]
    two.fit(runs[:10], runs[10:]).calibrate(runs)
    sick = _run(rng, fault_from=60)
    masked = {"drive": sick["drive"], "a": [float("nan")] * 120, "b": [v + 1.0 for v in sick["reading"]]}
    with pytest.raises(ValueError, match="'a' has no usable reading at step 0"):          # a dead sensor is reported, it does not hide the other one
        two.first_alarm(masked)


def test_it_does_not_judge_a_machine_driven_outside_what_it_was_fitted_on():
    """Found in review: fitted on a narrow range of speeds, the model called any healthy run outside it a
    44-sigma fault. Outside the fitted range it now says it cannot judge."""
    rng = random.Random(9)

    def narrow(scale=1.0):
        run = _run(rng)
        drive = [0.5 + 0.02 * (d - 0.5) * scale for d in run["drive"]]
        return {"drive": drive, "reading": [2.0 + 3.0 * d + 1.5 * d * d + rng.gauss(0.0, 0.05) for d in drive]}

    model = ContextModel(driver="drive", targets=("reading",), window=6).fit([narrow() for _ in range(12)], [narrow() for _ in range(6)])
    model.calibrate([narrow() for _ in range(40)])
    low, high = model.driver_range
    assert 0.49 < low < high < 0.51
    wide = _run(rng)                                                                   # perfectly healthy, but driven from 0.1 to 0.9
    report = model.scan(wide)
    assert report["first_alarm"] is None and len(report["not_assessed_steps"]) > 80 and "were not judged" in report["note"]
    inside = model.scan(narrow())
    assert inside["not_assessed_steps"] == [] and inside["note"] == "" and inside["steps"] == 120
    short = {"drive": [0.5] * 3, "reading": [3.0] * 3}
    assert model.scores(short) == [None] * 3                                           # as many answers as readings, and none of them a judgement
    with pytest.raises(ValueError, match="long enough"):
        model.calibrate([short])


def test_the_fit_is_the_least_squares_fit():
    """Noise-free data from a known lagged, squared relation: the pure-Python solver has to recover it."""
    rng = random.Random(2)

    def exact():
        drive = [0.5 + 0.4 * math.sin(i / 5.0 + rng.random()) + 0.05 * rng.random() for i in range(150)]
        return {"drive": drive, "reading": [1.0 + 2.0 * drive[max(0, t - 2)] - 0.7 * drive[max(0, t - 4)] ** 2 for t in range(150)]}

    model = ContextModel(driver="drive", targets=("reading",), window=6).fit([exact() for _ in range(10)], [exact() for _ in range(3)])
    check = exact()
    features = [model._features(check["drive"][t - 5:t + 1]) for t in range(5, 150)]
    errors = [abs(check["reading"][t + 5] - sum(w * f for w, f in zip(model.weights["reading"], row))) for t, row in enumerate(features)]
    assert max(errors) < 1e-4, max(errors)


def test_the_detector_and_its_comparison_run_without_pytorch(monkeypatch):
    """The detector the platform would use needs nothing installed. Without PyTorch the comparison still
    scores it and says plainly that the network was not trained."""
    monkeypatch.setitem(sys.modules, "torch", None)                                    # makes `import torch` raise ImportError
    report = tm.run({"train": 20, "validation": 10, "test_healthy": 20, "test_fault": 20})
    names = {r["detector"] for r in report["results"]}
    assert "linear fit on speed history" in names and "GRU on speed history" not in names and report["training_loss"] is None
    assert all("PyTorch is not installed" in verdict for verdict in report["network_against_linear_fit_on_the_same_history"].values())
    for row in report["results"]:
        if row["detector"] == "linear fit on speed history":
            assert row["detected"] >= 18 and row["false_alarms"] <= 1, row
