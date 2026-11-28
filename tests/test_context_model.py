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
    assert model.scores(faulty[0])[:5] == [0.0] * 5 and len(model.scores(faulty[0])) == 120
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
    steady = ContextModel(driver="drive", targets=("reading",), window=6).fit([flat], [flat])   # a machine held at one speed: still a model
    assert steady.scores(flat)[-1] == pytest.approx(0.0, abs=1e-3)
    model.fit([_run(rng) for _ in range(8)], [_run(rng)])
    with pytest.raises(ValueError, match="Calibrate the model first"):
        model.first_alarm(_run(rng))
    with pytest.raises(ValueError, match="needs healthy runs"):
        model.calibrate([])
    assert _solve([[2.0, 1.0], [1.0, 3.0]], [[3.0, 5.0]])[0] == pytest.approx([0.8, 1.4])
    with pytest.raises(ValueError, match="never varies"):
        _solve([[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0]])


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
