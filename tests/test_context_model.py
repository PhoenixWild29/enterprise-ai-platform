"""The context detector in anomaly.py: pure Python, no PyTorch."""
import math
import random
import sys

import pytest

import telemetry_model as tm
from anomaly import ContextModel, _solve

LIMITS = {"drive": (0.0, 10.0), "reading": (0.0, 100.0)}


def _model(**changes):
    return ContextModel(**{"driver": "drive", "targets": ("reading",), "limits": LIMITS, "window": 6, "consecutive": 3, **changes})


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
    model = _model().fit(healthy, held_out)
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
    model = _model()
    rng = random.Random(1)
    with pytest.raises(ValueError, match="Fit the model first"):
        model.scores(_run(rng))
    with pytest.raises(ValueError, match="Too few"):
        model.fit([_run(rng, steps=20)], [_run(rng)])
    flat = {"drive": [0.5] * 400, "reading": [3.0] * 400}
    with pytest.raises(ValueError, match="never varies"):                              # one speed determines no model
        _model().fit([flat], [flat])
    with pytest.raises(ValueError, match="Too few held-out"):
        _model().fit([_run(rng) for _ in range(8)], [])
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
    model = _model().fit([_run(rng) for _ in range(12)], [_run(rng) for _ in range(6)])
    model.calibrate([_run(rng) for _ in range(40)])
    faulty = _run(rng, fault_from=60)
    assert model.first_alarm(faulty) is not None
    from decimal import Decimal

    for bad in (float("nan"), None, float("inf"), "high", True, "3.2", b"3.2", Decimal("3.2"), 1 + 2j):   # text is not a number, even "3.2"
        broken = {"drive": list(faulty["drive"]), "reading": list(faulty["reading"])}
        broken["reading"][70] = bad
        with pytest.raises(ValueError, match="'reading' has no usable reading at step 70"):
            model.first_alarm(broken)
        with pytest.raises(ValueError, match="at step 70"):
            model.calibrate([broken])
        with pytest.raises(ValueError, match="training run 'reading' has no usable reading"):
            _model().fit([broken] * 12, [_run(rng)])
    dead_driver = {"drive": [float("nan")] + faulty["drive"][1:], "reading": faulty["reading"]}
    with pytest.raises(ValueError, match="'drive' has no usable reading at step 0"):
        model.scores(dead_driver)
    for shape, why in (({"drive": [0.5] * 30}, "has no 'reading' signal"), ({"drive": [0.5] * 30, "reading": [3.0] * 29}, "29 readings"), ("run", "has no")):
        with pytest.raises(ValueError, match=why):
            model.scores(shape)
    two = _model(targets=("a", "b"), limits={"drive": (0.0, 10.0), "a": (0.0, 100.0), "b": (0.0, 100.0)})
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

    model = _model().fit([narrow() for _ in range(12)], [narrow() for _ in range(6)])
    model.calibrate([narrow() for _ in range(40)])
    low, high = model.driver_range
    assert 0.49 < low < high < 0.51
    wide = _run(rng)                                                                   # perfectly healthy, but driven from 0.1 to 0.9
    report = model.scan(wide)
    assert report["first_alarm"] is None and len(report["not_assessed_steps"]) > 80 and "were not judged" in report["note"]
    assert report["conclusive"] is False and "does not mean healthy" in report["note"]
    with pytest.raises(ValueError, match="No alarm, but the run was not fully judged"):   # None would read as a clean bill of health
        model.first_alarm(wide)
    inside = model.scan(narrow())
    assert inside["not_assessed_steps"] == [] and inside["note"] == "" and inside["steps"] == 120
    assert inside["conclusive"] is True and inside["judged_steps"] == 115 and model.first_alarm(narrow()) is None
    short = {"drive": [0.5] * 3, "reading": [3.0] * 3}
    assert model.scores(short) == [None] * 3                                           # as many answers as readings, and none of them a judgement
    with pytest.raises(ValueError, match="long enough"):
        model.calibrate([short])


def test_no_alarm_is_never_reported_for_a_run_that_could_not_have_raised_one():
    """Found in review: a run one step too short to alarm, with every reading far above healthy, came back as
    no alarm, nothing unjudged and no note. And a real fault hidden behind unjudged steps came back as None."""
    rng = random.Random(11)
    model = _model()
    model.fit([_run(rng) for _ in range(12)], [_run(rng) for _ in range(6)]).calibrate([_run(rng) for _ in range(40)])
    sick = _run(rng, fault_from=0)
    for length in (0, 3, 6, 7):                                                        # window + consecutive - 1 = 8 is the least that can alarm
        cut = {name: values[:length] for name, values in sick.items()}
        report = model.scan(cut)
        assert report["first_alarm"] is None and report["conclusive"] is False and "could not have raised an alarm" in report["note"], length
        assert "at least 8 readings" in report["note"]
        with pytest.raises(ValueError, match="not fully judged"):
            model.first_alarm(cut)
    assert model.first_alarm({name: values[:8] for name, values in sick.items()}) == 7
    # A fault that starts just as the machine is driven out of the fitted range.
    hidden = _run(rng, fault_from=60)
    hidden["drive"] = [d if t < 58 else d + 5.0 for t, d in enumerate(hidden["drive"])]
    report = model.scan(hidden)
    assert report["first_alarm"] is None and report["conclusive"] is False and len(report["not_assessed_steps"]) >= 60
    with pytest.raises(ValueError, match="not fully judged"):
        model.first_alarm(hidden)
    # An alarm is still an alarm even if other parts of the run were unjudged.
    late = _run(rng, fault_from=30)
    late["drive"] = [d if t < 90 else d + 5.0 for t, d in enumerate(late["drive"])]
    assert model.first_alarm(late) is not None and model.scan(late)["conclusive"] is True
    # The first window - 1 readings can never be judged; the result says how many that was.
    early = _run(rng)
    early["reading"][:5] = [v + 50.0 for v in early["reading"][:5]]
    seen = model.scan(early)
    assert seen["first_alarm"] is None and seen["warm_up_steps"] == 5 and seen["judged_steps"] == 115
    huge = _run(rng)
    huge["reading"][30] = 10**400
    with pytest.raises(ValueError, match="no usable reading at step 30"):
        model.scan(huge)
    for bad in ({"window": 0}, {"consecutive": 0}, {"targets": ()}, {"window": 1.5}, {"targets": "reading"}, {"targets": ("drive",)}):
        with pytest.raises(ValueError, match="at least 1"):
            _model(**bad)


def test_the_fit_is_the_least_squares_fit():
    """Noise-free data from a known lagged, squared relation: the pure-Python solver has to recover it."""
    rng = random.Random(2)

    def exact():
        drive = [0.5 + 0.4 * math.sin(i / 5.0 + rng.random()) + 0.05 * rng.random() for i in range(150)]
        return {"drive": drive, "reading": [1.0 + 2.0 * drive[max(0, t - 2)] - 0.7 * drive[max(0, t - 4)] ** 2 for t in range(150)]}

    model = _model().fit([exact() for _ in range(10)], [exact() for _ in range(3)])
    check = exact()
    features = [model._features(check["drive"][t - 5:t + 1]) for t in range(5, 150)]
    errors = [abs(check["reading"][t + 5] - sum(w * f for w, f in zip(model.weights["reading"], row))) for t, row in enumerate(features)]
    assert max(errors) < 1e-4, max(errors)


def test_a_value_outside_a_signals_declared_range_is_refused_everywhere():
    """Five reviews of rules that guessed error codes from the data each found a stuck code that got through
    or ordinary data that was refused. The detector now asks for the range each signal can physically take.
    A 9999 is outside it once or stuck for an hour, in the reading or the driving signal, when fitting,
    calibrating or scoring."""
    rng = random.Random(13)
    healthy, held_out, calibration = [_run(rng) for _ in range(12)], [_run(rng) for _ in range(6)], [_run(rng) for _ in range(40)]

    def stuck(runs, index, signal, steps, code):
        out = [{name: list(values) for name, values in run.items()} for run in runs]
        out[index][signal][10:10 + steps] = [code] * steps
        return out

    for code in (9999.0, 65535.0, -999.0, 100.5):
        for steps in (1, 3, 20, 110):                                                  # 110 of 120 readings in the run: no limit on how long
            with pytest.raises(ValueError, match=r"training run 'reading' reads .* at step 10, outside the range it can take \(0 to 100\)"):
                _model().fit(stuck(healthy, 4, "reading", steps, code), held_out)
            with pytest.raises(ValueError, match="held-out run 'reading' reads"):
                _model().fit(healthy, stuck(held_out, 2, "reading", steps, code))
    with pytest.raises(ValueError, match="training run 'drive' reads 9999 at step 10"):
        _model().fit(stuck(healthy, 2, "drive", 8, 9999.0), held_out)
    model = _model().fit(healthy, held_out)
    with pytest.raises(ValueError, match="scored run 'reading' reads 9999"):           # calibration scores the runs, so the same check applies
        model.calibrate(stuck(calibration, 7, "reading", 3, 9999.0))
    model.calibrate(calibration)
    assert model.calibrated_on == 40
    faulty = [_run(rng, fault_from=60) for _ in range(20)]
    assert sum(model.first_alarm(run) is not None for run in faulty) == 20
    with pytest.raises(ValueError, match="scored run 'reading' reads 9999 at step 10"):
        model.scan(stuck(faulty, 0, "reading", 1, 9999.0)[0])
    with pytest.raises(ValueError, match="scored run 'drive' reads -1 at step 10"):
        model.scan(stuck(faulty, 0, "drive", 1, -1.0)[0])
    # The range has to be given for every signal, and has to be a range.
    for limits in ({}, {"drive": (0.0, 10.0)}, {"drive": (0.0, 10.0), "reading": (5.0, 5.0)}, {"drive": (0.0, 10.0), "reading": (0.0, float("inf"))},
                   {"drive": (0.0, 10.0), "reading": "0-100"}, None, {"drive": (0.0, 10.0), "reading": ("0", "100")},
                   {"drive": (0.0, 10.0), "reading": (0, "100")}, {"drive": (0.0, 10.0), "reading": (6, 5)},
                   {"drive": (0.0, 10.0), "reading": (float("nan"), 1.0)}, {"drive": (0.0, 10.0), "reading": (True, 5.0)}):
        with pytest.raises(ValueError, match="Give the range"):
            _model(limits=limits)
    # A reading exactly at either end of its range is a reading; a hair beyond is not.
    edge = _model(limits={"drive": (0.0, 10.0), "reading": (0.0, 9.0)}).fit(healthy, held_out).calibrate(calibration)
    at_edge = _run(rng)
    at_edge["reading"][40], at_edge["reading"][41] = 0.0, 9.0
    assert edge.scan(at_edge)["steps"] == 120
    for beyond in (9.0000001, -1e-9):
        at_edge["reading"][41] = beyond
        with pytest.raises(ValueError, match="at step 41, outside the range"):
            edge.scan(at_edge)
    # A perfectly steady signal gets a floor on its error, not zero, so the first blip is not an infinite score.
    steady = [{"drive": r["drive"], "reading": [3.0] * 120} for r in healthy + held_out]
    flat = _model().fit(steady[:12], steady[12:])
    assert 1e-7 < flat.sigma["reading"] < 1e-4


def test_ordinary_healthy_data_fits_whatever_its_shape():
    """Each of these was refused by one or other of the earlier rules that guessed error codes from the data."""
    def runs(rng, reading, drive=None, count=18):
        out = []
        for _ in range(count):
            d = [drive(rng, t) for t in range(120)] if drive else _run(rng)["drive"]
            out.append({"drive": d, "reading": [reading(rng, d, t) for t in range(120)]})
        return out

    def stepped(rng, t):
        return 0.2 if (t // 15) % 2 == 0 else 0.9

    def mostly_idle(rng, t):
        return 0.8 if rng.random() < 0.04 else 0.0

    shapes = {
        "idles nine steps in ten": (lambda rng, d, t: 3.0 if rng.random() < 0.1 else 1.0, None),
        "idles, with noise": (lambda rng, d, t: (3.0 if rng.random() < 0.1 else 1.0) + rng.gauss(0, 0.01), None),
        "ambient with excursions": (lambda rng, d, t: 20.0 + (rng.random() * 0.5 if rng.random() < 0.2 else 0.0), None),
        "quantised": (lambda rng, d, t: 3.1 if rng.random() < 0.15 else 3.0, None),
        "on or off": (lambda rng, d, t: 1.0 if rng.random() < 0.2 else 0.0, None),
        "two operating points": (lambda rng, d, t: (50.0 if d[t] > 0.5 else 5.0) + rng.gauss(0, 0.001), None),
        "a wide slow ramp": (lambda rng, d, t: 90.0 * d[t], None),
        "no noise at all on a machine with fixed settings": (lambda rng, d, t: 2.0 + 3.0 * d[max(0, t - 3)], stepped),
        "a driving signal that is idle 96% of the time": (lambda rng, d, t: 1.0 + 2.0 * d[t] + rng.gauss(0, 0.02), mostly_idle),
        "student t noise, 3 degrees of freedom": (lambda rng, d, t: 2 + 3 * d[t] + 0.05 * rng.gauss(0, 1) / math.sqrt(sum(rng.gauss(0, 1) ** 2 for _ in range(3)) / 3), None),
        "0.1% spikes at 100 times the noise": (lambda rng, d, t: 2 + 3 * d[t] + rng.gauss(0, 0.05) * (100 if rng.random() < 0.001 else 1), None),
    }
    for name, (reading, drive) in shapes.items():
        for seed in range(5):
            rng = random.Random(f"{name}:{seed}")
            data = runs(rng, reading, drive)
            wide = {"drive": (0.0, 10.0), "reading": (-50.0, 150.0)}                   # the spikes go both ways
            assert _model(limits=wide).fit(data[:12], data[12:]).weights, (name, seed)


def test_the_limit_of_the_defence_is_pinned():
    """A wrong value INSIDE the declared range is taken as real, and calibration is where that hurts. The
    threshold is the highest score any calibration run sustained, so a sensor stuck at a plausible 12 for
    three steps in ONE of forty calibration runs sets it above every fault. The detector then finds nothing
    and says every run was conclusive. The test exists so that this limit cannot be forgotten."""
    rng = random.Random(17)
    healthy, held_out, calibration = [_run(rng) for _ in range(12)], [_run(rng) for _ in range(6)], [_run(rng) for _ in range(40)]
    faulty = [_run(rng, fault_from=60) for _ in range(20)]
    clean = _model().fit(healthy, held_out).calibrate(calibration)
    assert sum(clean.first_alarm(run) is not None for run in faulty) == 20

    def stuck(runs, index, steps):
        out = [dict(run, reading=list(run["reading"])) for run in runs]
        out[index]["reading"][10:10 + steps] = [12.0] * steps
        return out

    for steps, found in ((2, 20), (3, 0), (20, 0)):                                    # two steps cannot be sustained for three; three can
        blind = _model().fit(healthy, held_out).calibrate(stuck(calibration, 7, steps))
        reports = [blind.scan(run) for run in faulty]
        assert sum(r["first_alarm"] is not None for r in reports) == found and all(r["conclusive"] for r in reports), steps
    # In the fitting data the same value costs sensitivity but does not blind on its own.
    dulled = _model().fit(stuck(healthy, 4, 20), held_out).calibrate(calibration)
    assert sum(dulled.first_alarm(run) is not None for run in faulty) == 20
    poisoned_fit, poisoned_check = stuck(healthy, 4, 20), stuck(held_out, 2, 20)
    # Tighter declared ranges are the cheap defence: a signal that runs from 2 to 7 with limits of 0 to 9 refuses the same data.
    tight = {"drive": (0.0, 1.0), "reading": (0.0, 9.0)}
    with pytest.raises(ValueError, match=r"outside the range it can take \(0 to 9\)"):
        _model(limits=tight).fit(poisoned_fit, poisoned_check)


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


def test_the_published_comparison_counts_no_unjudged_step_as_quiet():
    """In the comparison a step the detector declines to judge is scored as zero. That is only fair if there
    are none beyond the warm-up, so this checks there are none in the runs the README numbers come from."""
    train, validation = tm.generate(60, fault=None, seed="train"), tm.generate(40, fault=None, seed="validation")
    detector = tm.LaggedLinearDetector().fit(train, validation)
    runs = validation + tm.generate(100, fault=None, seed="test-healthy") + [r for kind in tm.FAULT_KINDS for r in tm.generate(100, fault=kind, seed=f"test-{kind}")]
    unjudged = sum(score is None for run in runs for score in detector.model.scores(detector._series(run))[tm.WINDOW - 1:])
    assert len(runs) == 340 and unjudged == 0
