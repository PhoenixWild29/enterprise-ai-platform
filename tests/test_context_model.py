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
    from decimal import Decimal

    for bad in (float("nan"), None, float("inf"), "high", True, "3.2", b"3.2", Decimal("3.2"), 1 + 2j):   # text is not a number, even "3.2"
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
    model = ContextModel(driver="drive", targets=("reading",), window=6, consecutive=3)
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
            ContextModel(**{"driver": "drive", "targets": ("reading",), **bad})


def test_a_sensor_error_code_in_the_training_data_is_refused():
    """Found in review: one 9999 among the healthy readings is a finite number, passed every check, inflated
    the model's error five-hundredfold and left it detecting 2 of 20 faults with no warning."""
    rng = random.Random(13)
    healthy, held_out = [_run(rng) for _ in range(12)], [_run(rng) for _ in range(6)]
    for code in (9999.0, 65535.0, -999.0):
        poisoned = [dict(run, reading=list(run["reading"])) for run in healthy]
        poisoned[4]["reading"][77] = code
        with pytest.raises(ValueError, match=r"training run 4 'reading' at step 77 is \d+ times further.*error code"):
            ContextModel(driver="drive", targets=("reading",), window=6).fit(poisoned, held_out)
        check = [dict(run, reading=list(run["reading"])) for run in held_out]
        check[2]["reading"][5] = code
        with pytest.raises(ValueError, match="held-out run 2"):
            ContextModel(driver="drive", targets=("reading",), window=6).fit(healthy, check)
    # A stuck error code in the driving signal would stretch the fitted range and switch off the out-of-range guard.
    stretched = [dict(run, drive=list(run["drive"])) for run in healthy]
    stretched[2]["drive"][40] = 9999.0
    with pytest.raises(ValueError, match="training run 2 'drive' reads 9999 at step 40"):
        ContextModel(driver="drive", targets=("reading",), window=6).fit(stretched, held_out)
    model = ContextModel(driver="drive", targets=("reading",), window=6).fit(healthy, held_out)
    # The same in a calibration run: taken at its word it set a threshold of 198,000 and every faulty run read as quiet.
    calibration = [_run(rng) for _ in range(40)]
    calibration[7]["reading"][50:53] = [9999.0, 9999.0, 9999.0]
    with pytest.raises(ValueError, match="Calibration run 7 .* It is not healthy, or it holds an error code"):
        model.calibrate(calibration)
    model.calibrate([_run(rng) for _ in range(40)])
    assert model.calibrated_on == 40 and sum(model.first_alarm(_run(rng, fault_from=60)) is not None for _ in range(20)) == 20
    # A perfectly steady signal gets a floor on its error, not zero, so the first blip is not an infinite score.
    steady = [{"drive": r["drive"], "reading": [3.0] * 120} for r in healthy + held_out]
    flat = ContextModel(driver="drive", targets=("reading",), window=6).fit(steady[:12], steady[12:])
    assert 1e-7 < flat.sigma["reading"] < 1e-4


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


def test_ordinary_healthy_data_is_not_mistaken_for_error_codes():
    """Found in review: the first error-code check looked at raw values, so it refused a pump that idles most
    of the time, a machine with two operating points, a quantised sensor and an on/off signal. All of these
    are ordinary and all must fit."""
    rng = random.Random(21)

    def runs(reading, count=18):
        out = []
        for _ in range(count):
            drive = _run(rng)["drive"]
            out.append({"drive": drive, "reading": [reading(d) for d in drive]})
        return out

    ordinary = {
        "idles nine steps in ten": lambda d: 3.0 if rng.random() < 0.1 else 1.0,
        "idles, with noise": lambda d: (3.0 if rng.random() < 0.1 else 1.0) + rng.gauss(0, 0.01),
        "ambient with excursions": lambda d: 20.0 + (rng.random() * 0.5 if rng.random() < 0.2 else 0.0),
        "quantised": lambda d: 3.1 if rng.random() < 0.15 else 3.0,
        "on or off": lambda d: 1.0 if rng.random() < 0.2 else 0.0,
        "two operating points set by the drive": lambda d: (500.0 if d > 0.5 else 5.0) + rng.gauss(0, 0.001),
        "a wide slow ramp": lambda d: 1000.0 * d,
    }
    for name, reading in ordinary.items():
        data = runs(reading)
        model = ContextModel(driver="drive", targets=("reading",), window=6).fit(data[:12], data[12:])
        assert model.weights, name
    # The limit, pinned: a wrong value within about a hundred times the usual noise of what the model expects
    # (a 0 where it expects about 3.5, with noise of 0.05) is not noticed. It costs a little sensitivity, quietly.
    data = runs(lambda d: 2.0 + 3.0 * d + rng.gauss(0, 0.05))
    data[3]["reading"][40] = 0.0
    close = ContextModel(driver="drive", targets=("reading",), window=6).fit(data[:12], data[12:])
    assert 0.03 < close.sigma["reading"] < 0.2


def test_healthy_noise_with_heavy_tails_and_rare_spikes_is_not_refused():
    """Found in review: the previous check refused a third of healthy data sets whose sensors spike now and
    then, which is how real sensors behave."""
    def noisy(rng, noise):
        drive = _run(rng)["drive"]
        return {"drive": drive, "reading": [2.0 + 3.0 * d + noise(rng) for d in drive]}

    kinds = {
        "student t, 3 degrees of freedom": lambda rng: 0.05 * rng.gauss(0, 1) / math.sqrt(sum(rng.gauss(0, 1) ** 2 for _ in range(3)) / 3),
        "1% spikes at 10 times the noise": lambda rng: rng.gauss(0, 0.05) * (10 if rng.random() < 0.01 else 1),
        "0.2% spikes at 20 times": lambda rng: rng.gauss(0, 0.05) * (20 if rng.random() < 0.002 else 1),
    }
    for name, noise in kinds.items():
        refused = 0
        for seed in range(25):
            rng = random.Random(f"{name}:{seed}")
            try:
                ContextModel(driver="drive", targets=("reading",), window=6).fit([noisy(rng, noise) for _ in range(12)], [noisy(rng, noise) for _ in range(6)])
            except ValueError:
                refused += 1
        assert refused == 0, (name, refused)


def test_a_stuck_error_code_is_refused_up_to_the_stated_limit_and_the_limit_is_pinned():
    """Found in review: a sensor stuck on its error code for 20 steps passed a check built for a single bad
    reading, and the detector then found 0 of 20 faults while calling every run conclusive."""
    rng = random.Random(17)
    healthy, held_out, calibration = [_run(rng) for _ in range(12)], [_run(rng) for _ in range(6)], [_run(rng) for _ in range(40)]
    faulty = [_run(rng, fault_from=60) for _ in range(20)]

    def stuck(runs, index, steps, code):
        out = [dict(run, reading=list(run["reading"])) for run in runs]
        out[index]["reading"][10:10 + steps] = [code] * steps
        return out

    def new():
        return ContextModel(driver="drive", targets=("reading",), window=6)

    for steps in (1, 7, 20, 60):                                                       # up to 60 of 1,380 fitted readings: under one in twenty
        for code in (9999.0, 12.0):
            with pytest.raises(ValueError, match="training run 4 .*error code"):
                new().fit(stuck(healthy, 4, steps, code), held_out)
    for steps in (1, 7, 20):                                                           # 20 of 690 held-out readings
        for code in (9999.0, 12.0):
            with pytest.raises(ValueError, match="held-out run 2 .*error code"):
                new().fit(healthy, stuck(held_out, 2, steps, code))
    # In calibration data, against a clean fit.
    model = new().fit(healthy, held_out)
    for steps, code in ((3, 9999.0), (7, 12.0), (20, 12.0)):
        with pytest.raises(ValueError, match="Calibration run 7 .*not healthy, or it holds an error code"):
            model.calibrate(stuck(calibration, 7, steps, code))
    assert sum(model.calibrate(calibration).first_alarm(run) is not None for run in faulty) == 20
    # The stated limit: stuck on more than one reading in twenty, the code is fitted as if it were real. The
    # detector then misses faults and says every run was conclusive. This is what "checking the healthy data is
    # still somebody's job" means, and the test is here so the limit cannot be forgotten.
    blind = new().fit(stuck(stuck(healthy, 4, 110, 9999.0), 5, 110, 9999.0), held_out).calibrate(calibration)
    reports = [blind.scan(run) for run in faulty]
    assert sum(r["first_alarm"] is not None for r in reports) < 20 and all(r["conclusive"] for r in reports if r["first_alarm"] is None)
    assert blind.sigma["reading"] > 100 * model.sigma["reading"]
    # A driver stuck on an error code would stretch the fitted range and switch off the out-of-range guard.
    for steps in (1, 8, 40):
        stretched = [dict(run, drive=list(run["drive"])) for run in healthy]
        stretched[2]["drive"][40:40 + steps] = [9999.0] * steps
        with pytest.raises(ValueError, match="training run 2 'drive' reads 9999 at step 40"):
            new().fit(stretched, held_out)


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
