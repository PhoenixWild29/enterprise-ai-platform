"""The merge gate: a change's risk comes from the files it touches, and the pull request must carry the
evidence that level calls for."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("merge_gate", Path(__file__).resolve().parent.parent / "tools" / "merge_gate.py")
mg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mg)

GOOD = """What this does.

## Evidence
- Tests: 530 passed, 1 skipped; `eval_harness.py` PASS.
- Review: an independent agent reviewed the diff. Two findings: the cap dropped a parent table (fixed, test added);
  a stale README line (corrected).

## Notes
Review: this line is under another heading and must not count.
"""


@pytest.mark.parametrize("paths, level", [
    (["README.md"], "low"),
    (["README.md", "docs/live_runs/2026-12-11_x.json", "docs/adr-001.md"], "low"),
    (["quality_eval.py"], "medium"),
    (["README.md", "tests/test_quality_eval.py"], "medium"),
    (["requirements.txt"], "medium"),
    (["AGENTS.md"], "medium"),                    # it steers the agents that write the code
    ([], "medium"),                               # nothing listed is not a harmless change
    (["README.md", "auth.py"], "high"),
    (["gates.py"], "high"),
    ([".github/workflows/ci.yml"], "high"),
    ([".github/pull_request_template.md"], "high"),
    (["tools/merge_gate.py"], "high"),            # the gate guards itself
    (["tests/test_role_isolation.py"], "high"),   # weakening the test that guards the role boundary
    (["docs/../auth.py"], "high"),                # a path is rated by where it points
    (["docs\\..\\quality_eval.py"], "medium"),
])
def test_the_riskiest_file_decides(paths, level):
    assert mg.risk(paths)[0] == level


def test_every_python_file_at_the_top_level_is_rated_and_the_high_list_names_real_files():
    root = Path(__file__).resolve().parent.parent
    for pattern in mg.HIGH:
        assert "*" in pattern or (root / pattern).exists(), f"{pattern} is on the high list and does not exist"
    assert all(mg.risk([p.name])[0] in ("medium", "high") for p in root.glob("*.py"))


def test_evidence_is_read_from_its_own_section_only():
    said = mg.evidence(GOOD)
    assert said["tests"].startswith("530 passed") and "stale README line" in said["review"] and "another heading" not in said["review"]
    assert mg.evidence("Tests: all good\nReview: fine") == {}          # no Evidence heading
    assert mg.evidence("") == {} and mg.evidence(None) == {}


@pytest.mark.parametrize("level, body, count", [
    ("low", "", 0),
    ("medium", "", 1),
    ("medium", "## Evidence\nTests: 12 passed", 0),
    ("medium", "## Evidence\nTests: n/a", 1),
    ("medium", "## Evidence\nReview: looked fine", 1),                 # a review does not stand in for running the tests
    ("high", "## Evidence\nTests: 12 passed", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: none", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: TODO", 1),
    ("high", "## Evidence\n**Tests:** 12 passed\n**Review:** agent review, no findings", 0),
    ("high", GOOD, 0),
    ("high", "## Evidence\n", 1),                                       # a heading with nothing under it is no section
])
def test_what_each_level_asks_for(level, body, count):
    assert len(mg.problems(level, body)) == count


def test_the_command_fails_a_high_risk_change_with_no_review_and_passes_it_with_one(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("PR_BODY", "## Evidence\nTests: 12 passed")
    assert mg.main(["--files", "auth.py"]) == 1 and "Review:" in capsys.readouterr().out
    assert mg.main(["--files", "README.md"]) == 0
    monkeypatch.setenv("PR_BODY", GOOD)
    assert mg.main(["--files", "auth.py", "README.md"]) == 0
    monkeypatch.delenv("PR_BODY")
    assert mg.main(["--files", "auth.py"]) == 0          # run by hand with no description: it only reports the level
