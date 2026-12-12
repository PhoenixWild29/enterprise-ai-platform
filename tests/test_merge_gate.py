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
    (["README.md", "docs/live_runs/2026-12-11_x.json", "docs/adr-001.md", "docs/a/b.md"], "low"),
    (["quality_eval.py"], "medium"),
    (["README.md", "tests/test_quality_eval.py"], "medium"),
    ([], "medium"),                               # nothing listed is not a harmless change
    (["README.md", "auth.py"], "high"),
    (["gates.py"], "high"),
    (["llm_agents.py"], "high"),                  # holds the filter one of the 2026-12-10 findings was about
    (["runtime.py"], "high"),
    (["strands_agent.py"], "high"),
    (["memory.py"], "high"),
    (["requirements.txt"], "high"),               # a dependency is code nobody here reviewed
    (["pyproject.toml"], "high"),                 # can change which tests run
    (["AGENTS.md"], "high"),                      # it steers the agents that write the code
    (["Dockerfile"], "high"),
    (["some_new_module.py"], "high"),             # a file nobody has rated yet
    ([".github/workflows/ci.yml"], "high"),
    ([".github/pull_request_template.md"], "high"),
    (["tools/merge_gate.py"], "high"),            # the gate guards itself
    (["tests/test_merge_gate.py"], "high"),
    (["tests/test_role_isolation.py"], "high"),   # weakening the test that guards the role boundary
    (["tests/conftest.py"], "high"),
    (["conftest.py"], "high"),
    (["docs/x.py"], "high"),                      # code does not become a document by where it is put
    (["docs/conftest.py"], "high"),
    (["docs/CODEOWNERS"], "high"),
    (["auth.png"], "high"),
    (["tests/conftest.png"], "high"),
    (["Auth.py"], "high"),
    (["sub/quality_eval.py"], "high"),            # only the file at the top level is the evaluation
    (["docs/../auth.py"], "high"),                # a path is rated by where it points
    (["docs\\..\\quality_eval.py"], "medium"),
    (["docs/live_runs/../../gates.py"], "high"),
])
def test_the_riskiest_file_decides_and_an_unlisted_file_is_high(paths, level):
    assert mg.risk(paths)[0] == level


def test_the_lists_name_real_files():
    root = Path(__file__).resolve().parent.parent
    for pattern in mg.MEDIUM + mg.HIGH_TESTS:
        assert "*" in pattern or (root / pattern).exists(), f"{pattern} is listed and does not exist"
    rated = {p.name: mg.risk([p.name])[0] for p in root.glob("*.py")}
    assert rated["auth.py"] == rated["gates.py"] == rated["question_scope.py"] == rated["platform_tools.py"] == "high"
    assert sorted(name for name, level in rated.items() if level == "medium") == sorted(p for p in mg.MEDIUM if "/" not in p)


def test_a_renamed_file_is_rated_under_its_old_name_too(tmp_path):
    """Found by review: moving tests/test_role_isolation.py to docs/notes.md was rated low."""
    import subprocess

    def git(*args):
        subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    (tmp_path / "auth.py").write_text("x = 1\n" * 50)
    git("add", "-A")
    git("commit", "-qm", "one")
    git("checkout", "-qb", "change")
    (tmp_path / "docs").mkdir()
    git("mv", "auth.py", "docs/notes.md")
    git("commit", "-qm", "two")
    import os
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        files = mg.changed_files("main")
    finally:
        os.chdir(here)
    assert sorted(files) == ["auth.py", "docs/notes.md"] and mg.risk(files)[0] == "high"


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
    ("medium", "## Evidence\nReview: looked fine to me", 1),             # a review does not stand in for running the tests
    ("high", "## Evidence\nTests: 12 passed", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: none", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: TODO", 1),
    ("high", "## Evidence\n**Tests:** 12 passed\n**Review:** agent review, no findings", 0),
    ("high", GOOD, 0),
    ("high", GOOD.replace("\n", "\r\n"), 0),
    ("high", "## Evidence\n", 1),                                        # a heading with nothing under it is no section
    # Found by review: each of these once passed.
    ("high", "## Evidence\n<!--\nTests: 12 passed\nReview: an agent reviewed it\n-->", 1),      # nobody can read a comment
    ("high", "<!--\n## Evidence\nTests: 12 passed\nReview: an agent reviewed it\n-->", 1),
    ("high", "```\n## Evidence\nTests: 12 passed\nReview: an agent reviewed it\n```", 1),
    ("high", "## Evidence\nTests: <!-- -->\nReview: <!-- todo -->", 2),
    ("high", "## Evidence\nTests: \u200b\nReview: \u200b\u200b", 2),
    ("high", "## Evidence\nTests: 12 passed\nReview: none\n  (really)", 1),
    ("high", "## Evidence\nTests: none\nrun\nReview: an agent reviewed it", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: N/A.", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: not needed", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: see above", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: x", 1),
    ("high", "## Evidence\nTests: 12 passed\nReview: \u2014", 1),
    # And these once failed although they say what is asked.
    ("high", "## Evidence ##\nTests: 12 passed\nReview: an agent reviewed it, no findings", 0),
    ("high", "## Evidence:\nTests: 12 passed\nReview: an agent reviewed it, no findings", 0),
    ("high", "## **Evidence**\n1. Tests: 12 passed\n2. Review: an agent reviewed it, no findings", 0),
    ("high", "## Evidence\n- *Tests*: 12 passed\n- __Review__: an agent reviewed it, no findings", 0),
    ("high", "## Evidence\n> Tests: 12 passed\n> Review: an agent reviewed it, no findings", 0),
    ("high", "## Evidence\n- Tests:\n  12 passed, 1 skipped\n- Review:\n  an agent reviewed it, no findings", 0),
])
def test_what_each_level_asks_for(level, body, count):
    assert len(mg.problems(level, body)) == count


def test_the_untouched_template_does_not_pass():
    template = (Path(__file__).resolve().parent.parent / ".github" / "pull_request_template.md").read_text()
    assert len(mg.problems("high", template)) == 2 and len(mg.problems("medium", template)) == 1


def test_the_command_fails_a_high_risk_change_with_no_review_and_passes_it_with_one(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("PR_BODY", "## Evidence\nTests: 12 passed")
    assert mg.main(["--files", "auth.py"]) == 1 and "Review:" in capsys.readouterr().out
    assert mg.main(["--files", "README.md"]) == 0
    assert mg.main(["--files", "auth.py", "evil`](x)<img>.py"]) == 1 and "<img>" not in capsys.readouterr().out
    monkeypatch.setenv("PR_BODY", GOOD)
    assert mg.main(["--files", "auth.py", "README.md"]) == 0
    monkeypatch.delenv("PR_BODY")
    assert mg.main(["--files", "auth.py"]) == 0          # run by hand with no description: it only reports the level
