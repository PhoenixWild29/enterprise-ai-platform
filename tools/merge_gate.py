"""merge_gate.py - Rate a change's risk from the files it touches and check that the pull request records
the evidence that level calls for.

    python tools/merge_gate.py --base <sha>          # in CI: PR_BODY holds the description
    python tools/merge_gate.py --files a.py b.md     # locally, to see the level

A green test run says the tests ran. It does not say what was reviewed, what the review found or why the
change was merged anyway. This check makes the pull request carry that, in proportion to what the change
could break:

    low     the README, documents under docs/ and         nothing asked
            saved run reports only
    medium  the evaluations, simulators, model            an Evidence section with a Tests line
            plumbing and most tests
    high    everything else: the code that decides who    also a Review line: who or what reviewed it,
            may see or do what, the gates, the agents,    what was found and what was done about each
            workflows, dependencies, this file, and
            any file not yet listed

It reads the description and the list of changed files and nothing else. It cannot tell whether the review
happened or was any good: it checks that a claim was made in a place where it can be read and disputed.
"""

import argparse
import fnmatch
import os
import posixpath
import re
import subprocess
import sys

# A file is high unless it is listed as medium or low. The code that decides who may see or do what, the
# gates, the agents' instructions, the workflows, dependencies and infrastructure are all high by not being
# listed, and so is any file nobody has thought about yet.
#
# Low: words for people, and reports of runs already made. A report under docs/live_runs that a test reads
# is still rated low when changed; the list of names cannot tell an added report from an edited one.
LOW = ("README.md", "LICENSE", "docs/*.md", "docs/live_runs/*.json")
# Medium: the evaluations, the simulators and the model plumbing, which cannot widen what a caller sees,
# and tests other than the ones below.
MEDIUM = (
    "quality_eval.py", "eval_harness.py", "control_eval.py", "anomaly.py", "fit_baselines.py", "plant_sim.py",
    "controllers.py", "telemetry_model.py", "local_warehouse.py", "model_providers.py", "bedrock_models.py",
    "tests/test_*.py",
)
# Tests that hold the role boundary, the gates, the API's refusals and this gate. Weakening one is high.
HIGH_TESTS = (
    "tests/test_role_isolation.py", "tests/test_scan_findings.py", "tests/test_merge_gate.py", "tests/test_gates.py",
    "tests/test_question_scope.py", "tests/test_api.py",
)

LEVELS = ("low", "medium", "high")
_NOTHING = ("", "n/a", "na", "none", "no", "nope", "todo", "tbd", "x", "me", "not applicable", "not needed", "see above", "skipped")
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)   # case matters: Auth.py is not auth.py


def risk(paths: list[str]) -> tuple[str, list[str]]:
    """The level for a set of changed files and the files that set it. The riskiest file decides."""
    paths = [posixpath.normpath(p.strip().replace("\\", "/")) for p in paths if p.strip()]   # docs/../auth.py is auth.py
    low = lambda p: _matches(p, LOW) and "/../" not in f"/{p}/"                                # noqa: E731
    medium = lambda p: _matches(p, MEDIUM) and not _matches(p, HIGH_TESTS)                     # noqa: E731
    high = sorted(p for p in paths if not low(p) and not medium(p))
    if high:
        return "high", high
    rest = sorted(p for p in paths if not low(p))
    if rest or not paths:   # no files listed is not evidence of a harmless change
        return "medium", rest
    return "low", []


def _readable(body: str) -> str:
    """The description as a reader sees it: no HTML comments, no fenced blocks, no characters that do not show.
    A claim nobody can read on the page is not a claim."""
    body = (body or "").replace("\r\n", "\n")
    body = re.sub(r"<!--.*?(-->|\Z)", "", body, flags=re.DOTALL)
    body = re.sub(r"^(```|~~~).*?^\1[^\n]*$", "", body, flags=re.DOTALL | re.MULTILINE)
    return _INVISIBLE.sub("", body)


def evidence(body: str) -> dict[str, str]:
    """The `Label: text` lines under a heading named Evidence, up to the next heading."""
    section = re.search(r"^#{1,6}[ \t]*[*_]*Evidence[*_]*[ \t]*:?[ \t]*#*[ \t]*$(.*?)(?=^#{1,6}[ \t]|\Z)", _readable(body),
                        re.MULTILINE | re.DOTALL | re.IGNORECASE)
    if not section:
        return {}
    found: dict[str, str] = {}
    label = None
    for line in section.group(1).splitlines():
        start = re.match(r"^\s*(?:>\s*)*(?:[-*+]|\d+[.)])?\s*[*_]*([A-Za-z][A-Za-z ]{1,30}?)[*_]*\s*:[*_]*\s*(.*)$", line)
        if start:
            label = start.group(1).strip().lower()
            found[label] = start.group(2).strip()
        elif label and line.strip():
            found[label] = (found[label] + " " + line.strip()).strip()   # a line that carries on from the one above
    return found


def _says_nothing(text: str) -> bool:
    """True for an empty line, a placeholder, or a placeholder with words after it ("none (really)")."""
    words = re.sub(r"[^a-z0-9/ ]+", " ", text.lower()).split()
    plain = " ".join(words)
    if len(words) < 2:
        return True
    return any(plain == nothing or plain.startswith(nothing + " ") for nothing in _NOTHING if nothing)


def problems(level: str, body: str) -> list[str]:
    """What the description still has to say before a change at this level may merge."""
    if level == "low":
        return []
    said = evidence(body)
    if not said:
        return ["Add a section headed `## Evidence` to the pull request description, outside any comment or code block."]
    out = []
    needed = [("tests", "what was run and what it showed")]
    if level == "high":
        needed.append(("review", "who or what reviewed this other than its author, what was found and what was done about each finding"))
    for label, meaning in needed:
        if _says_nothing(said.get(label, "")):
            out.append(f"Evidence needs a `{label.capitalize()}:` line saying {meaning}.")
    return out


def changed_files(base: str) -> list[str]:
    # --no-renames: a file moved from auth.py to docs/notes.md is listed under both names, so the old one counts.
    done = subprocess.run(["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD"], capture_output=True, text=True, check=True)
    return [name for name in done.stdout.split("\0") if name]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", help="commit to compare HEAD with")
    parser.add_argument("--files", nargs="*", help="changed files, instead of asking git")
    args = parser.parse_args(argv)
    paths = args.files if args.files is not None else changed_files(args.base or "origin/main")
    level, because = risk(paths)
    lines = [f"Risk: **{level}** ({len(paths)} file(s) changed)"]
    if because:
        shown = [re.sub(r"[^A-Za-z0-9_./-]", "?", p) for p in because[:12]]   # a file name is the author's text
        lines.append("Set by: " + ", ".join(f"`{p}`" for p in shown) + (" and more" if len(because) > 12 else ""))
    missing = problems(level, os.environ.get("PR_BODY", "")) if "PR_BODY" in os.environ else []
    lines += [f"- {m}" for m in missing] or (["Evidence recorded for this level."] if "PR_BODY" in os.environ and level != "low" else [])
    text = "\n".join(lines)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(text + "\n")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
