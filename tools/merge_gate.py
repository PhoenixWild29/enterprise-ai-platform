"""merge_gate.py - Rate a change's risk from the files it touches and check that the pull request records
the evidence that level calls for.

    python tools/merge_gate.py --base <sha>          # in CI: PR_BODY holds the description
    python tools/merge_gate.py --files a.py b.md     # locally, to see the level

A green test run says the tests ran. It does not say what was reviewed, what the review found or why the
change was merged anyway. This check makes the pull request carry that, in proportion to what the change
could break:

    low     documentation and saved reports only          nothing asked
    medium  any other code, test or dependency            an Evidence section with a Tests line
    high    code that decides who may see or do what,     also a Review line: who or what reviewed it,
            the gates, the workflows, this file           what was found and what was done about each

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

# Code that decides who may see or do what, the gates between a model and the warehouse, and the machinery
# that checks changes to them. A mistake here is not caught by the answer looking wrong.
HIGH = (
    "auth.py", "entra.py", "agentcore_identity.py", "agentcore_app.py", "main.py", "mcp_server.py",
    "gates.py", "action_gate.py", "question_scope.py", "schemas.py", "graph.py", "platform_tools.py",
    "retrieval.py", "snowflake_backend.py", "persistence.py",
    ".github/*", "tools/merge_gate.py", "tests/test_role_isolation.py", "tests/test_scan_findings.py", "tests/conftest.py",
)
# Words for people, and reports of runs already made. AGENTS.md is not here: it steers the agents that write the code.
LOW = ("README.md", "docs/*", "LICENSE", "*.png", "*.pdf", "*.docx")

LEVELS = ("low", "medium", "high")
EMPTY = re.compile(r"^(|-|n/?a|none|no|todo|tbd|\.+)$", re.IGNORECASE)


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def risk(paths: list[str]) -> tuple[str, list[str]]:
    """The level for a set of changed files and the files that set it. The riskiest file decides."""
    paths = [posixpath.normpath(p.strip().replace("\\", "/")) for p in paths if p.strip()]   # docs/../auth.py is auth.py
    high = sorted(p for p in paths if _matches(p, HIGH))
    if high:
        return "high", high
    medium = sorted(p for p in paths if not _matches(p, LOW))
    if medium or not paths:   # no files listed is not evidence of a harmless change
        return "medium", medium
    return "low", []


def evidence(body: str) -> dict[str, str]:
    """The `Label: text` lines under a heading named Evidence, up to the next heading."""
    section = re.search(r"^#{1,6}\s*Evidence\s*$(.*?)(?=^#{1,6}\s|\Z)", body or "", re.MULTILINE | re.DOTALL | re.IGNORECASE)
    if not section:
        return {}
    found: dict[str, str] = {}
    label = None
    for line in section.group(1).splitlines():
        start = re.match(r"^\s*(?:[-*]\s*)?\**([A-Za-z][A-Za-z ]{1,30}?)\**\s*:\**\s*(.*)$", line)
        if start:
            label = start.group(1).strip().lower()
            found[label] = start.group(2).strip()
        elif label and line.strip():
            found[label] = (found[label] + " " + line.strip()).strip()   # a line that carries on from the one above
    return found


def problems(level: str, body: str) -> list[str]:
    """What the description still has to say before a change at this level may merge."""
    if level == "low":
        return []
    said = evidence(body)
    if not said:
        return ["Add a section headed `## Evidence` to the pull request description."]
    out = []
    needed = [("tests", "what was run and what it showed")]
    if level == "high":
        needed.append(("review", "who or what reviewed this other than its author, what was found and what was done about each finding"))
    for label, meaning in needed:
        if EMPTY.match(said.get(label, "")):
            out.append(f"Evidence needs a `{label.capitalize()}:` line saying {meaning}.")
    return out


def changed_files(base: str) -> list[str]:
    done = subprocess.run(["git", "diff", "--name-only", f"{base}...HEAD"], capture_output=True, text=True, check=True)
    return done.stdout.splitlines()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", help="commit to compare HEAD with")
    parser.add_argument("--files", nargs="*", help="changed files, instead of asking git")
    args = parser.parse_args(argv)
    paths = args.files if args.files is not None else changed_files(args.base or "origin/main")
    level, because = risk(paths)
    lines = [f"Risk: **{level}** ({len(paths)} file(s) changed)"]
    if because:
        lines.append("Set by: " + ", ".join(f"`{p}`" for p in because[:12]) + (" and more" if len(because) > 12 else ""))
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
