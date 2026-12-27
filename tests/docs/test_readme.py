"""What the README shows and points to.

The example of the README is taken from docs/quickstart.md, whose commands a test runs
(test_quickstart_example.py), so the README's commands and output are held to that page's.
The README is short; what it moved out is reached from it, and the limits a reader must
know before trusting an answer stay on it.
"""

from __future__ import annotations

import re

from waterwhite import vocabulary as v

from test_quickstart_example import PAGE, ROOT, steps

README = ROOT / "README.md"


def test_every_command_and_output_of_the_readme_is_one_the_quickstart_runs():
    shown = steps(README.read_text(encoding="utf-8"))
    queries = [command for command, out in shown if command.startswith("waterwhite query ") and out]
    assert len(queries) == 2, shown
    run_there = steps(PAGE.read_text(encoding="utf-8"))
    for step in shown:
        assert step in run_there, step[0]


def test_the_readme_links_the_moved_pages_and_keeps_the_limits_of_an_answer():
    text = README.read_text(encoding="utf-8")
    linked = set(re.findall(r"\]\(([^)#]+)\)", text))
    assert {"docs/quickstart.md", "docs/limits.md", "docs/costs.md", "docs/status.md",
            "docs/install.md"} <= linked
    assert not [path for path in linked if not (ROOT / path).is_file()]
    for word in (v.CONTAINS, v.MAY_CONTAIN, v.DOES_NOT_CONTAIN, v.NOT_COVERED):
        assert f"| {word} |" in text, word
    for limit in ("not about the world", "No defence against someone editing the database",
                  "No claim of legal compliance", "does not do the rebuilding"):
        assert limit in text, limit
