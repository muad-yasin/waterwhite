"""``verify`` through the command, where a line of a compared file cannot be read: the file
is not compared, and ``--require-held`` does not hold."""

from __future__ import annotations

import json

from rb_kit import hand_report, run, sides_document, write_json, write_lines

CLEAN = ["passage X", "z one", "z two"]


def verified(world, tmp_path, repaired: str, reference: str, *more: str):
    report = hand_report(world, [("R1", "rewrite", "successor of R1")])
    for side, content in (("repaired", repaired), ("reference", reference)):
        (tmp_path / side).mkdir(exist_ok=True)
        (tmp_path / side / "R1.jsonl").write_text(content)
    sides = sides_document({"R1": str(tmp_path / "repaired/R1.jsonl")},
                           {"R1": str(tmp_path / "reference/R1.jsonl")})
    code, out, err = run(world, "verify", "--report", str(write_json(tmp_path / "report.json", report)),
                         "--sides", str(write_json(tmp_path / "sides.json", sides)),
                         "--require-held", *more)
    return code, json.loads(out), err


def lines(texts, field: str = "text") -> str:
    return "".join(json.dumps({field: text}) + "\n" for text in texts)


def test_two_different_files_read_with_a_field_neither_has_are_not_equal(repair_world, tmp_path):
    code, document, err = verified(repair_world, tmp_path, lines(["the withdrawn text"], "content"),
                                   lines(["something else"], "content"))
    assert code == 5, err
    assert document["multisets"] == "not compared"
    assert document["releases"][0]["equal"] is None
    (note,) = [d["note"] for d in document["differences"] if d["artifact"] == "R1"]
    assert "not compared: 1 lines of the repaired file and 1 of the reference file" in note
    assert "multisets: not compared" in err


def test_the_same_unreadable_line_on_both_sides_is_not_equal_either(repair_world, tmp_path):
    content = lines(CLEAN) + "not json {\n"
    code, document, err = verified(repair_world, tmp_path, content, content)
    assert code == 5, err
    assert document["multisets"] == "not compared"


def test_a_difference_among_the_lines_read_is_still_a_difference(repair_world, tmp_path):
    code, document, err = verified(repair_world, tmp_path, lines(CLEAN + ["one more"]) + "junk\n",
                                   lines(CLEAN))
    assert code == 5, err
    assert document["multisets"] == "differ" and document["releases"][0]["equal"] is False
