"""``verify`` through the command, where a line of a compared file cannot be read: it is
compared by its bytes, and without its byte-identical partner the file is not compared and
``--require-held`` does not hold."""

from __future__ import annotations

import json

import pytest
import rb_kit
import ww_world as ww
from rb_kit import hand_report, run, sides_document, write_json, write_lines

from waterwhite import capture
from waterwhite import vocabulary as v

CLEAN = ["passage X", "z one", "z two"]


@pytest.fixture
def plain_world(tmp_path):
    """The world before any successor is registered."""
    built = rb_kit.build(tmp_path / "w", successors=False)
    yield built
    built.store.close()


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


JUNK = "line Z-1 was never written as a record"


def with_junk_successor(world, tmp_path) -> str:
    """Register a successor of R1 whose file carries the junk line, as a release keeps a
    junk line of a source on, and give its text: the repaired side must be this file."""
    b, z = world["src/B"], world["src/Z"]
    content = lines(CLEAN) + JUNK + "\n"
    path = world.folder / "successors/R1.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    capture.record_jsonl(
        world.store, path, name="successor of R1", role=v.ROLE_RELEASE, step=ww.step("release", "R1"),
        inputs=[b, z], edges=[ww.copy_edge(1, ww.ref(b, 1)), ww.copy_edge(2, ww.ref(z, 1)),
                              ww.copy_edge(3, ww.ref(z, 2)), ww.copy_edge(4, ww.ref(z, 2))])
    return content


def outcome(document):
    (entry,) = document["releases"]
    return document["multisets"], entry["equal"], entry.get("unread_compared_by_bytes", 0)


def test_the_same_unread_line_on_both_sides_holds_under_require_held(plain_world, tmp_path):
    content = with_junk_successor(plain_world, tmp_path)
    code, document, err = verified(plain_world, tmp_path, content, JUNK + "\n" + lines(CLEAN))
    assert code == 0, err
    assert outcome(document) == ("equal", True, 1)
    assert [d for d in document["differences"] if d["artifact"] == "R1"] == []


@pytest.mark.parametrize("repaired, reference", [
    (JUNK + "\n", ""), ("", JUNK + "\n"), (JUNK + "\n" + JUNK + "\n", JUNK + "\n"),
    (JUNK + "\n", JUNK + " \n"),
], ids=["repaired only", "reference only", "twice against once", "a space more"])
def test_an_unread_line_without_its_partner_is_not_equal(repair_world, tmp_path, repaired, reference):
    code, document, err = verified(repair_world, tmp_path, lines(CLEAN) + repaired,
                                   lines(CLEAN) + reference)
    assert code == 5, err
    assert outcome(document)[:2] == ("not compared", None)
    assert document["differing_records"] == 0
    (note,) = [d["note"] for d in document["differences"] if d["artifact"] == "R1"]
    assert "no byte-identical line on the other side" in note
    assert "multisets: not compared" in err


@pytest.mark.parametrize("repaired, reference", [
    (JUNK + "\r\n", JUNK + "\n"), (JUNK, JUNK + "\n"), (JUNK, JUNK + "\r\n"),
], ids=["crlf and lf", "no ending and lf", "no ending and crlf"])
def test_a_line_ending_decides_nothing(repair_world, tmp_path, repaired, reference):
    code, document, err = verified(repair_world, tmp_path, lines(CLEAN) + repaired,
                                   lines(CLEAN) + reference)
    # The exit code is about the registered successor here, which carries no such line.
    assert outcome(document) == ("equal", True, 1)
    assert [d for d in document["differences"] if d["artifact"] == "R1"] == []


def test_the_text_output_says_how_many_lines_were_compared_by_their_bytes(plain_world, tmp_path):
    content = lines(CLEAN) + JUNK + "\n"
    with_junk_successor(plain_world, tmp_path)
    report = write_json(tmp_path / "report.json", hand_report(plain_world, [("R1", "rewrite", "successor of R1")]))
    (tmp_path / "R1.jsonl").write_text(content)
    sides = write_json(tmp_path / "sides.json", sides_document(
        {"R1": str(tmp_path / "R1.jsonl")}, {"R1": str(tmp_path / "R1.jsonl")}))
    code, out, err = run(plain_world, "verify", "--report", str(report), "--sides", str(sides),
                         "--format", "text")
    assert code == 0 and "R1: 1 lines that give no text, compared by their bytes" in out, out + err


def test_a_difference_among_the_lines_read_is_still_a_difference(plain_world, tmp_path):
    code, document, err = verified(plain_world, tmp_path, lines(CLEAN + ["one more"]) + "junk\n",
                                   lines(CLEAN))
    assert code == 5, err
    assert document["multisets"] == "differ" and document["releases"][0]["equal"] is False
