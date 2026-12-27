"""An input of a recovered step with a line that cannot be read. Such a line (not blank, and
no text in the field that is read: another field, no JSON, no string) could hold any text, so
no record is linked while a named input holds one. A blank line, or a text that is empty after
the normaliser, is known to hold nothing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from waterwhite import capture, coverage, recovery, requests
from waterwhite.errors import InputNotRead
from waterwhite.rebuild import verify_sides
from waterwhite.store import Store

SHARED = "a sentence two sources hold"
STEP = capture.step_ref("export", "1")


def write(path: Path, *lines) -> Path:
    """Each line: a dict written as JSON, or text written as it is."""
    path.write_text("".join(
        (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))
    return path


@pytest.fixture
def store(tmp_path):
    Store.create(tmp_path / "evidence.db", normaliser="control-chars/1").close()
    with Store.open(tmp_path / "evidence.db") as made:
        yield made


def sources(store, folder, a_lines, b_lines, release_lines):
    """Sources A and B as ingested, and a release a step wrote that nobody recorded. A file
    that the tool no longer takes at ingest is what an earlier build registered: the tests
    of that are in the store's folder."""
    capture.ingest_jsonl(store, write(folder / "A.jsonl", *a_lines), source="A", member="A/r1",
                         revision="r1", name="src/A")
    capture.ingest_jsonl(store, write(folder / "B.jsonl", *b_lines), source="B", member="B/r1",
                         revision="r1", name="src/B")
    recovery.register_found_file(store, write(folder / "release.jsonl", *release_lines),
                                 name="release", role="release")


def recovered(store):
    return recovery.recover_copy_step(store, "release", ["src/A", "src/B"], step=STEP)


def asked(store, source: str) -> str:
    return coverage.answer(store, "release", requests.withdraw(store, source)).to_json()["answer"]


@pytest.mark.parametrize("unread", [
    {"content": SHARED}, "not json {", {"text": None}, {"text": 7}, "[1, 2]", "\udcff"],
    ids=["another field", "no JSON", "null", "a number", "no object", "not UTF-8"])
def test_one_line_that_cannot_be_read_links_no_record(store, tmp_path, unread):
    if unread == "\udcff":
        b = tmp_path / "B-bytes.jsonl"
        b.write_bytes(b'{"text": "only in B"}\n\xff\xfe\n')
        capture.ingest_jsonl(store, write(tmp_path / "A.jsonl", {"text": SHARED}), source="A",
                             member="A/r1", revision="r1", name="src/A")
        capture.ingest_jsonl(store, b, source="B", member="B/r1", revision="r1", name="src/B")
        recovery.register_found_file(store, write(tmp_path / "release.jsonl", {"text": SHARED}),
                                     name="release", role="release")
    else:
        sources(store, tmp_path, [{"text": SHARED}], [{"text": "only in B"}, unread], [{"text": SHARED}])
    result = recovered(store)
    assert (result.recovered, result.candidates, result.no_edge) == (0, 0, 1)
    assert result.unread_input_lines == 1
    assert (asked(store, "A"), asked(store, "B")) == ("may contain", "may contain")


def test_a_candidate_set_is_not_complete_either(store, tmp_path):
    # The text is on two readable lines of A. Without the unread line a withdrawal of B
    # would read "does not contain": both candidates are of A.
    sources(store, tmp_path, [{"text": SHARED}, {"text": SHARED}],
            [{"text": "only in B"}, {"content": SHARED}], [{"text": SHARED}])
    result = recovered(store)
    assert (result.candidates, result.no_edge) == (0, 1)
    assert asked(store, "B") == "may contain"


def test_a_blank_line_and_an_empty_text_change_nothing(store, tmp_path):
    sources(store, tmp_path, [{"text": SHARED}],
            [{"text": "only in B"}, "", "  \r", {"text": ""}], [{"text": SHARED}])
    result = recovered(store)
    assert (result.recovered, result.unread_input_lines) == (1, 0)
    assert (asked(store, "A"), asked(store, "B")) == ("contains", "does not contain")


@pytest.mark.parametrize("b_lines", [
    [{"content": SHARED}, {"content": "only in B"}], ["PAR1\x15\x04", "\x00\x00"]],
    ids=["another field", "no JSON at all"])
def test_an_input_with_no_readable_text_is_refused(store, tmp_path, b_lines):
    sources(store, tmp_path, [{"text": SHARED}], [{"text": "only in B"}], [{"text": SHARED}])
    unread = write(tmp_path / "unread.jsonl", *b_lines)
    with pytest.raises(InputNotRead):
        recovery.register_found_file(store, unread, name="unread")
    with pytest.raises(InputNotRead):
        capture.ingest_jsonl(store, unread, source="B", member="B/r2", revision="r2")
    with pytest.raises(InputNotRead):
        capture.record_jsonl(store, unread, name="unread", role="intermediate", step=STEP,
                             inputs=(), edges=())
    assert store.artifact("unread") is None and store.member("B/r2") is None
    # Meant, and said so: registered, and still no input that a record can be linked past.
    recovery.register_found_file(store, unread, name="unread", allow_no_text=True)
    with pytest.raises(InputNotRead) as refused:
        recovery.recover_copy_step(store, "release", ["src/A", "unread"], step=STEP)
    assert "unread" in str(refused.value) and "text field" in str(refused.value)
    assert list(store.edges(store.artifact("release").instance_id)) == []


def test_a_cleaning_step_does_not_link_past_an_unread_line_its_log_does_not_name(store, tmp_path):
    for name in ("earlier", "logged"):
        recovery.register_found_file(
            store, write(tmp_path / f"{name}.jsonl", {"text": SHARED}, {"other": name}), name=name)
        recovery.register_found_file(
            store, write(tmp_path / f"{name}.out.jsonl", {"text": SHARED}, {"text": ""}), name=f"{name}.out")
    silent = recovery.recover_sanitizer(store, "earlier.out", "earlier", step=STEP)
    assert (silent.recovered, silent.unread_input_lines) == (0, 1)
    log = write(tmp_path / "log.jsonl", {"line": 2, "reason": "sanitizer skip"})
    named = recovery.recover_sanitizer(store, "logged.out", "logged", step=STEP, log_path=log)
    assert (named.recovered, named.unread_input_lines) == (1, 0)


def test_verify_does_not_read_two_different_unread_files_as_equal(store, tmp_path):
    repaired = write(tmp_path / "repaired.jsonl", {"content": "the withdrawn text"})
    reference = write(tmp_path / "reference.jsonl", {"content": "something else"})
    entry, differences = verify_sides._compare_files(store, "release", repaired, reference, "text")
    assert entry["equal"] is None and "not compared: 1 lines" in differences[0]["note"]
    # The same unreadable line on both sides is not compared either; a blank one is no difference.
    junk = write(tmp_path / "junk.jsonl", "not json {", {"text": "kept"})
    assert verify_sides._compare_files(store, "release", junk, junk, "text")[0]["equal"] is None
    blank = write(tmp_path / "blank.jsonl", "", {"text": "kept"}, {"text": ""})
    entry, differences = verify_sides._compare_files(store, "release", blank, blank, "text")
    assert entry["equal"] is True and differences == []
