"""A store made before version 6 may hold a recovered link that left an unreadable input
line out. ``migrate`` reads the files again and holds such links weak; running the recovery
again with every input read in full replaces them."""

from __future__ import annotations

import io
import json
import sqlite3

import pytest

from waterwhite import capture, cli, coverage, recovery, requests
from waterwhite.store import Store
from waterwhite.store import _unread

SHARED = "a sentence two sources hold"
STEP = capture.step_ref("export", "1")


def write(path, *lines):
    path.write_text("".join(
        (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))
    return path


def old_store(folder, monkeypatch, b_lines, text_field="text"):
    """A, B and a release, recovered the way the code before version 6 did it (no input
    line counted), then taken back to the version-5 tables."""
    db = folder / "evidence.db"
    Store.create(db, normaliser="control-chars/1").close()
    with monkeypatch.context() as old, Store.open(db) as store:
        old.setattr("waterwhite.recovery._match.unread_lines", lambda *args: None)
        for name, lines in (("A", [{text_field: SHARED}, ""]), ("B", b_lines)):
            capture.ingest_jsonl(store, write(folder / f"{name}.jsonl", *lines), source=name,
                                 member=f"{name}/r1", revision="r1", name=name, text_field=text_field,
                                 allow_no_text=True)
        recovery.register_found_file(store, write(folder / "release.jsonl", {text_field: SHARED}),
                                     name="release", role="release", text_field=text_field)
        made = recovery.recover_copy_step(store, "release", ["A", "B"], step=STEP,
                                          text_field=text_field)
        assert made.recovered == 1
    raw = sqlite3.connect(db)
    raw.executescript("DROP TABLE weak_link; DROP TABLE file_text; DROP TABLE stated_no_record; "
                      "UPDATE meta SET value = '5' WHERE key = 'schema_version';")
    raw.close()
    return db


def asked(db, source):
    with Store.open(db, readonly=True) as store:
        return coverage.answer(store, "release", requests.withdraw(store, source)).to_json()


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(list(argv), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_migrate_holds_the_links_weak_and_says_so(tmp_path, monkeypatch):
    db = old_store(tmp_path, monkeypatch, [{"text": "only in B"}, {"content": SHARED}])
    code, out, err = run("migrate", "--store", str(db))
    assert code == 0, err
    said = json.loads(out)
    assert said["weak_links"] == [{"artifact": "release", "links": 1}]
    assert said["unread_files"] == [{"name": "B", "unread_lines": 1, "read_again": True}]
    note = said["migrated"]["note"]
    assert "1 recovered link is now held weak" in note and "recover copy-step" in note
    assert "B (1 line)" in note and "release" in note
    for source in ("A", "B"):
        answer = asked(db, source)
        assert answer["answer"] == "may contain"
        assert "B (1 line)" in json.dumps(answer)
    code, out, err = run("migrate", "--store", str(db))  # a second time changes nothing
    assert code == 0 and json.loads(out)["steps_run"] == 0, err
    code, out, err = run("check", "--store", str(db))
    assert code == 0 and json.loads(out)["weak_links"] == [{"artifact": "release", "links": 1}], err
    code, out, err = run("report", "withdraw", "B", "--store", str(db))
    assert code == 0, err
    (entry,) = [e for e in json.loads(out)["artifacts"] if e["artifact"] == "release"]
    assert entry["action"] == "unresolved", entry


def test_a_command_that_migrates_on_the_way_says_so_too(tmp_path, monkeypatch):
    db = old_store(tmp_path, monkeypatch, [{"text": "only in B"}, "not json {"])
    code, out, err = run("recover", "copy-step", "release", "--input", "A", "--input", "B",
                         "--step-name", "export", "--store", str(db))
    assert code == 0, err
    said = json.loads(out)
    assert "1 recovered link is now held weak" in said["migrated"]["note"]
    # With B still unread the run links nothing and the link stays weak.
    assert (said["recovered"], said["no_edge"], said["unread_input_lines"],
            said["weak_links_cleared"]) == (0, 1, 1, 0)
    assert asked(db, "B")["answer"] == "may contain"


@pytest.mark.parametrize("repaired, b_answer", [("something else", "does not contain"),
                                                (SHARED, "may contain")])
def test_the_recovery_run_again_with_the_file_repaired_replaces_the_weak_link(
        tmp_path, monkeypatch, repaired, b_answer):
    db = old_store(tmp_path, monkeypatch, [{"text": "only in B"}, {"content": SHARED}])
    Store.migrate(db)
    with Store.open(db) as store:
        capture.ingest_jsonl(store, write(tmp_path / "B2.jsonl", {"text": "only in B"}, {"text": repaired}),
                             source="B", member="B/r1-repaired", revision="r1", name="B2")
        made = recovery.recover_copy_step(store, "release", ["A", "B2"], step=STEP)
        assert made.weak_links_cleared == 1 and not made.wrote_nothing
        assert store.weak_link_count() == 0
    answer = asked(db, "B")["answer"]
    if repaired == SHARED:  # twins in A and B: the link names both and B is not proven absent
        assert answer != "does not contain"
    else:
        assert answer == b_answer and asked(db, "A")["answer"] == "contains"


@pytest.mark.parametrize("text_field", ["text", "body"])
def test_blank_lines_alone_leave_the_old_links_standing(tmp_path, monkeypatch, text_field):
    db = old_store(tmp_path, monkeypatch, [{text_field: "only in B"}, "", {text_field: ""}], text_field)
    code, out, err = run("migrate", "--store", str(db))
    assert code == 0, err
    said = json.loads(out)
    assert "weak_links" not in said and "unread_files" not in said
    assert "none of its answers changes" in said["migrated"]["note"]
    assert (asked(db, "A")["answer"], asked(db, "B")["answer"]) == ("contains", "does not contain")


def test_a_file_that_is_away_at_migrate_counts_as_unread(tmp_path, monkeypatch):
    db = old_store(tmp_path, monkeypatch, [{"text": "only in B"}, ""])
    (tmp_path / "B.jsonl").rename(tmp_path / "B.elsewhere")
    code, out, err = run("migrate", "--store", str(db))
    assert code == 0, err
    said = json.loads(out)
    assert said["unread_files"] == [{"name": "B", "unread_lines": 1, "read_again": False}]
    assert "not read again" in said["migrated"]["note"]
    assert asked(db, "B")["answer"] == "may contain"


def test_a_migration_that_stops_leaves_the_store_at_its_old_version(tmp_path, monkeypatch):
    db = old_store(tmp_path, monkeypatch, [{"text": "only in B"}, {"content": SHARED}])

    def stop(*args):
        raise RuntimeError("stopped")

    with monkeypatch.context() as broken:
        broken.setattr(_unread, "_read_again", stop)
        with pytest.raises(RuntimeError, match="stopped"):
            Store.migrate(db)
    raw = sqlite3.connect(db)
    tables = {row[0] for row in raw.execute("SELECT name FROM sqlite_master")}
    version = raw.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0]
    raw.close()
    assert version == "5" and not tables & {"file_text", "weak_link"}
    Store.migrate(db)
    assert asked(db, "B")["answer"] == "may contain"


def test_a_statement_clears_the_weak_link_and_the_answer_names_it(tmp_path, monkeypatch):
    db = old_store(tmp_path, monkeypatch, [{"text": "only in B"}, "a line a tool wrote into the file"])
    Store.migrate(db)
    with Store.open(db) as store:
        made = recovery.recover_copy_step(store, "release", ["A", "B"], step=STEP,
                                          holds_no_record={"B": [2]})
        assert made.weak_links_cleared == 1 and store.weak_link_count() == 0
    answer = asked(db, "B")
    assert answer["answer"] == "does not contain"
    assert answer["scope"]["stated_no_record"][0]["lines"] == [2]
    assert asked(db, "A")["answer"] == "contains"
