"""``ingest-parquet`` and ``parquet.ingest_parquet`` (docs/parquet.md). Needs pyarrow, the
optional ``parquet`` extra; what holds without it is in test_parquet_optional.py.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import pytest

from waterwhite import cli, parquet
from waterwhite.errors import InputNotRead, InvalidRecord, WriteRefused
from waterwhite.store import Store

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

NORMALISER = "control-chars/1"
TEXTS = ["alpha one", "alpha two\nsecond line é \u2028 end", 'alpha "three" \\ back', None, "alpha five"]


def table(texts=TEXTS, kind=None) -> "pa.Table":
    return pa.table({"id": list(range(len(texts))), "text": pa.array(texts, kind or pa.string())})


def written(path: Path, made: "pa.Table", **how) -> Path:
    pq.write_table(made, path, **how)
    return path


@pytest.fixture
def store(tmp_path):
    with Store.create(tmp_path / "s.db", normaliser=NORMALISER) as made:
        yield made


def ingest(store, path: Path, out: Path, **over):
    asked = {"source": "A", "member": "A/r1", "revision": "r1", "name": "src/A"} | over
    return parquet.ingest_parquet(store, path, out, **asked)


def run(*argv: str) -> tuple[int, dict | str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(list(argv), stdout=out, stderr=err)
    said = out.getvalue() or err.getvalue()
    return code, json.loads(said) if said.startswith("{") else said


def test_the_output_is_one_line_a_row_and_a_null_stays_null(store, tmp_path, monkeypatch):
    monkeypatch.setattr(parquet, "BATCH_ROWS", 2)  # several batches
    source = written(tmp_path / "a.parquet", table())
    made = ingest(store, source, tmp_path / "a.jsonl")
    lines = (tmp_path / "a.jsonl").read_bytes().split(b"\n")
    assert lines.pop() == b""
    assert [json.loads(line) for line in lines] == [{"text": t} for t in TEXTS]
    assert lines[3] == b'{"text": null}'
    assert (made.records, made.null_lines, made.null_lines_argument) == (5, (4,), "src/A:4")
    assert store.occurrence_count(made.instance) == 5
    assert store.member("A/r1").source == "A"
    note = json.loads((tmp_path / "a.jsonl.note.json").read_text(encoding="utf-8"))
    assert note == {
        "parquet_digest": hashlib.sha256(source.read_bytes()).hexdigest(), "rows": 5,
        "column": "text",
        "output_digest": hashlib.sha256((tmp_path / "a.jsonl").read_bytes()).hexdigest()}
    assert (made.parquet_digest, made.content_digest) == (note["parquet_digest"], note["output_digest"])
    assert not list(tmp_path.glob(".waterwhite-*"))


def test_the_same_rows_in_the_same_order_give_the_same_bytes(store, tmp_path):
    ways = {
        "plain": (table(), {}),
        "groups": (table(), {"row_group_size": 2}),
        "zstd": (table(), {"compression": "zstd"}),
        "large": (table(kind=pa.large_string()), {}),
        "dictionary": (table().set_column(1, "text", table()["text"].dictionary_encode()), {}),
    }
    digests = {}
    for way, (made, how) in ways.items():
        source = written(tmp_path / f"{way}.parquet", made, **how)
        digests[way] = ingest(store, source, tmp_path / f"{way}.jsonl",
                              member=f"A/{way}", name=way).content_digest
    assert len(set(digests.values())) == 1, digests
    swapped = written(tmp_path / "swapped.parquet", table().take([1, 0, 2, 3, 4]))
    other = ingest(store, swapped, tmp_path / "swapped.jsonl", member="A/swapped", name="swapped")
    assert other.content_digest != digests["plain"]


def test_the_same_call_again_and_after_a_rewrite_is_the_same_artifact(store, tmp_path):
    out = tmp_path / "a.jsonl"
    first = ingest(store, written(tmp_path / "a.parquet", table()), out)
    again = ingest(store, tmp_path / "a.parquet", out)
    written(tmp_path / "a.parquet", table(), row_group_size=1)
    rewritten = ingest(store, tmp_path / "a.parquet", out)
    assert first.instance == again.instance == rewritten.instance
    assert rewritten.parquet_digest != first.parquet_digest
    note = json.loads((tmp_path / "a.jsonl.note.json").read_text(encoding="utf-8"))
    assert note["parquet_digest"] == rewritten.parquet_digest


def test_a_column_is_named_and_a_dot_in_its_name_is_no_path(store, tmp_path):
    made = pa.table({"a": pa.array([{"b": "nested"}, {"b": "nested"}]), "a.b": ["flat one", "flat two"]})
    ingest(store, written(tmp_path / "a.parquet", made), tmp_path / "a.jsonl", column="a.b")
    assert (tmp_path / "a.jsonl").read_text(encoding="utf-8") == (
        '{"text": "flat one"}\n{"text": "flat two"}\n')


def bad_utf8() -> "pa.Array":
    return pa.array([b"fine", b"\xff"], pa.binary()).view(pa.string())


REFUSED = {
    "no such column": (table(), {"column": "body"}, "has no column 'body'; its columns are: id, text"),
    "a number column": (table(), {"column": "id"}, "is not a text column: its type is int64"),
    "a binary column": (table([b"x"], pa.binary()), {}, "is not a text column"),
    "a list column": (table([["x"]], pa.list_(pa.string())), {}, "is not a text column"),
    "a struct column": (table([{"c": "x"}], pa.struct([("c", pa.string())])), {}, "is not a text column"),
    "only nulls": (table([None, None]), {}, "holds no text in the column 'text': 2 rows, 2 of them null"),
    "a column of the null type": (table([None], pa.null()), {}, "holds no text"),
    "only empty texts": (table(["", None]), {}, "holds no text"),
    "no rows": (table([]), {}, "holds no text in the column 'text': 0 rows"),
    "bytes that are not UTF-8": (pa.table({"text": bad_utf8()}), {}, "not UTF-8"),
}


def nothing_was_left(store, folder: Path, expect: set[str]) -> None:
    assert {p.name for p in folder.iterdir() if not p.name.startswith("s.db")} == expect
    assert list(store.artifacts()) == [] and store.member("A/r1") is None
    assert list(store.sources()) == []


@pytest.mark.parametrize("case", REFUSED)
def test_a_refused_file_leaves_nothing(store, tmp_path, monkeypatch, case):
    monkeypatch.setattr(parquet, "BATCH_ROWS", 1)
    made, over, said = REFUSED[case]
    source = written(tmp_path / "a.parquet", made)
    with pytest.raises(InputNotRead, match=said.replace("(", r"\(")):
        ingest(store, source, tmp_path / "a.jsonl", **over)
    nothing_was_left(store, tmp_path, {"a.parquet"})


def test_a_file_that_is_no_parquet_file_or_no_file_is_refused(store, tmp_path):
    (tmp_path / "a.parquet").write_bytes(b'{"text": "a line"}\n')
    with pytest.raises(InputNotRead, match="cannot be read as Parquet"):
        ingest(store, tmp_path / "a.parquet", tmp_path / "a.jsonl")
    with pytest.raises(InputNotRead, match="there is no file"):
        ingest(store, tmp_path / "gone.parquet", tmp_path / "a.jsonl")
    nothing_was_left(store, tmp_path, {"a.parquet"})


def test_no_other_file_is_written_over(store, tmp_path):
    source = written(tmp_path / "a.parquet", table())
    before = source.read_bytes()
    (tmp_path / "out.jsonl").write_text("theirs\n", encoding="utf-8")
    (tmp_path / "b.jsonl.note.json").write_text("theirs too\n", encoding="utf-8")
    for out in (tmp_path / "out.jsonl", source, tmp_path / "b.jsonl"):
        with pytest.raises(InvalidRecord, match="is not written over"):
            ingest(store, source, out)
    assert (tmp_path / "out.jsonl").read_text(encoding="utf-8") == "theirs\n"
    assert source.read_bytes() == before
    assert (tmp_path / "b.jsonl.note.json").read_text(encoding="utf-8") == "theirs too\n"
    nothing_was_left(store, tmp_path, {"a.parquet", "out.jsonl", "b.jsonl.note.json"})


def test_an_output_that_cannot_be_written_is_refused(store, tmp_path):
    source = written(tmp_path / "a.parquet", table())
    with pytest.raises(InvalidRecord, match="there is no folder"):
        ingest(store, source, tmp_path / "nowhere" / "a.jsonl")
    (tmp_path / "shut").mkdir(mode=0o500)
    if os.access(tmp_path / "shut", os.W_OK):
        pytest.skip("this user can write any folder")
    with pytest.raises(WriteRefused, match="the output cannot be written"):
        ingest(store, source, tmp_path / "shut" / "a.jsonl")
    nothing_was_left(store, tmp_path, {"a.parquet", "shut"})


def test_a_parquet_file_that_changes_while_it_is_read_is_refused(store, tmp_path, monkeypatch):
    source = written(tmp_path / "a.parquet", table())
    read = parquet._texts

    def then_rewritten(path, column):
        yield from read(path, column)
        written(source, table(["another"]))

    monkeypatch.setattr(parquet, "_texts", then_rewritten)
    with pytest.raises(InputNotRead, match="changed while it was read"):
        ingest(store, source, tmp_path / "a.jsonl")
    nothing_was_left(store, tmp_path, {"a.parquet"})


def test_what_the_store_refuses_leaves_no_output(store, tmp_path):
    source = written(tmp_path / "a.parquet", table())
    ingest(store, source, tmp_path / "a.jsonl")
    other = written(tmp_path / "b.parquet", table(["other rows"]))
    held = list(store.artifacts())
    # The member is taken by another source; the artifact name by other contents.
    with pytest.raises(InvalidRecord, match="registered already"):
        ingest(store, other, tmp_path / "b.jsonl", source="B", name="src/B")
    with pytest.raises(WriteRefused):
        ingest(store, other, tmp_path / "b.jsonl", member="A/r2")
    assert list(store.artifacts()) == held and store.member("A/r2") is None
    assert not (tmp_path / "b.jsonl").exists() and not (tmp_path / "b.jsonl.note.json").exists()
    assert not list(tmp_path.glob(".waterwhite-*"))


def test_the_command_converts_and_names_the_null_lines(tmp_path):
    db = str(tmp_path / "s.db")
    assert run("init", "--normaliser", NORMALISER, "--store", db)[0] == 0
    source = str(written(tmp_path / "a.parquet", table([None, "text", None])))
    asked = ["ingest-parquet", source, "--out", str(tmp_path / "a.jsonl"), "--source", "A",
             "--member", "A/r1", "--revision", "r1", "--store", db]
    code, said = run(*asked)
    assert code == 0, said
    assert (said["records"], said["null_rows"], said["null_lines"]) == (3, 2, "A/r1:1,3")
    code, text = run(*asked, "--format", "text")
    assert code == 0 and "--holds-no-record A/r1:1,3" in text and "yourself" in text
    code, said = run(*asked, "--column", "body")
    assert (code, said["error"]) == (4, "input not read")


def test_from_parquet_to_contains_does_not_contain_and_may_contain(tmp_path):
    """Source A has a null in its third row. The pipeline reads the Parquet files itself and
    writes the release; the store holds only the conversions."""
    db = str(tmp_path / "s.db")
    assert run("init", "--normaliser", NORMALISER, "--store", db)[0] == 0
    sources = {"A": ["a kept", "a dropped", None], "B": ["b kept"]}
    for source, texts in sources.items():
        written(tmp_path / f"{source}.parquet", table(texts))
        code, said = run("ingest-parquet", str(tmp_path / f"{source}.parquet"),
                         "--out", str(tmp_path / f"{source}.jsonl"), "--source", source,
                         "--member", f"{source}/r1", "--revision", "r1",
                         "--name", f"src/{source}", "--store", db)
        assert code == 0, said
    (tmp_path / "release.jsonl").write_text(
        '{"text": "a kept"}\n{"text": "b kept"}\n', encoding="utf-8")
    assert run("recover", "file", str(tmp_path / "release.jsonl"), "--name", "release",
               "--role", "release", "--store", db)[0] == 0
    copy = ["recover", "copy-step", "release", "--input", "src/A", "--input", "src/B",
            "--step-name", "copy", "--store", db]

    def answer(record: str) -> str:
        code, said = run("query", "withdraw", "A", "--artifact", "release", "--record", record,
                         "--store", db)
        assert code == 0, said
        return said["answer"]

    # The null is unread, so nothing is linked and nothing is ruled out.
    code, said = run(*copy)
    assert code == 0 and said["recovered"] == 0, said
    assert answer("src/A:L1") == answer("src/A:L2") == "may contain"
    # The user states that the row holds no record.
    code, said = run(*copy, "--holds-no-record", "src/A:3")
    assert code == 0 and said["recovered"] == 2, said
    assert answer("src/A:L1") == "contains"
    assert answer("src/A:L2") == "does not contain"
