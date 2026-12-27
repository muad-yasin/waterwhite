"""Judging by kinds (``coverage._kinds``) against the walk record by record
(``Session(..., reference=True)``), on a store with many records of the same kind,
healthy and damaged from outside the write API.

What is compared: every answer (or the fault raised), and every record and document by
itself: verdict, jobs, notes and sources. An artifact's answer alone would hide a record
judged wrongly behind a record that decides the answer.
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import sqlite3
from pathlib import Path
from unittest import mock

import pytest
import ww_world
from ww_world import copy_edge, generation_edge, record, recovered, ref, step, twins

from waterwhite import coverage, requests
from waterwhite import vocabulary as v
from waterwhite.coverage import _kinds
from waterwhite.errors import StoreWrittenDuringQuery
from waterwhite.records import EdgeInput, EdgeRecord, HarnessLog, MapRow, SnapshotShard
from waterwhite.store import _columns
from waterwhite.store._integrity import IntegrityMixin
from waterwhite.store._reading import Reading
from waterwhite.store.store import Store
from waterwhite.store.views import StoredEdge

ARTIFACTS = ("E@6", "mix", "shard-R", "R", "gen/G", "gen/H", "mid/U", "src/A", "src/Z")
READ_STEPS = (1, 2, 6, 7, 9, 15, 22, 23)  # the ordinals the run's steps read


def _build(folder: Path) -> dict[str, str]:
    """Groups of records that nothing tells apart but their names: paraphrases of A and of
    Z (G, a job each), outputs of two inputs of which one was used (H), deduplicated pairs
    (U), and a release R of copies of them all."""
    store = Store.create(folder / "store.db", normaliser=ww_world.NORMALISER,
                         verified_joins=[ww_world.JOIN])
    made: dict[str, str] = {}
    a = made["A"] = ww_world.ingest(store, folder / "A.jsonl", [f"a {n}" for n in range(1, 11)], "A", "src/A")
    z = made["Z"] = ww_world.ingest(store, folder / "Z.jsonl", [f"z {n}" for n in range(1, 11)], "Z", "src/Z")
    ww_world.ingest(store, folder / "Q.jsonl", ["q"], "Q", "src/Q")

    origins = [ref(a, n) for n in range(1, 5)] + [ref(z, n) for n in range(5, 9)]
    g = made["G"] = record(
        store, folder / "G.jsonl", [f"g {n}" for n in range(1, 9)], "gen/G", v.ROLE_INTERMEDIATE,
        step("generate", "G"), [a, z],
        [generation_edge(n, f"one-{n}", [o], [o]) for n, o in enumerate(origins, 1)],
    )
    pairs = [(ref(a, n), ref(z, n), ref(a, n) if n <= 3 else ref(z, n)) for n in range(1, 7)]
    h = made["H"] = record(
        store, folder / "H.jsonl", [f"h {n}" for n in range(1, 7)], "gen/H", v.ROLE_INTERMEDIATE,
        step("generate", "H"), [a, z],
        [generation_edge(n, f"two-{n}", [first, second], [used]) for n, (first, second, used)
         in enumerate(pairs, 1)],
    )
    merged = [
        EdgeRecord(f"L{n}", (EdgeInput(ref(a, n), selected=n <= 3), EdgeInput(ref(z, n), selected=n > 3)),
                   step("dedup"), parent_mode=v.MODE_ANY)
        for n in range(1, 7)
    ]
    u = made["U"] = record(
        store, folder / "U.jsonl", [f"u {n}" for n in range(1, 7)], "mid/U", v.ROLE_INTERMEDIATE,
        step("dedup", "U"), [a, z], merged)

    copied = [ref(g, n) for n in range(1, 9)] + [ref(h, n) for n in range(1, 7)]
    copied += [ref(u, n) for n in range(1, 7)] + [ref(a, 9), ref(a, 10), ref(z, 9), ref(z, 10)]
    r = made["R"] = record(
        store, folder / "R.jsonl", [f"r {n}" for n in range(1, len(copied) + 1)], "R", v.ROLE_RELEASE,
        step("release", "R"), [a, z, g, h, u], [copy_edge(n, p) for n, p in enumerate(copied, 1)])

    rows = [recovered(n, ref(r, n + 1)) for n in range(len(copied) - 2)]
    rows += [twins(22, ref(r, 1), ref(r, 5)), twins(23, ref(r, 2), ref(r, 6))]
    shard_id, digest = ww_world.shard(store, folder / "shard-R", "shard-R", [r], rows)
    mixture = store.register_mixture(
        name="mix", shards=[SnapshotShard(0, shard_id, "shard-R", digest)], settings={"mix": 1})
    numbers = range(1, len(READ_STEPS) + 1)
    ww_world.segment(store, "E", "E/seg-1", 0, mixture, None, [(n, 1, None) for n in numbers],
                     {n: (0, ordinal) for n, ordinal in zip(numbers, READ_STEPS)})
    store.register_checkpoint(name="E@6", segment="E/seg-1", step=len(READ_STEPS))
    made["shard"] = shard_id
    store.close()
    return made


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("kinds")
    return folder, _build(folder)


_copies = iter(range(10**6))


@pytest.fixture
def side_by_side(monkeypatch):
    """Read on several connections, as in a large store: this one is small."""
    monkeypatch.setattr(_columns, "TOGETHER_FROM_BYTES", 0)


def _damaged(folder: Path, statements=()) -> Path:
    """A copy of the store, beside it (its paths are relative), edited from outside."""
    target = folder / f"copy-{next(_copies)}.db"
    source = sqlite3.connect(folder / "store.db")
    raw = sqlite3.connect(target)
    with raw:
        source.backup(raw)
    source.close()
    raw.execute("PRAGMA foreign_keys=OFF")
    raw.execute("PRAGMA ignore_check_constraints=ON")
    for text, params in statements:
        raw.execute(text, params)
    raw.commit()
    raw.close()
    return target


def _fault(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _asked(store) -> list:
    return [requests.withdraw(store, "A"), requests.withdraw(store, "Z"), requests.withdraw(store, "Q"),
            requests.withdraw(store, "A", records=["src/A:L3"])]


def _answers(store, request, reference: bool) -> list[str]:
    found, session = [], None
    for name in ARTIFACTS:
        session = session or coverage.Session(store, request, reference=reference)
        try:
            found.append(json.dumps(coverage.answer(store, name, request, session=session).to_json()))
        except Exception as error:
            found.append(_fault(error))
            session = None
    return found


def _said(status) -> tuple:
    """What a verdict says that is not the name of a record."""
    return status.verdict, status.jobs, status.generation, status.sources, status.stated


def _each(store, request, made: dict[str, str], reference: bool) -> dict:
    """Every record and every document of the shard, judged by itself or by kinds."""
    found: dict = {}
    for name in ("A", "Z", "G", "H", "U", "R"):
        session = coverage.Session(store, request, reference=reference)
        try:
            statuses = None if reference else session.kinds.records(made[name])
            if statuses is None:
                statuses = (session.occurrence(o.ref) for o in store.occurrences(made[name]))
            found[name] = [_said(status) for status in statuses]
        except Exception as error:
            found[name] = _fault(error)
    session = coverage.Session(store, request, reference=reference)
    try:
        gate = session.shard_gate(made["shard"])
        if gate.missing is None:
            rows = None if reference else session.kinds.rows(gate)
            if rows is None:
                statuses = (session.document(gate, row) for row in store.map_rows(made["shard"]))
            else:
                judge = session.kinds.documents()
                statuses = (judge(gate, ordinal) for ordinal in rows)
            found["shard"] = [_said(status) for status in statuses]
    except Exception as error:
        found["shard"] = _fault(error)
    return found


def _compare(path: Path, made: dict[str, str], first: int | None = None, **how) -> None:
    """The first ``first`` of the requests, or all of them, put every way: record by
    record, by kinds, and by kinds out of the store's one reading of its tables."""
    store = Store.open(path, readonly=True, **how)
    read_at_once = Store.open(path, readonly=True, **how)
    try:
        for request in _asked(store)[:first]:
            asked = (request.source, request.records)
            assert _each(store, request, made, False) == _each(store, request, made, True), asked
            stated = _answers(store, request, True)
            assert _answers(store, request, False) == stated, asked
            with mock.patch.object(_columns, "TOGETHER_FROM_BYTES", 0):
                assert _answers(read_at_once, request, False) == stated, asked
    finally:
        store.close()
        read_at_once.close()


# --- The damages -------------------------------------------------------------------
# Each changes one thing of one record that a group of equals shares. ``child`` is the
# record, ``edge`` its edge, ``log`` its job's log, ``other`` some other record.


def _on_edge(sql: str, **more):
    return lambda at: [(sql, {**at, **more})]


DAMAGES = {
    **{f"label {word}": _on_edge("UPDATE edge SET label=:word WHERE edge_id=:edge", word=word)
       for word in (v.UNKNOWN, v.FILE_LEVEL, v.MAPPED, v.OBSERVED)},
    "derivation": _on_edge("UPDATE edge SET derivation='pointer' WHERE edge_id=:edge"),
    "verification failed": _on_edge("UPDATE edge SET verification='failed' WHERE edge_id=:edge"),
    "no verification": _on_edge("UPDATE edge SET verification=NULL WHERE edge_id=:edge"),
    "a word no list has": _on_edge("UPDATE edge SET label='sure' WHERE edge_id=:edge"),
    "any parent": _on_edge("UPDATE edge SET parent_mode='any' WHERE edge_id=:edge"),
    "every input used": _on_edge("UPDATE edge_input SET used=1 WHERE edge_id=:edge"),
    "no input used": _on_edge("UPDATE edge_input SET used=0 WHERE edge_id=:edge"),
    "selection turned": _on_edge("UPDATE edge_input SET selected=1-selected WHERE edge_id=:edge"),
    "one input gone": _on_edge(
        "DELETE FROM edge_input WHERE edge_id=:edge AND position="
        "(SELECT MAX(position) FROM edge_input WHERE edge_id=:edge)"),
    "no input": _on_edge("DELETE FROM edge_input WHERE edge_id=:edge"),
    "another parent": _on_edge(
        "UPDATE edge_input SET occurrence_id=:other WHERE edge_id=:edge AND position=0"),
    "an input more": _on_edge("INSERT INTO edge_input VALUES (:edge,99,:other,1,0)"),
    "a parent twice": _on_edge(
        "INSERT INTO edge_input SELECT edge_id,98,occurrence_id,0,0 FROM edge_input "
        "WHERE edge_id=:edge AND position=0"),
    "a parent that is gone": _on_edge(
        "UPDATE edge_input SET occurrence_id=999999 WHERE edge_id=:edge AND position=0"),
    "no edge": lambda at: [("DELETE FROM edge_input WHERE edge_id=:edge", at),
                           ("DELETE FROM edge WHERE edge_id=:edge", at)],
    "weak": _on_edge("INSERT OR IGNORE INTO weak_link VALUES (:child)"),
    "weak parent": _on_edge(
        "INSERT OR IGNORE INTO weak_link SELECT occurrence_id FROM edge_input "
        "WHERE edge_id=:edge AND position=0"),
    "a link to a source": _on_edge(
        "INSERT INTO source_link(artifact_id,occurrence_id,member_id,label,evidence,derivation,"
        "verification) SELECT artifact_id,occurrence_id,(SELECT member_id FROM member m JOIN source s "
        "USING(source_id) WHERE s.name='Q'),'unknown','x','none',NULL FROM occurrence "
        "WHERE occurrence_id=:child"),
    "harness in process": _on_edge("UPDATE harness_log SET harness='in-process' WHERE log_id=:log"),
    "hand-off not checked": _on_edge("UPDATE harness_log SET hand_off_checked=0 WHERE log_id=:log"),
    "no log": _on_edge("UPDATE edge SET log_id=NULL WHERE edge_id=:edge"),
    "a read outside": _on_edge(
        "INSERT INTO harness_read(log_id,seq,occurrence_id,outside_ref,refused) "
        "VALUES (:log,999,NULL,'x',0)"),
    "handed one more": _on_edge(
        "INSERT INTO harness_handed(log_id,occurrence_id,position) VALUES (:log,:other,999)"),
    "bound field off": _on_edge("UPDATE edge SET bound_established=0 WHERE edge_id=:edge"),
    "another job name": _on_edge("UPDATE edge SET job_name='zz' WHERE edge_id=:edge"),
}

# (artifact, line): the middle of a group of equals, and a release's copy
TARGETS = (("G", 3), ("G", 7), ("H", 2), ("H", 5), ("U", 2), ("U", 5), ("R", 7))


def _ids(path: Path, made: dict[str, str]) -> dict[tuple[str, int], dict[str, int]]:
    raw = sqlite3.connect(path)
    found = {}
    for name in ("A", "Z", "G", "H", "U", "R"):
        for line, child, edge, log in raw.execute(
            "SELECT CAST(substr(o.locator, 2) AS INTEGER), o.occurrence_id, e.edge_id, e.log_id "
            "FROM occurrence o JOIN artifact a ON a.artifact_id=o.artifact_id "
            "LEFT JOIN edge e ON e.child_id=o.occurrence_id WHERE a.instance_id=?", (made[name],)):
            found[name, line] = {"child": child, "edge": edge, "log": log}
    raw.close()
    return found


def test_the_healthy_store_is_judged_by_far_fewer_records(built, monkeypatch):
    folder, made = built
    judged = []
    real = coverage.Session.occurrence
    monkeypatch.setattr(coverage.Session, "occurrence",
                        lambda self, r: judged.append(r) or real(self, r))
    store = Store.open(folder / "store.db", readonly=True)
    session = coverage.Session(store, requests.withdraw(store, "A"))
    statuses = list(session.kinds.records(made["R"]))
    store.close()
    assert not session.kinds.declined and len(statuses) == 24
    assert len({r for r in judged if r.instance_id == made["R"]}) < 12
    assert any(status.jobs for status in statuses)  # the comparisons below have jobs to compare
    _compare(folder / "store.db", made)


@pytest.mark.parametrize("damage", DAMAGES)
def test_one_damaged_record_among_equals(built, damage):
    folder, made = built
    at = _ids(folder / "store.db", made)
    # one record of each group in one store, then the other groups in a second one
    for targets in (TARGETS[::2], TARGETS[1::2]):
        statements = []
        for target in targets:
            if ":log" in str(DAMAGES[damage](at[target])) and at[target]["log"] is None:
                continue
            other = at["Z" if target[1] < 5 else "A", 10]["child"]
            statements += DAMAGES[damage]({**at[target], "other": other})
        if statements:
            _compare(_damaged(folder, statements), made, first=2)  # A and Z


# Two different values no list has, or no column should hold, on two records of one group:
# they are not to count as the same.
ODD_PAIRS = {
    "words": ("UPDATE edge SET label='sure' WHERE edge_id=?", "UPDATE edge SET parent_mode='some' WHERE edge_id=?"),
    "one word each": ("UPDATE edge SET derivation='guess' WHERE edge_id=?",
                      "UPDATE edge SET verification='maybe' WHERE edge_id=?"),
    "used": ("UPDATE edge_input SET used='' WHERE edge_id=?", "UPDATE edge_input SET used='x' WHERE edge_id=?"),
    "selected": ("UPDATE edge_input SET selected='x' WHERE edge_id=?", "UPDATE edge_input SET selected='' WHERE edge_id=?"),
    "generation": ("UPDATE edge SET is_generation='x' WHERE edge_id=?", "UPDATE edge SET is_generation='1' || 'a' WHERE edge_id=?"),
    "job": ("UPDATE edge SET job_name=x'01' WHERE edge_id=?", "UPDATE edge SET job_name=x'' WHERE edge_id=?"),
}


@pytest.mark.parametrize("pair", ODD_PAIRS)
def test_two_odd_values_are_not_counted_as_the_same(built, pair):
    folder, made = built
    at = _ids(folder / "store.db", made)
    for group in (("G", 1, 2), ("G", 5, 6), ("H", 1, 2), ("U", 1, 2)):
        name, first, second = group
        for order in ((first, second), (second, first)):
            statements = [(sql, (at[name, line]["edge"],)) for sql, line in zip(ODD_PAIRS[pair], order)]
            _compare(_damaged(folder, statements), made, first=2)


@pytest.mark.parametrize("seed", range(3))
def test_several_damages_at_once(built, seed):
    folder, made = built
    at = _ids(folder / "store.db", made)
    pick = random.Random(seed)
    records = [key for key, found in at.items() if found["edge"] is not None]
    for _round in range(8):
        statements = []
        for _damage in range(pick.choice((1, 2, 3, 5))):
            kind = pick.randrange(6)
            if kind == 0:  # a map row
                ordinal = pick.randrange(24)
                statements.append(pick.choice((
                    ("UPDATE map_row SET label=? WHERE ordinal=?",
                     (pick.choice((v.UNKNOWN, v.CANDIDATES, v.FILE_LEVEL)), ordinal)),
                    ("UPDATE map_row SET parent_occurrence_id=? WHERE ordinal=?",
                     (pick.choice((None, at[pick.choice(records)]["child"])), ordinal)),
                    ("INSERT OR IGNORE INTO map_candidate SELECT binding_id,ordinal,? FROM map_row "
                     "WHERE ordinal=?", (at[pick.choice(records)]["child"], ordinal)),
                )))
            elif kind == 1:  # what the trace covers
                statements.append((
                    "UPDATE trace_sample SET covered_tokens=? WHERE trace_id="
                    "(SELECT trace_id FROM step_trace WHERE step=?)",
                    (pick.choice((0, 3)), pick.randrange(1, len(READ_STEPS) + 1))))
            else:
                target = pick.choice(records)
                other = at[pick.choice(list(at))]["child"]
                damage = DAMAGES[pick.choice(list(DAMAGES))]({**at[target], "other": other})
                if at[target]["log"] is not None or ":log" not in str(damage):
                    statements += damage
        try:
            path = _damaged(folder, statements)
        except sqlite3.IntegrityError:  # two damages that the schema cannot hold together
            continue
        _compare(path, made)


# --- How the store is opened, and writes during the reading -------------------------


def _relabelled(folder, made) -> tuple[str, dict]:
    edge = _ids(folder / "store.db", made)["G", 3]["edge"]
    return "UPDATE edge SET label='unknown' WHERE edge_id=?", (edge,)


def test_an_immutable_store_and_one_whose_folder_takes_no_file(built):
    folder, made = built
    path = _damaged(folder, [_relabelled(folder, made)])
    _compare(path, made, immutable=True)
    before = os.stat(folder).st_mode
    os.chmod(folder, 0o500)  # read there as ``waterwhite check`` reads it: as it is
    try:
        _compare(path, made, immutable=True)
    finally:
        os.chmod(folder, before)


def test_a_change_the_connection_has_not_committed_is_read_as_it_sees_it(built):
    folder, made = built
    store = Store.open(_damaged(folder))
    try:
        request = requests.withdraw(store, "A")
        healthy = _each(store, request, made, False)
        store._conn.execute("BEGIN")
        store._conn.execute(*_relabelled(folder, made))
        assert _each(store, request, made, False) == _each(store, request, made, True) != healthy
        store._conn.execute("ROLLBACK")
    finally:
        store.close()


def test_the_checkpoint_is_answered_out_of_the_one_reading(built, side_by_side, monkeypatch):
    """So that the comparisons above compare the reading, not only the statements."""
    folder, made = built
    used = []
    for name in ("records", "states", "documents", "parents_sound", "traces_sound"):
        real = getattr(Reading, name)
        monkeypatch.setattr(Reading, name,
                            lambda *a, _real=real, _name=name: used.append(_name) or _real(*a))
    store = Store.open(folder / "store.db", readonly=True)
    coverage.answer(store, "E@6", requests.withdraw(store, "A"))
    store.close()
    assert set(used) == {"records", "states", "documents", "parents_sound", "traces_sound"}


@pytest.mark.parametrize("artifact", ("R", "shard-R", "E@6"))
def test_a_write_by_another_connection_during_the_reading_is_refused(
        built, monkeypatch, side_by_side, artifact):
    folder, made = built
    path = _damaged(folder)
    store = Store.open(path, readonly=True)
    real = _kinds.Kinds._group

    def write_then_group(self, read):
        raw = sqlite3.connect(path)
        raw.execute(*_relabelled(folder, made))
        raw.commit()
        raw.close()
        return real(self, read)

    monkeypatch.setattr(_kinds.Kinds, "_group", write_then_group)
    with pytest.raises(StoreWrittenDuringQuery):
        coverage.answer(store, artifact, requests.withdraw(store, "A"))
    store.close()


# --- The loud checks read ahead ------------------------------------------------------

PARENT_GONE = ("UPDATE edge_input SET occurrence_id=999999 WHERE edge_id="
               "(SELECT MIN(edge_id) FROM edge)", ())
SAMPLE_GONE = ("DELETE FROM trace_sample WHERE trace_id=(SELECT MAX(trace_id) FROM trace_sample)", ())


@pytest.mark.parametrize("statements, file_changed", (
    ((), False), ((PARENT_GONE,), False), ((SAMPLE_GONE,), False), ((), True),
    ((SAMPLE_GONE, PARENT_GONE), False), ((SAMPLE_GONE,), True), ((PARENT_GONE,), True),
))
def test_the_checks_raise_what_they_raise_one_after_another(
        built, monkeypatch, side_by_side, statements, file_changed):
    folder, made = built
    path = _damaged(folder, statements)
    source = folder / "Z.jsonl"
    written = source.read_bytes()

    def raised() -> str | None:
        store = Store.open(path, readonly=True)
        try:
            store.check_integrity()
        except Exception as error:
            return _fault(error)
        finally:
            store.close()
        return None

    try:
        if file_changed:
            source.write_bytes(written + b'{"text": "one more"}\n')
        ahead = raised()
        monkeypatch.setattr(IntegrityMixin, "_read_ahead", lambda *_: (set(), {}))
        assert ahead == raised()
        assert (ahead is None) == (not statements and not file_changed)
    finally:
        source.write_bytes(written)


# --- Fields -------------------------------------------------------------------------


@pytest.mark.parametrize("record_type, decided", (
    (StoredEdge, _kinds.EDGE_FIELDS), (EdgeInput, _kinds.INPUT_FIELDS),
    (HarnessLog, _kinds.LOG_FIELDS), (MapRow, _kinds.MAP_ROW_FIELDS),
))
def test_every_field_a_verdict_is_read_from_is_decided_for_the_kind(record_type, decided):
    """A new field of one of these records may be read by a rule. It then has to count for
    a record's kind, or be said here not to."""
    assert {field.name for field in dataclasses.fields(record_type)} == set(decided)
