"""The one reading of the raw tables (``store._reading``) against the statements it
stands for, healthy and damaged from outside the write API: each thing it joins or
counts is what the statement gives, and what it calls sound passes the check.

A column that holds something else than it should is left unread; then there is
nothing to compare, and the statements answer as before."""

from __future__ import annotations

import shutil
import sqlite3

import pytest
import ww_world

from waterwhite.errors import StoreWrittenDuringQuery
from waterwhite.store import _columns
from waterwhite.store._reading import RECORD_TABLES, TRACE_TABLES, ColumnUnread, Reading
from waterwhite.store.store import Store


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("joins")
    ww_world.build(folder).store.close()
    return folder


def _first(table: str, column: str = "rowid") -> str:
    return f"(SELECT MIN({column}) FROM {table})"


_STEP = "trace_id=(SELECT trace_id FROM step_trace WHERE step=2 ORDER BY trace_id LIMIT 1)"
_EDGE = "edge_id=(SELECT MAX(edge_id) FROM edge)"

# name: statements. Those of one table's rows change one row of it, or one step's.
DAMAGES: dict[str, tuple[str, ...]] = {
    "healthy": (),
    # records and edges
    "a parent that is gone": (f"UPDATE edge_input SET occurrence_id=999999 WHERE {_EDGE}",),
    "a child that is gone": (f"UPDATE edge SET child_id=999999 WHERE {_EDGE}",),
    "an edge that is gone": (f"DELETE FROM edge WHERE {_EDGE}",),
    "no input": (f"DELETE FROM edge_input WHERE {_EDGE}",),
    "a record that is gone": (
        "DELETE FROM occurrence WHERE occurrence_id=(SELECT MIN(occurrence_id) FROM edge_input)",),
    "an artifact that is gone": (
        "DELETE FROM artifact WHERE artifact_id=(SELECT artifact_id FROM occurrence WHERE "
        "occurrence_id=(SELECT MIN(occurrence_id) FROM edge_input))",),
    "a map parent that is gone": (
        "UPDATE map_row SET parent_occurrence_id=999999 WHERE ordinal=1",),
    "a candidate that is gone": (
        "INSERT INTO map_candidate SELECT binding_id, ordinal, 999999 FROM map_row LIMIT 1",),
    "an unknown label": (f"UPDATE edge SET label='sure' WHERE {_EDGE}",),
    "a text for a truth": (f"UPDATE edge_input SET used='x' WHERE {_EDGE}",),
    "a text for an id": (f"UPDATE edge_input SET occurrence_id='x' WHERE {_EDGE}",),
    # traces
    "a sample gone": (f"DELETE FROM trace_sample WHERE {_STEP}",),
    "a sample too many": (
        f"INSERT INTO trace_sample SELECT trace_id, 9, global_index, rank, sample_tokens, 0 "
        f"FROM trace_sample WHERE {_STEP} LIMIT 1",),
    "covered in part": (f"UPDATE trace_sample SET covered_tokens=2 WHERE {_STEP}",),
    "covered beyond the rows": (f"UPDATE trace_row SET token_end=token_end-1 WHERE {_STEP}",),
    "rows gone": (f"DELETE FROM trace_row WHERE {_STEP}",),
    "a document two steps read": (f"UPDATE trace_row SET shard_position=0, ordinal=0 WHERE {_STEP}",),
    "a row of another segment": (f"UPDATE trace_row SET segment_id=segment_id+1 WHERE {_STEP}",),
    "a row of no segment": (f"UPDATE trace_row SET segment_id=NULL WHERE {_STEP}",),
    "a row of a trace that is gone": ("UPDATE trace_row SET trace_id=999999 WHERE " + _STEP,),
    "a sample of a trace that is gone": ("UPDATE trace_sample SET trace_id=999999 WHERE " + _STEP,),
    "a row before the first sample": (f"UPDATE trace_row SET sample_pos=-1 WHERE {_STEP}",),
    "a trace gone": (f"DELETE FROM step_trace WHERE {_STEP}",),
    "a trace of no registered step": ("UPDATE step_trace SET step=99 WHERE " + _STEP,),
    "another consumed count": ("UPDATE step_trace SET consumed_samples=2 WHERE " + _STEP,),
    "another batch size": ("UPDATE segment_step SET batch_size=2 WHERE step=2",),
    "a note on a step": ("UPDATE segment_step SET last_sample_tokens_read=1 WHERE step=1",),
    "a text for a count": (f"UPDATE trace_sample SET covered_tokens='x' WHERE {_STEP}",),
    "a fraction for a token": (f"UPDATE trace_row SET token_end=2.5 WHERE {_STEP}",),
    "no traces at all": ("DELETE FROM trace_row", "DELETE FROM trace_sample", "DELETE FROM step_trace"),
}


def _damaged(folder, damage: str, tmp_path) -> Store:
    shutil.copytree(folder, tmp_path / "store")
    raw = sqlite3.connect(tmp_path / "store" / "store.db")
    raw.execute("PRAGMA foreign_keys=OFF")
    raw.execute("PRAGMA ignore_check_constraints=ON")
    for statement in DAMAGES[damage]:
        assert raw.execute(statement).rowcount, statement
    raw.commit()
    raw.close()
    return Store.open(tmp_path / "store" / "store.db", readonly=True)


def _outcome(call):
    try:
        return "gives", call()
    except ColumnUnread:
        return "unread", None
    except Exception as error:
        return "raises", type(error).__name__


def _rows(columns) -> list[tuple]:
    return sorted(zip(*(column.tolist() for column in columns)))


# What a reading may leave unread, and where: nothing else may be.
UNREAD = {"an unknown label", "a text for a truth", "a text for an id", "a text for a count",
          "a fraction for a token", "a row before the first sample"}


@pytest.mark.parametrize("damage", DAMAGES)
def test_records_edges_and_inputs_are_the_statements(built, tmp_path, damage):
    store = _damaged(built, damage, tmp_path)
    reading = Reading(store)
    reading.start(RECORD_TABLES)
    compared = 0
    for instance_id, artifact_id in [(i, a) for a, i in store.instance_ids().items()]:
        for joined, stated in (
            (lambda: [reading.records(artifact_id).tolist()], lambda: [store.record_id_column(instance_id).tolist()]),
            (lambda: _rows(reading.edges(artifact_id)), lambda: _rows(store.edge_columns(instance_id))),
            (lambda: _rows(reading.inputs(artifact_id)), lambda: _rows(store.input_columns(instance_id))),
        ):
            here, there = _outcome(joined), _outcome(stated)
            if here[0] == "unread":
                assert damage in UNREAD
            else:
                assert here == there, (instance_id, damage)
                compared += 1
    assert compared or damage in UNREAD
    store.close()


@pytest.mark.parametrize("damage", DAMAGES)
def test_what_the_reading_calls_sound_passes_the_check(built, tmp_path, damage):
    store = _damaged(built, damage, tmp_path)
    reading = Reading(store)
    reading.start(RECORD_TABLES + TRACE_TABLES)
    for joined, check in ((reading.parents_sound, lambda: store._check_parents(None)),
                          (reading.traces_sound, lambda: store._check_traces(None))):
        kind, sound = _outcome(joined)
        passed = _outcome(check)[0] == "gives"
        assert not (sound and not passed), damage
        if damage == "healthy":
            assert kind == "gives" and sound
    store.close()


def test_the_faults_the_checks_find_are_not_called_sound(built, tmp_path):
    """So that the test above has something to find."""
    for damage, name in (("a parent that is gone", "parents_sound"), ("a map parent that is gone", "parents_sound"),
                         ("a candidate that is gone", "parents_sound"), ("a sample gone", "traces_sound"),
                         ("another batch size", "traces_sound"), ("a trace of no registered step", "traces_sound")):
        store = _damaged(built, damage, tmp_path / damage)
        reading = Reading(store)
        reading.start(RECORD_TABLES + TRACE_TABLES)
        assert getattr(reading, name)() is False, damage
        store.close()


@pytest.mark.parametrize("damage", DAMAGES)
def test_states_and_documents_of_each_segment_are_the_statements(built, tmp_path, damage):
    store = _damaged(built, damage, tmp_path)
    reading = Reading(store)
    reading.start(RECORD_TABLES + TRACE_TABLES)
    segments = list(store._conn.execute("SELECT segment_id, name FROM run_segment"))
    compared = 0
    for segment_id, name in segments:
        for upto in (0, 2, 5, 99):
            states = _outcome(lambda: reading.states(segment_id, upto, lambda state: True))
            if states[0] == "unread":
                assert damage in UNREAD
            else:
                assert states == _outcome(lambda: list(store.trace_states(name, upto_step=upto))), (name, upto)
                compared += 1
            documents = _outcome(lambda: reading.documents(segment_id, upto))
            if documents[0] == "unread":
                assert damage in UNREAD
                continue
            listed = _outcome(lambda: list(store.trace_documents(name, upto_step=upto)))
            assert (documents[0], documents[1][0]) == listed, (name, upto)
            compared += 1
            # ``ordered``: no row names the segment and belongs to another's trace
            foreign = store._conn.execute(
                "SELECT COUNT(*) FROM trace_row r WHERE r.segment_id = ? AND NOT EXISTS (SELECT 1 FROM "
                "step_trace t WHERE t.trace_id = r.trace_id AND t.segment_id = r.segment_id AND t.step <= ?)",
                (segment_id, upto)).fetchone()[0]
            assert documents[1][1] == (not foreign), (name, upto)
    assert compared or damage in UNREAD
    store.close()


def test_only_the_states_that_tell_something_are_left_out(built, tmp_path):
    store = _damaged(built, "covered in part", tmp_path)
    reading = Reading(store)
    reading.start(RECORD_TABLES + TRACE_TABLES)
    name = "E/seg-1"  # its step 2 is the damaged one
    segment_id = store._conn.execute("SELECT segment_id FROM run_segment WHERE name = ?", (name,)).fetchone()[0]
    tell = lambda state: state.uncovered_samples or state.last_sample_tokens_read is not None
    assert reading.states(segment_id, 99, tell) == [s for s in store.trace_states(name) if tell(s)] != []
    store.close()


def test_a_reading_the_store_was_written_under_is_refused(built, tmp_path, monkeypatch):
    store = _damaged(built, "healthy", tmp_path)
    monkeypatch.setattr(_columns, "TOGETHER_FROM_BYTES", 0)
    store.begin_reading(traces=True)
    reading = store.reading()
    raw = sqlite3.connect(tmp_path / "store" / "store.db")
    raw.execute("UPDATE segment_step SET last_sample_tokens_read=1 WHERE step=1")
    raw.commit()
    raw.close()
    for read in (lambda: reading.records(1), lambda: reading.documents(1, 9), reading.traces_sound):
        with pytest.raises(StoreWrittenDuringQuery):
            read()
    assert store.reading() is None  # the next question reads the store as it is
    store.close()


def test_the_store_uses_the_reading_only_where_it_may(built, tmp_path, monkeypatch):
    store = _damaged(built, "healthy", tmp_path)
    store.begin_reading(traces=True)
    assert store.reading() is None  # a small store
    monkeypatch.setattr(_columns, "TOGETHER_FROM_BYTES", 0)
    store.begin_reading(traces=True)
    assert store.reading() is not None
    store._conn.execute("BEGIN")
    assert store.reading() is None  # a transaction of its own sees what others do not
    store._conn.execute("ROLLBACK")
    store.close()
