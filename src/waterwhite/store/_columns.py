"""Whole columns, and several reads at the same time (docs/store.md, "Columns").

The walk reads records one at a time through ``_reads``. Grouping the records that
every rule reads alike (``coverage._kinds``) needs the same facts for every record at
once, and these methods give them in one statement each, as arrays of numbers. They
state nothing of their own: what a value means is the caller's business.

``read_together`` runs reads at the same time, each on a connection of its own opened
as this one was, and refuses when the store was written while they ran.

Plan sections: 2.2 (what the proof walks), 3.1 (records).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import NamedTuple

import numpy as np

from ..errors import StoreWrittenDuringQuery
from ..records import OccurrenceRef
from ._reads import (
    _EDGE_SELECT,
    _HANDED_ORDER,
    _HANDED_SELECT,
    _INPUTS_SELECT,
    _LOG_SELECT,
    _READS_SELECT,
    _TRACE_DOCUMENTS,
    _TRACE_STATES,
    ReadMixin,
    _log_view,
)
from ._reading import (
    GENERATION,
    HAS_JOB,
    HEAD,
    NULL as _NULL,
    READERS,
    RECORD_TABLES,
    SELECTED,
    TRACE_TABLES,
    USED,
    ColumnUnread,
    Edges,
    Inputs,
    Reading,
)
from .views import ConsumedDocument, StoredEdge, TraceState

# Below this size of the database file the reads are made one after another: opening
# connections and starting threads costs more than a small store's reads can gain.
TOGETHER_FROM_BYTES = 16_000_000
class Named(NamedTuple):
    """The records a shard's map names: the rows (``parent`` -1 for a row that names no
    record) and the candidates, each with the named record's artifact id (-1: gone)."""

    ordinal: np.ndarray
    label: np.ndarray  # numbers the distinct labels of this map, from 1
    parent: np.ndarray
    artifact: np.ndarray
    candidate_ordinal: np.ndarray
    candidate: np.ndarray
    candidate_artifact: np.ndarray


def _states_columns(store, *, parameters: tuple) -> list:
    return store._listed(
        "step batch_size last_sample_tokens_read trace_id consumed_samples sample_rows uncovered unbacked",
        _TRACE_STATES, parameters)


def _document_columns(store, *, parameters: tuple) -> list:
    """``trace_documents``, and for each document how many of its rows say they are of
    the segment of their trace."""
    return store._listed(
        "shard_position ordinal first_step own",
        _TRACE_DOCUMENTS.replace(
            "MIN(t.step)", "MIN(t.step) AS first_step, SUM(r.segment_id IS t.segment_id) AS own"),
        parameters)


def _row_count(store, *, segment_id: int) -> int:
    """How many trace rows say they are of this segment."""
    return store._conn.execute(
        "SELECT COUNT(*) FROM trace_row WHERE segment_id = ?", (segment_id,)).fetchone()[0]


class ColumnMixin(ReadMixin):
    _immutable = False  # set by ``Store.open``: the file is read as it is
    _checked: tuple[str, ...] = ()
    _reading: Reading | None = None

    def last_checked_record_artifacts(self) -> tuple[str, ...]:
        """The JSONL artifacts the last loud checks of this store looked at: a guess at
        what a question about to be asked will read, and nothing that decides."""
        return self._checked

    # ------------------------------------------------------------------------------
    # Several reads at the same time
    # ------------------------------------------------------------------------------

    def _reader(self):
        """A store on a connection of its own, to read what this one reads."""
        conn = self._connect(self._path, True, self._immutable)
        reader = type(self)(conn, self._path, True)
        reader._immutable = self._immutable
        return reader

    def read_together(self, tasks: Sequence[Callable]) -> list:
        """The result of each task, each given a store to read from. In a store large
        enough to gain by it they run at the same time, where this connection's state
        can be had on other connections: not inside a transaction of this one, whose
        changes another does not see, and not where another connection cannot be
        opened. All that run at the same time see one state of the store, or the read
        is refused (``StoreWrittenDuringQuery``)."""
        if len(tasks) < 2 or self._conn.in_transaction or self._path.stat().st_size < TOGETHER_FROM_BYTES:
            return [task(self) for task in tasks]
        mark = self.state_mark()
        try:
            self._reader()._conn.close()
        except sqlite3.Error:
            return [task(self) for task in tasks]

        def run(task):
            reader = self._reader()
            try:
                return task(reader)
            finally:
                reader._conn.close()

        with ThreadPoolExecutor(READERS) as pool:
            found = [future.result() for future in [pool.submit(run, task) for task in tasks]]
        if self.state_mark() != mark:
            raise StoreWrittenDuringQuery()
        return found

    # ------------------------------------------------------------------------------
    # One reading of the raw tables
    # ------------------------------------------------------------------------------

    def begin_reading(self, *, traces: bool) -> None:
        """Start the one reading of the raw tables for the state the store is in
        (``_reading``), where reads can be made at the same time (``read_together``).
        ``traces`` adds the trace tables. It returns at once."""
        if self._conn.in_transaction or self._path.stat().st_size < TOGETHER_FROM_BYTES:
            return
        try:
            reading = self.reading()
            if reading is None:
                self._reader()._conn.close()
                reading = self._reading = Reading(self)
            reading.start(RECORD_TABLES + (TRACE_TABLES if traces else ()))
        except sqlite3.Error:
            self._reading = None

    def reading(self) -> Reading | None:
        """The reading begun for the store as it is now, or None."""
        reading = self._reading
        if reading is None or self._conn.in_transaction or reading.mark != self.state_mark():
            return None
        return reading

    def record_columns(self, instance_id: str) -> tuple[np.ndarray, Edges, Inputs] | None:
        """``record_id_column``, ``edge_columns`` and ``input_columns`` of an artifact
        from the reading; None when there is none or it cannot give them."""
        reading = self.reading()
        if reading is None:
            return None
        artifact_id = self._artifact_id(instance_id)
        try:
            return reading.records(artifact_id), reading.edges(artifact_id), reading.inputs(artifact_id)
        except ColumnUnread:
            return None

    def read_history_part(
        self, segment: str, steps: Sequence[int], upto_step: int, also: Sequence[Callable] = (),
        tell: Callable[[TraceState], object] | None = None,
    ) -> tuple[list[TraceState], list[ConsumedDocument], bool, list | None]:
        """``trace_states`` and ``trace_documents`` of a segment up to a step, the states
        in one range of ``steps`` (its registered steps, in order) for each reader, and
        whether the first step of each of those documents is also the lowest step
        ``trace_hits`` can give it: it is unless a row claims this segment and belongs to
        another's trace.
        ``also`` are further reads for the same readers; their results are the last value,
        None when the reads could not be made together.
        With ``tell``, states that it says nothing of may be left out; it is asked once
        for states that differ in their step alone."""
        reading = self.reading()
        if tell is not None and reading is not None and reading.has(*TRACE_TABLES):
            segment_id = self._segment_row(segment)["segment_id"]
            try:
                states = reading.states(segment_id, upto_step, tell)
                documents, ordered = reading.documents(segment_id, upto_step)
                return states, documents, ordered, self.read_together(also)
            except ColumnUnread:
                pass
        size = len(steps) // (READERS - 1) + 1
        starts = [steps[at] for at in range(size, len(steps), size)]
        row = self._segment_row(segment)
        longest = [partial(_row_count, segment_id=row["segment_id"]),
                   partial(_document_columns, parameters=(segment, upto_step))]
        tasks = longest + [
            partial(_states_columns, parameters=(row["segment_id"], first, last))
            for first, last in zip([-(1 << 62), *starts], [start - 1 for start in starts] + [upto_step])
        ]
        try:
            found = self.read_together(tasks + list(also))
        except ColumnUnread:  # a value that is not a whole number: taken as it is, row by row
            return (list(self.trace_states(segment, upto_step=upto_step)),
                    list(self.trace_documents(segment, upto_step=upto_step)), False, None)
        rows, documents, *states = found[:len(tasks)]
        positions, ordinals, firsts, own = documents
        return (
            [state for part in states for state in map(
                TraceState, part[0], part[1], part[2], [trace is not None for trace in part[3]], *part[4:])],
            [ConsumedDocument(*document) for document in sorted(zip(positions, ordinals, firsts))],
            rows == sum(own),  # every row that names the segment is a row of one of its traces
            found[len(tasks):],
        )

    def _columns(self, names: str, select: str, parameters: tuple) -> list[np.ndarray]:
        """The columns ``names`` of ``select`` as arrays, a NULL as ``_NULL``. A column that
        holds anything but whole numbers and NULLs is ``ColumnUnread``."""
        listed = names.split()
        # Only a whole number is written out, so that no other value is read as one: a
        # value of another type leaves its column short, which the count shows.
        wanted = ", ".join(
            f"group_concat(CASE typeof({name}) WHEN 'integer' THEN {name} WHEN 'null' THEN {_NULL} END)"
            for name in listed)
        row = self._conn.execute(f"SELECT COUNT(*), {wanted} FROM ({select})", parameters).fetchone()
        count = row[0]
        found = []
        for text in tuple(row)[1:]:
            column = np.fromstring(text, np.int64, sep=",") if text else np.empty(0, np.int64)
            if column.shape[0] != count:
                raise ColumnUnread(f"{column.shape[0]} values for {count} rows")
            found.append(column)
        return found

    def _listed(self, names: str, select: str, parameters: tuple) -> list[list[int | None]]:
        """``_columns`` as lists, with None for a NULL."""
        found = []
        for column in self._columns(names, select, parameters):
            values = column.tolist()
            if (column == _NULL).any():
                values = [None if value == _NULL else value for value in values]
            found.append(values)
        return found

    def record_id_column(self, instance_id: str) -> np.ndarray:
        """The occurrence ids of a JSONL artifact's records, in line order."""
        ids, = self._columns(
            "o", "SELECT occurrence_id AS o FROM occurrence WHERE artifact_id = ?",
            (self._artifact_id(instance_id),))
        ids.sort()
        return ids

    def edge_columns(self, instance_id: str) -> Edges:
        return Edges(*self._columns(
            "c h g j",
            f"SELECT e.child_id AS c, {HEAD} AS h, {GENERATION} AS g, {HAS_JOB} AS j "
            "FROM occurrence c JOIN edge e ON e.child_id = c.occurrence_id WHERE c.artifact_id = ?",
            (self._artifact_id(instance_id),)))

    def input_columns(self, instance_id: str) -> Inputs:
        return Inputs(*self._columns(
            "c n p u s a",
            f"SELECT e.child_id AS c, i.position AS n, i.occurrence_id AS p, {USED} AS u, "
            f"{SELECTED} AS s, "
            "ifnull(a.artifact_id, -1) AS a "
            "FROM occurrence c JOIN edge e ON e.child_id = c.occurrence_id "
            "JOIN edge_input i ON i.edge_id = e.edge_id "
            "LEFT JOIN occurrence p ON p.occurrence_id = i.occurrence_id "
            "LEFT JOIN artifact a ON a.artifact_id = p.artifact_id WHERE c.artifact_id = ?",
            (self._artifact_id(instance_id),)))

    def named_columns(self, shard_instance_id: str) -> Named:
        """What the map a reader gets (``binding``) names, row by row."""
        binding = self._binding_row(shard_instance_id, None, None, None)
        held = None if binding is None else binding["binding_id"]
        rows = self._columns(
            "o l p a",
            "SELECT m.ordinal AS o, dense_rank() OVER (ORDER BY m.label) AS l, "
            "ifnull(m.parent_occurrence_id, -1) AS p, ifnull(a.artifact_id, -1) AS a FROM map_row m "
            "LEFT JOIN occurrence q ON q.occurrence_id = m.parent_occurrence_id "
            "LEFT JOIN artifact a ON a.artifact_id = q.artifact_id WHERE m.binding_id = ?",
            (held,))
        candidates = self._columns(
            "o p a",
            "SELECT k.ordinal AS o, k.occurrence_id AS p, ifnull(a.artifact_id, -1) AS a "
            "FROM map_candidate k LEFT JOIN occurrence q ON q.occurrence_id = k.occurrence_id "
            "LEFT JOIN artifact a ON a.artifact_id = q.artifact_id WHERE k.binding_id = ?",
            (held,))
        return Named(*rows, *candidates)

    # ------------------------------------------------------------------------------
    # What the columns leave out: the few records that need their words
    # ------------------------------------------------------------------------------

    def last_occurrence_id(self) -> int:
        return self._conn.execute("SELECT ifnull(MAX(occurrence_id), 0) FROM occurrence").fetchone()[0]

    def instance_ids(self) -> dict[int, str]:
        """Every artifact's instance id by its artifact id."""
        return {row[0]: row[1] for row in self._conn.execute("SELECT artifact_id, instance_id FROM artifact")}

    def occurrence_ref(self, occurrence_id: int) -> OccurrenceRef | None:
        row = self._conn.execute(
            "SELECT a.instance_id, o.locator FROM occurrence o "
            "JOIN artifact a ON a.artifact_id = o.artifact_id WHERE o.occurrence_id = ?",
            (occurrence_id,),
        ).fetchone()
        return None if row is None else OccurrenceRef(row[0], row[1])

    def occurrence_id(self, ref: OccurrenceRef) -> int | None:
        row = self._conn.execute(
            "SELECT o.occurrence_id FROM occurrence o JOIN artifact a ON a.artifact_id = o.artifact_id "
            "WHERE a.instance_id = ? AND o.locator = ?",
            (ref.instance_id, ref.locator),
        ).fetchone()
        return None if row is None else row[0]

    def has_edges(self, instance_id: str) -> bool:
        """Whether any record of this artifact has an edge."""
        return self._conn.execute(
            "SELECT 1 FROM occurrence c JOIN edge e ON e.child_id = c.occurrence_id "
            "WHERE c.artifact_id = ? LIMIT 1",
            (self._artifact_id(instance_id),),
        ).fetchone() is not None

    def record_member_parts(self, instance_id: str) -> list[tuple[int, str, str]]:
        """(occurrence id, member name, source name) for every member part that names
        one record of this artifact, in the order ``record_members`` gives them."""
        return [tuple(row) for row in self._conn.execute(
            "SELECT o.occurrence_id, m.name, s.name FROM member_part p "
            "JOIN member m ON m.member_id = p.member_id JOIN source s ON s.source_id = m.source_id "
            "JOIN occurrence o ON o.artifact_id = p.artifact_id AND o.locator = p.locator "
            "WHERE p.artifact_id = ? AND p.locator <> '' ORDER BY o.occurrence_id, m.member_id",
            (self._artifact_id(instance_id),),
        )]

    def record_link_parts(self, instance_id: str) -> list[tuple]:
        """(occurrence id, member, source, label, derivation, verification) for every
        link ``source_links`` gives a record of this artifact as its own."""
        return [tuple(row) for row in self._conn.execute(
            "SELECT r.occurrence_id, m.name, s.name, l.label, l.derivation, l.verification "
            "FROM source_link l JOIN member m ON m.member_id = l.member_id "
            "JOIN source s ON s.source_id = m.source_id "
            "JOIN occurrence o ON o.occurrence_id = l.occurrence_id "
            "JOIN occurrence r ON r.artifact_id = l.artifact_id AND r.locator = o.locator "
            "WHERE l.artifact_id = ? ORDER BY r.occurrence_id, l.link_id",
            (self._artifact_id(instance_id),),
        )]

    def weak_record_ids(self, instance_id: str) -> list[int]:
        """The occurrence ids of this artifact whose link is held weak (schema_6.sql)."""
        return [row[0] for row in self._conn.execute(
            "SELECT w.occurrence_id FROM weak_link w "
            "JOIN occurrence o ON o.occurrence_id = w.occurrence_id WHERE o.artifact_id = ?",
            (self._artifact_id(instance_id),),
        )]

    def generation_made(self, instance_id: str) -> list[tuple[int, StoredEdge]] | None:
        """``generation_edges`` of an artifact where the checks made them already."""
        reading = self.reading()
        return None if reading is None else reading.generated.get(instance_id)

    def generation_edges(self, instance_id: str) -> list[tuple[int, StoredEdge]]:
        """(child's occurrence id, edge) for the generation edges of this artifact, each
        as ``edge_of`` gives it, read together rather than edge by edge."""
        made = self.generation_made(instance_id)
        if made is not None:
            return made
        artifact_id = self._artifact_id(instance_id)
        held = ("(SELECT e.{} FROM occurrence c JOIN edge e ON e.child_id = c.occurrence_id "
                "WHERE c.artifact_id = ? AND e.is_generation)")
        if self._conn.execute(f"SELECT EXISTS {held.format('edge_id')}", (artifact_id,)).fetchone()[0] == 0:
            return []

        def by_first(sql: str) -> dict[int, list]:
            found: dict[int, list] = {}
            for row in self._conn.execute(sql, (artifact_id,)):
                found.setdefault(row[0], []).append(row)
            return found

        logs_held = held.format("log_id")
        heads = self._conn.execute(_LOG_SELECT + f"WHERE log_id IN {logs_held}", (artifact_id,)).fetchall()
        handed = by_first(_HANDED_SELECT + f"WHERE h.log_id IN {logs_held} ORDER BY h.log_id, {_HANDED_ORDER}")
        reads = by_first(_READS_SELECT + f"WHERE r.log_id IN {logs_held} ORDER BY r.log_id, r.seq")
        inputs = by_first(
            _INPUTS_SELECT + f"WHERE i.edge_id IN {held.format('edge_id')} ORDER BY i.edge_id, i.position")
        logs: dict = {
            head["log_id"]: _log_view(head, handed.get(head["log_id"], ()), reads.get(head["log_id"], ()))
            for head in heads
        }
        return [
            (row["child_id"], self._edge_view(row, logs, inputs.get(row["edge_id"], ())))
            for row in self._conn.execute(
                _EDGE_SELECT.replace("SELECT ", "SELECT e.child_id, ", 1)
                + "WHERE a.instance_id = ? AND e.is_generation ORDER BY e.child_id",
                (instance_id,),
            )
        ]
