"""One reading of the raw tables a question reads (docs/store.md, "One reading").

A question about a checkpoint, or about most of a store, meets nearly every row of
the tables the proof reads. Each of them is then read once, in blocks of its key, by
several readers and without a join, and what a statement of ``_reads`` or
``_integrity`` joins and counts is joined and counted here, in arrays. Nothing here
decides anything: a test holds each result against the statement it stands for, on
healthy and damaged stores.

A value that is not what its column should hold leaves the column unread
(``ColumnUnread``), and the statements answer as before.

Plan sections: 2.2 (what the proof walks), 3.1 (records), 3.4 (checks).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from .. import vocabulary as v
from ..errors import StoreWrittenDuringQuery
from .views import ConsumedDocument, TraceState

READERS = 4
BLOCKS = 16  # of a table's key, each a statement of its own
NULL = -(1 << 62) - 1  # stands for NULL in a column of numbers; no store writes it


class ColumnUnread(Exception):
    """A column does not hold one whole number for every row."""


def _head_code(column: str, words: Sequence[str]) -> str:
    """A number for each word of a closed list, from 1, and 0 for NULL. Any other value
    gives NULL."""
    listed = " ".join(f"WHEN '{word}' THEN {number}" for number, word in enumerate(words, 1))
    return f"CASE WHEN {column} IS NULL THEN 0 ELSE CASE {column} {listed} END END"


def _truth(column: str) -> str:
    """A truth value as 1 or 0, and as a text, which leaves the column unread, when it
    is no whole number."""
    return f"CASE typeof({column}) WHEN 'integer' THEN {column} <> 0 ELSE '?' END"


# What an edge holds that is a word of a closed list, as one number; a word no list has
# leaves the column unread, so that two such words never count as the same.
HEAD = (
    f"coalesce(1 + ({_head_code('e.derivation', v.DERIVATIONS)}) "
    f"+ 16 * ({_head_code('e.verification', v.VERIFICATIONS)}) "
    f"+ 256 * ({_head_code('e.label', v.LABELS)}) "
    f"+ 4096 * ({_head_code('e.parent_mode', v.PARENT_MODES)}), '?')"
)
GENERATION = _truth("e.is_generation")
HAS_JOB = ("CASE typeof(e.job_name) WHEN 'text' THEN e.job_name <> '' WHEN 'null' THEN 0 "
           "ELSE '?' END")
USED = _truth("i.used")
SELECTED = _truth("i.selected")


class Edges(NamedTuple):
    """The edges whose child lies in one artifact, one entry per edge. ``head`` is one
    number, from 1, for the derivation, verification, label and parent mode."""

    child: np.ndarray  # occurrence id
    head: np.ndarray
    generation: np.ndarray
    has_job: np.ndarray


class Inputs(NamedTuple):
    """The inputs of those edges, one entry per input, in no order. ``artifact`` is -1
    when the parent's occurrence or its artifact is gone."""

    child: np.ndarray
    position: np.ndarray
    parent: np.ndarray  # occurrence id
    used: np.ndarray
    selected: np.ndarray
    artifact: np.ndarray  # the parent's artifact id


# The raw tables: from, the key read in blocks, and the columns.
_TABLES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "occurrence": ("occurrence", "occurrence_id", ("occurrence_id", "artifact_id")),
    "edge": ("edge AS e", "e.edge_id", ("e.edge_id", "e.child_id", HEAD, GENERATION, HAS_JOB)),
    "edge_input": ("edge_input AS i", "i.edge_id",
                   ("i.edge_id", "i.position", "i.occurrence_id", USED, SELECTED)),
    "map_row": ("map_row", "binding_id", ("parent_occurrence_id",)),
    "map_candidate": ("map_candidate", "binding_id", ("occurrence_id",)),
    "step_trace": ("step_trace", "trace_id", ("trace_id", "segment_id", "step", "consumed_samples")),
    "segment_step": ("segment_step", "segment_id",
                     ("segment_id", "step", "batch_size", "last_sample_tokens_read")),
    "trace_sample": ("trace_sample", "trace_id",
                     ("trace_id", "sample_pos", "covered_tokens", "covered_tokens < sample_tokens")),
    "trace_row": ("trace_row", "trace_id",
                  ("trace_id", "sample_pos", "shard_position", "ordinal", "token_end - token_start",
                   "segment_id")),
}
RECORD_TABLES = ("occurrence", "edge", "edge_input", "map_row", "map_candidate")
TRACE_TABLES = ("step_trace", "segment_step", "trace_sample", "trace_row")


def _narrow(column: np.ndarray) -> np.ndarray:
    """In half the memory where every value fits. What is computed from two columns is
    computed in 64 bits (``_pair``, ``_table``)."""
    if column.shape[0] and column.min() >= -(1 << 31) and column.max() < 1 << 31:
        return column.astype(np.int32)
    return column


def _find(ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Where each wanted id stands in the sorted ``ids``, -1 for one that is not there."""
    if not ids.shape[0]:
        return np.full(wanted.shape[0], -1, np.int64)
    at = np.minimum(np.searchsorted(ids, wanted), ids.shape[0] - 1)
    return np.where(ids[at] == wanted, at, -1)


def _pair(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """One number for a pair, ordered as the pairs are. ``first`` is a position in a
    table; a second value outside 32 bits is left to the statements."""
    if second.shape[0] and (second.min() < -(1 << 31) or second.max() >= 1 << 31):
        raise ColumnUnread("a position out of range")
    return (first.astype(np.int64) << 32) + (second.astype(np.int64) + (1 << 31))


class _Grouped:
    """Rows by an artifact: ``slice`` gives the positions of one artifact's rows."""

    def __init__(self, artifact: np.ndarray) -> None:
        self.order = np.argsort(artifact, kind="stable")
        self.artifact = artifact[self.order]

    def of(self, artifact_id: int) -> np.ndarray:
        first, after = np.searchsorted(self.artifact, (artifact_id, artifact_id + 1))
        return self.order[first:after]


class Reading:
    """The raw tables of one state of a store, each read once. ``start`` begins the
    reads and returns at once; a result waits for what it needs. A store written since
    the reading began refuses the result (``StoreWrittenDuringQuery``)."""

    def __init__(self, store) -> None:
        self._store = store
        self.mark = store.state_mark()
        self._jobs: dict[str, list] = {}
        self._columns: dict[str, list[np.ndarray]] = {}
        self._held: dict[object, object] = {}  # what was joined, by name
        self.generated: dict[str, list] = {}  # ``generation_edges`` made ahead, by instance id

    def has(self, *names: str) -> bool:
        return all(name in self._jobs for name in names)

    def start(self, names: Sequence[str]) -> None:
        names = [name for name in names if name not in self._jobs]
        if not names:
            return
        pool = ThreadPoolExecutor(READERS)
        for name in names:
            table, key, columns = _TABLES[name]
            column = key.rpartition(".")[2]
            low, high = self._store._conn.execute(
                f"SELECT (SELECT MIN({column}) FROM {table.split()[0]}), "
                f"(SELECT MAX({column}) FROM {table.split()[0]})").fetchone()
            if not isinstance(low, int) or not isinstance(high, int):
                bounds = [(None, None)]  # no row, or a key that is no number: in one piece
            else:
                width = (high - low) // BLOCKS + 1
                edges = [None, *range(low + width, high + 1, width), None]  # the ends are open
                bounds = list(zip(edges, edges[1:]))
            listed = [f"c{number}" for number in range(len(columns))]
            select = (f"SELECT {', '.join(f'{what} AS {name_}' for what, name_ in zip(columns, listed))} "
                      f"FROM {table}")
            self._jobs[name] = [pool.submit(self._read, select, key, " ".join(listed), bound)
                                for bound in bounds]
        pool.shutdown(wait=False)

    def _read(self, select: str, key: str, names: str, bound: tuple) -> list[np.ndarray]:
        low, high = bound
        where = [text for text, value in ((f"{key} >= ?", low), (f"{key} < ?", high)) if value is not None]
        reader = self._store._reader()
        try:
            return [_narrow(column) for column in reader._columns(
                names, select + (" WHERE " + " AND ".join(where) if where else ""),
                tuple(value for value in bound if value is not None))]
        finally:
            reader._conn.close()

    def check_current(self) -> None:
        if self._store.state_mark() != self.mark:
            raise StoreWrittenDuringQuery()

    def columns(self, name: str) -> list[np.ndarray]:
        found = self._columns.get(name)
        if found is None:
            parts = [job.result() for job in self._jobs[name]]
            self.check_current()
            found = self._columns[name] = [np.concatenate(column) for column in zip(*parts)]
            self._jobs[name] = []  # the blocks are not held twice
        return found

    def _take(self, name: str) -> list[np.ndarray]:
        """``columns`` for the one join that is made of them: they are not kept."""
        found = self.columns(name)
        del self._columns[name]
        return found

    def _once(self, name: object, make: Callable):
        if name not in self._held:
            self._held[name] = make()
        return self._held[name]

    # ------------------------------------------------------------------------------
    # Records and their edges
    # ------------------------------------------------------------------------------

    def _occurrences(self) -> tuple[np.ndarray, np.ndarray]:
        """Every occurrence id, in order, and its artifact id."""
        def make():
            ids, artifacts = self.columns("occurrence")
            order = np.argsort(ids, kind="stable")
            return ids[order], artifacts[order]
        return self._once("occurrences", make)

    def _artifact_of(self, wanted: np.ndarray) -> np.ndarray:
        """The artifact id of each occurrence id, -1 for one that is not there."""
        ids, artifacts = self._occurrences()
        at = _find(ids, wanted)
        return np.where(at >= 0, artifacts[at] if ids.shape[0] else -1, -1)

    def records(self, artifact_id: int) -> np.ndarray:
        """``record_id_column``."""
        ids, artifacts = self._occurrences()
        grouped = self._once("records", lambda: _Grouped(artifacts))
        return ids[grouped.of(artifact_id)]

    def _edges(self):
        def make():
            edge, child, head, generation, has_job = self.columns("edge")
            artifact = self._artifact_of(child)
            return (child, head, generation, has_job), _Grouped(artifact)
        return self._once("edges", make)

    def edges(self, artifact_id: int) -> Edges:
        """``edge_columns``."""
        columns, grouped = self._edges()
        at = grouped.of(artifact_id)
        return Edges(*(column[at] for column in columns))

    def _inputs(self):
        def make():
            edge, child = self.columns("edge")[:2]
            of, position, parent, used, selected = self.columns("edge_input")
            order = np.argsort(edge, kind="stable")
            at = _find(edge[order], of)
            there = at >= 0  # an input of no edge is not read
            child_of = child[order][at[there]]
            position, parent, used, selected = (c[there] for c in (position, parent, used, selected))
            artifact = self._artifact_of(parent)
            known = np.fromiter(self._store.instance_ids(), np.int64)
            artifact = np.where(np.isin(artifact, known), artifact, -1)
            return (child_of, position, parent, used, selected, artifact), _Grouped(self._artifact_of(child_of))
        return self._once("inputs", make)

    def inputs(self, artifact_id: int) -> Inputs:
        """``input_columns``."""
        columns, grouped = self._inputs()
        at = grouped.of(artifact_id)
        return Inputs(*(column[at] for column in columns))

    def parents_sound(self) -> bool:
        """True only where every input, map row and candidate that names an occurrence
        finds it: the three statements of the parents check then give nothing. False
        says no more than that those statements have to be asked."""
        ids, _artifacts = self._occurrences()
        parent = self.columns("edge_input")[2]
        (mapped,), (candidate,) = self.columns("map_row"), self.columns("map_candidate")
        return all(bool((_find(ids, wanted) >= 0).all())
                   for wanted in (parent, mapped[mapped != NULL], candidate))

    # ------------------------------------------------------------------------------
    # Traces
    # ------------------------------------------------------------------------------

    def _traces(self):
        """The traces in the order of their ids: id, segment, step, consumed samples."""
        def make():
            trace, segment, step, consumed = self._take("step_trace")
            order = np.argsort(trace, kind="stable")
            return trace[order], segment[order], step[order], consumed[order]
        return self._once("traces", make)

    def _samples(self):
        """The samples of the traces that are there: each one's trace (a position among
        ``_traces``), its key, covered tokens and whether it is covered in part."""
        def make():
            trace, position, covered, short = self._take("trace_sample")
            at = _find(self._traces()[0], trace)
            there = at >= 0
            return at[there], _pair(at[there], position[there]), covered[there], short[there]
        return self._once("samples", make)

    def _rows(self):
        def make():
            trace, position, shard, ordinal, length, segment = self._take("trace_row")
            return _find(self._traces()[0], trace), position, shard, ordinal, length, segment
        return self._once("rows", make)

    def _steps(self):
        """The registered steps in the order of segment and step."""
        def make():
            segment, step, batch, read = self._take("segment_step")
            order = np.lexsort((step, segment))
            return segment[order], step[order], batch[order], read[order]
        return self._once("steps", make)

    def _step_of_trace(self) -> np.ndarray:
        """For each trace, its registered step (a position among ``_steps``), or -1."""
        def make():
            _trace, segment, step, _consumed = self._traces()
            segments, steps, _batch, _read = self._steps()
            numbers = np.unique(segments)
            wanted = _find(numbers, segment)
            keys = _pair(np.searchsorted(numbers, segments), steps)
            found = _find(keys, _pair(np.maximum(wanted, 0), step))
            return np.where(wanted >= 0, found, -1)
        return self._once("step of trace", make)

    def _sample_counts(self) -> np.ndarray:
        at = self._samples()[0]
        return np.bincount(at, minlength=self._traces()[0].shape[0])

    def traces_sound(self) -> bool:
        """True only where every trace has a registered step whose batch size is its
        count of samples, in its own count and in its sample rows: the statement of the
        trace check then gives nothing. False says no more than that it has to be asked."""
        consumed = self._traces()[3]
        of_step = self._step_of_trace()
        if (of_step < 0).any():
            return False
        batch = self._steps()[2][of_step]
        return bool((consumed != NULL).all() and (batch == consumed).all()
                    and (self._sample_counts() == consumed).all())

    def _by_trace(self):
        """For each trace, ``trace_states``' counts: sample rows, uncovered, unbacked."""
        def make():
            size = self._traces()[0].shape[0]
            at, key, covered, short = self._samples()
            row_at, position, _shard, _ordinal, length, _segment = self._rows()
            there = row_at >= 0
            of_row = _pair(row_at[there], position[there])
            keys, inverse = np.unique(of_row, return_inverse=True)
            held = np.zeros(keys.shape[0], np.int64)
            np.add.at(held, inverse.ravel(), length[there])
            found = _find(keys, key)
            backed = np.where(found >= 0, held[found] if keys.shape[0] else 0, 0)
            if (covered == NULL).any() or (short == NULL).any():
                raise ColumnUnread("a sample with no count")
            return (self._sample_counts(),
                    np.bincount(at[short != 0], minlength=size),
                    np.bincount(at[covered > backed], minlength=size))
        return self._once("by trace", make)

    def states(self, segment_id: int, upto_step: int, tell: Callable) -> list[TraceState]:
        """``trace_states`` up to a step, only the states that ``tell`` says something of.
        ``tell`` is asked once for all states that differ in their step alone."""
        segments, steps, batch, read = self._steps()
        chosen = np.nonzero((segments == segment_id) & (steps <= upto_step))[0]
        trace, t_segment, t_step, consumed = self._traces()
        rows, uncovered, unbacked = self._by_trace()
        here = np.nonzero(t_segment == segment_id)[0]
        here = here[np.argsort(t_step[here], kind="stable")]
        at = _find(t_step[here], steps[chosen])
        if not here.shape[0]:
            trace_at = np.full(chosen.shape[0], -1, np.int64)
        else:
            trace_at = np.where(at >= 0, here[at], -1)
        traced = trace_at >= 0

        def of_trace(column: np.ndarray, without: int) -> np.ndarray:
            if not column.shape[0]:
                return np.full(chosen.shape[0], without, np.int64)
            return np.where(traced, column[trace_at].astype(np.int64), without)

        table = np.stack((batch[chosen], read[chosen], traced, of_trace(consumed, NULL),
                          of_trace(rows, 0), of_trace(uncovered, 0), of_trace(unbacked, 0)),
                         axis=1).astype(np.int64)

        def state(number: int, values: list[int]) -> TraceState:
            size, last, seen, count, samples, short, over = values
            return TraceState(number, None if size == NULL else size, None if last == NULL else last,
                              bool(seen), None if count == NULL else count, samples, short, over)

        if not chosen.shape[0]:
            return []
        whole = np.ascontiguousarray(table).view(np.dtype((np.void, table.shape[1] * 8))).ravel()
        _values, first, inverse = np.unique(whole, return_index=True, return_inverse=True)
        said = np.array([bool(tell(state(int(steps[chosen[i]]), table[i].tolist()))) for i in first.tolist()])
        told = np.nonzero(said[inverse.ravel()])[0]
        return [state(number, values)
                for number, values in zip(steps[chosen[told]].tolist(), table[told].tolist())]

    def documents(self, segment_id: int, upto_step: int) -> tuple[list[ConsumedDocument], bool]:
        """``trace_documents`` of a segment up to a step, and whether every trace row
        that names the segment belongs to one of those traces."""
        _trace, t_segment, t_step, _consumed = self._traces()
        row_at, _position, shard, ordinal, _length, segment = self._rows()
        wanted = (t_segment == segment_id) & (t_step <= upto_step)
        mine = (row_at >= 0) & (wanted[row_at] if wanted.shape[0] else False)
        step = t_step[row_at[mine]] if wanted.shape[0] else t_step[:0]
        own = int((segment[mine] == segment_id).sum())
        ordered = int((segment == segment_id).sum()) == own
        shard, ordinal = shard[mine], ordinal[mine]
        if (shard == NULL).any() or (ordinal == NULL).any():
            raise ColumnUnread("a row with no document")
        order = np.lexsort((step, ordinal, shard))
        shard, ordinal, step = shard[order], ordinal[order], step[order]
        first = np.ones(shard.shape[0], bool)
        first[1:] = (shard[1:] != shard[:-1]) | (ordinal[1:] != ordinal[:-1])
        return (list(map(ConsumedDocument, shard[first].tolist(), ordinal[first].tolist(),
                         step[first].tolist())), ordered)
