"""Records that every rule reads alike, judged once (docs/coverage.md, "Kinds").

Two records of one JSONL artifact are of one **kind** when everything
``Session.occurrence`` reads of them is equal: the weak mark, the member parts and
source links that name the record, whether the request names it, every field of its
edge that a verdict rests on, what condition (g) says of a generation edge, and for
each input, in order, the parent's kind and whether it was used and selected. Kinds
are built from the origins downward out of whole columns. A shard's documents have
kinds too: the shard, the row's label and the kinds of the records the row names.

No rule of the proof is stated here. The unchanged ``Session.occurrence`` and
``Session.document`` judge the first record of each kind that is asked for, and
condition (g) is asked of ``Session._bound_established``. What a caller may take from
such a verdict for another record of the kind is what differs in nothing but names:
the verdict, the two generation and statement notes, the sources. A chain or a
failing link names records, and an answer reports the first one in its own order, so
each caller keeps its own verdicts (``records``, ``documents``). The jobs a "does not
contain" lists are each record's own: which of them a verdict collects, and in what
order, is read off the walk itself (``_places``).

The walk record by record stays (``Session(..., reference=True)``) and is the measure
of this one. Where a store is not as its schema says, this gives up (``declined``)
and the walk record by record answers, with its own errors.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from ..errors import EdgeParentMissing
from ..records import OccurrenceRef
from ..store._columns import ColumnUnread
from ._walk import CLEAR, ShardGate, Status

# Passes over the records whose parents have no kind yet. A record that has none
# after the last (a cycle, or a chain within one artifact longer than this) is its
# own kind and is judged by itself.
_PASSES = 64
_MOST_INPUTS = 32  # a record with more inputs is its own kind

# What the fields of the records a verdict is read from count for in a kind. A test
# holds these against the records' own fields, so that a new field is decided here.
EDGE_FIELDS = {
    "child": "its artifact; its locator only through what names the record",
    "inputs": "each input, see INPUT_FIELDS",
    "transform": "not counted: it names the job of a failing link, which is the first record's own",
    "parent_mode": "counted",
    "derivation": "counted",
    "verification": "counted",
    "label": "counted",
    "is_generation": "counted",
    "harness_log": "through condition (g), of a generation edge",
    "bound_field": "through condition (g), of a generation edge",
    "job_name": "whether there is one; through condition (g); read per record for the jobs",
}
INPUT_FIELDS = {"parent": "its kind", "used": "counted", "selected": "counted"}
LOG_FIELDS = {
    "job_name": "through condition (g); read per record for the jobs",
    "log_digest": "read per record for the jobs",
    "handed": "through condition (g); read per record for the jobs",
    "reads": "through condition (g); read per record for the jobs",
    "model": "read per record for the jobs; condition (h) is walked record by record",
    "harness": "through condition (g); read per record for the jobs",
    "handed_texts": "not stored",
    "hand_off_checked": "through condition (g)",
}
MAP_ROW_FIELDS = {
    "ordinal": "not counted: it names the document",
    "token_start": "not read by a verdict",
    "token_end": "not read by a verdict",
    "label": "counted",
    "parent": "its kind",
    "candidates": "their kinds",
    "fingerprint": "not read by a verdict",
}

_OWN = -1  # in a list of places: the record's own job
_READS = 4  # per artifact: record ids, edges, inputs, generation edges


@dataclass(frozen=True)
class _Asked:
    """Stands in a parent's verdict for its jobs, to see where the walk puts them."""

    number: int


class _Declined(Exception):
    """The columns do not give what the walk record by record would read."""


class Kinds:
    """The kinds of the records and documents one session meets."""

    def __init__(self, walk) -> None:
        self.walk = walk
        self.declined = False
        self._numbers: dict[tuple, int] = {}
        self._jobbed = np.zeros(0, bool)  # by kind: a generation edge at or above its records
        self._places_of: dict[object, tuple[int, ...]] = {}  # by kind, or by document key
        self._lines: dict[str, np.ndarray] = {}  # by artifact: occurrence ids in line order
        self._size = 0  # the arrays below are by occurrence id
        self._kind = np.zeros(0, np.int64)  # -1: not grouped
        self._start = np.zeros(0, np.int64)  # the record's parents are
        self._count = np.zeros(0, np.int64)  # _parents[start : start + count]
        self._parents = np.zeros(0, np.int64)
        self._edges: dict[int, object] = {}  # generation edges only
        self._jobs: dict[int, tuple[str, ...]] = {}
        self._refs: dict[int, OccurrenceRef] = {}
        self._maps: dict[str, dict] = {}
        self._ahead: dict[str, tuple] = {}  # columns read before they were asked for

    # ------------------------------------------------------------------------------
    # What a caller asks
    # ------------------------------------------------------------------------------

    def records(self, instance_id: str) -> Iterator[Status] | None:
        """The verdict on every record of a JSONL artifact, in line order; None when
        this cannot be given by kinds. Only the first verdict of a kind names the
        record it is given for."""
        if not self._load((instance_id,)):
            return None
        return self._records(instance_id)

    def rows(self, gate: ShardGate) -> dict[int, tuple[int, int, tuple[int, ...]]] | None:
        """By ordinal, in order: what each row of the shard's map says, as ``documents``
        takes it, with the records the rows name grouped; None when this cannot be done."""
        held = self._maps.get(gate.instance_id)
        if held is not None or self.declined:
            return held
        store = self.walk.store
        try:
            named = store.named_columns(gate.instance_id)
            if (named.candidate_artifact < 0).any() or ((named.parent >= 0) & (named.artifact < 0)).any():
                raise _Declined()  # a record that is gone: the walk record by record says so
            artifacts = np.unique(np.concatenate((named.artifact, named.candidate_artifact)))
            instances = store.instance_ids()
            if not self._load([instances[a] for a in artifacts.tolist() if a >= 0]):
                return None
            twins: dict[int, list[int]] = {}
            for ordinal, parent in sorted(zip(named.candidate_ordinal.tolist(), named.candidate.tolist())):
                twins.setdefault(ordinal, []).append(parent)
            rows = {ordinal: (label, parent, tuple(twins.get(ordinal, ())))
                    for ordinal, label, parent
                    in sorted(zip(named.ordinal.tolist(), named.label.tolist(), named.parent.tolist()))}
            if any(p >= 0 and self._kind_of(p) < 0 for _l, parent, more in rows.values()
                   for p in (parent, *more)):
                raise _Declined()
        except (_Declined, ColumnUnread):
            self.declined = True
            return None
        self._maps[gate.instance_id] = rows
        return rows

    def documents(self) -> Callable[[ShardGate, int], Status]:
        """``Session.document`` judged once per kind, for the rows ``rows`` gave. Only the
        first verdict of a kind names the document it is given for."""
        seen: dict[tuple, tuple[Status, bool]] = {}

        def document(gate: ShardGate, ordinal: int) -> Status:
            label, parent, twins = self._maps[gate.instance_id][ordinal]
            parents = twins if parent < 0 else (parent, *twins)
            key = (gate.instance_id, label, parent < 0, *(int(self._kind[p]) for p in parents))
            held = seen.get(key)
            if held is None:
                row = self.walk.store.map_row(gate.instance_id, ordinal)
                status = self.walk.document(gate, row)
                held = seen[key] = (status, status.verdict == CLEAR
                                    and any(self._jobbed[self._kind[p]] for p in parents))
            status, jobbed = held
            if not jobbed:
                return status
            places = self._places_of.get(key)
            if places is None:
                row = self.walk.store.map_row(gate.instance_id, ordinal)
                places = self._places_of[key] = self._places(
                    partial(self._judge_document, gate, row), parents)
            return _with_jobs(status, self._joined(None, places, parents))

        return document

    def ahead(self) -> tuple[list[Callable], Callable]:
        """Reads to make before anything is asked, and what takes their results: the
        columns of the JSONL artifacts the loud checks just looked at. It is a guess that
        saves time and decides nothing: a read that fails is made again, and fails in its
        place, when the walk comes to it, and what is not guessed is read then."""
        files = [] if self.walk.store.reading() is not None else sorted(
            instance for instance in self.walk.store.last_checked_record_artifacts()
            if instance not in self._lines and instance not in self._ahead)

        def take(results: list | None) -> None:
            for number, instance in enumerate(files if results is not None else ()):
                read = results[_READS * number:_READS * (number + 1)]
                if all(column is not None for column in read):
                    self._ahead[instance] = read

        return [_tried(task) for task in _reads_of(files)], take

    def _records(self, instance_id: str) -> Iterator[Status]:
        lines = self._lines[instance_id]
        kinds = self._kind[lines]
        seen: dict[int, tuple[Status, bool]] = {}
        for oid, kind in zip(lines.tolist(), kinds.tolist()):
            held = seen.get(kind)
            if held is None:
                status = self.walk.occurrence(self._ref(oid))
                held = seen[kind] = (status, status.verdict == CLEAR and bool(self._jobbed[kind]))
            status, jobbed = held
            yield _with_jobs(status, self._jobs_of(oid)) if jobbed else status

    def _kind_of(self, oid: int) -> int:
        return int(self._kind[oid]) if 0 <= oid < self._size else -1

    def _ref(self, oid: int) -> OccurrenceRef:
        ref = self._refs.get(oid)
        if ref is None:
            ref = self._refs[oid] = self.walk.store.occurrence_ref(oid)
        return ref

    def _parents_of(self, oid: int) -> list[int]:
        start = self._start[oid]
        return self._parents[start:start + self._count[oid]].tolist()

    # ------------------------------------------------------------------------------
    # Jobs: the only part of a kind's verdict that each record has of its own
    # ------------------------------------------------------------------------------

    def _judge_document(self, gate, row, answered: Callable) -> Status:
        return self.walk.document(gate, row, status_of=answered)

    def _judge_record(self, ref: OccurrenceRef, answered: Callable) -> Status:
        running: Generator = self.walk._eval(ref)
        value = None
        try:
            while True:
                value = answered(running.send(value))
        except StopIteration as done:
            return done.value

    def _places(self, judge: Callable, parents) -> tuple[int, ...]:
        """In what order a verdict takes its jobs from the record itself and from its
        parents, as places: ``_OWN``, or a position among ``parents``. The walk is asked
        with every parent's verdict marked, and its own answer is read."""
        named = [self._ref(p) for p in parents]
        asked: list[int] = []

        def answered(ref: OccurrenceRef) -> Status:
            asked.append(named.index(ref))
            return replace(self.walk.occurrence(ref), jobs=(_Asked(len(asked) - 1),))

        status = judge(answered)
        return tuple(asked[job.number] if isinstance(job, _Asked) else _OWN for job in status.jobs)

    def _jobs_of(self, oid: int) -> tuple[str, ...]:
        """The jobs of a "does not contain" record. It keeps its own stack, as the walk
        does, so that a long chain needs no deep recursion."""
        stack = [oid]
        while stack:
            top = stack[-1]
            if top in self._jobs:
                stack.pop()
                continue
            kind = int(self._kind[top])
            parents = self._parents_of(top)
            places = self._places_of.get(kind)
            if places is None:
                places = self._places_of[kind] = self._places(
                    partial(self._judge_record, self._ref(top)), parents)
            waiting = [parents[p] for p in places if p != _OWN
                       and self._jobbed[self._kind[parents[p]]] and parents[p] not in self._jobs]
            if waiting:
                stack.extend(waiting)
                continue
            self._jobs[top] = self._joined(top, places, parents)
            stack.pop()
        return self._jobs[oid]

    def _joined(self, oid: int | None, places: tuple[int, ...], parents) -> tuple[str, ...]:
        found: dict[str, None] = {}
        for place in places:
            if place == _OWN:
                log = self._edges[oid].harness_log
                self.walk.note_log(log)
                found.setdefault(log.job_name)
                continue
            parent = parents[place]
            if self._jobbed[self._kind[parent]]:
                found.update(dict.fromkeys(self._jobs_of(parent)))
        return tuple(found)

    # ------------------------------------------------------------------------------
    # Grouping
    # ------------------------------------------------------------------------------

    def _load(self, wanted: Iterable[str]) -> bool:
        """Group the records of these artifacts and of every artifact their records
        reach that is not grouped yet."""
        if self.declined:
            return False
        store = self.walk.store
        queue = sorted({instance for instance in wanted if instance not in self._lines})
        read: dict[str, tuple] = {}
        try:
            if queue and not self._size:
                self._grow(store.last_occurrence_id())
            instances = store.instance_ids() if queue else {}
            while queue:
                self._read([instance for instance in queue if instance not in self._ahead])
                reached: set[int] = set()
                for instance in queue:
                    read[instance] = self._ahead.pop(instance)
                    artifacts = read[instance][2].artifact
                    if (artifacts < 0).any():
                        raise _Declined()  # a parent that is gone
                    reached.update(np.unique(artifacts).tolist())
                queue = sorted({instances[a] for a in reached} - read.keys() - self._lines.keys())
            if read:
                self._group(read)
        except (_Declined, ColumnUnread, EdgeParentMissing):
            self.declined = True
            return False
        return True

    def _read(self, instances: list[str]) -> None:
        """Put the columns of these artifacts in ``_ahead``: out of the store's one
        reading where there is one, else by reads of their own."""
        store = self.walk.store
        held = {instance: store.record_columns(instance) for instance in instances}
        alone = [instance for instance in instances if held[instance] is None]
        columns = store.read_together(_reads_of(alone))
        for number, instance in enumerate(alone):
            self._ahead[instance] = columns[_READS * number:_READS * (number + 1)]
        shared = [instance for instance in instances if held[instance] is not None]
        generated = {instance: store.generation_made(instance) for instance in shared}
        edged = [instance for instance in shared
                 if generated[instance] is None and held[instance][1].generation.any()]
        generated.update(zip(edged, store.read_together(
            [partial(_generation, instance_id=instance) for instance in edged])))
        for instance in shared:
            self._ahead[instance] = [*held[instance], generated[instance] or []]

    def _grow(self, last: int) -> None:
        if not 0 <= last < 4_000_000_000:
            raise _Declined()
        self._size = last + 1
        self._kind = np.full(self._size, -1, np.int64)
        self._start = np.zeros(self._size, np.int64)
        self._count = np.zeros(self._size, np.int64)

    def _group(self, read: dict[str, tuple]) -> None:
        """Give every record of the artifacts read its kind."""
        store = self.walk.store
        oids = np.concatenate([columns[0] for columns in read.values()])
        order = np.argsort(oids, kind="stable")
        oids = oids[order]
        total = oids.shape[0]
        if total and (oids[0] < 0 or oids[-1] >= self._size):
            raise _Declined()

        def place(wanted: np.ndarray) -> np.ndarray:
            """Where each occurrence id stands among ``oids``."""
            at = np.minimum(np.searchsorted(oids, wanted), max(total - 1, 0))
            if wanted.shape[0] and (not total or (oids[at] != wanted).any()):
                raise _Declined()
            return at

        artifact = np.concatenate(
            [np.full(columns[0].shape[0], number) for number, columns in enumerate(read.values())])[order]
        head = np.zeros(total, np.int64)
        generation = np.zeros(total, bool)
        extra = np.zeros(total, np.int64)  # numbers what else counts for the record
        said: list[tuple] = [()]  # what each number of ``extra`` stands for
        bound = np.zeros(total, np.int64)

        for number, (instance, columns) in enumerate(read.items()):
            ids, edges, _inputs_read, generated = columns
            facts = self.walk._file_facts(instance)
            self._lines[instance] = ids
            if not facts.has_edges:
                continue
            at = place(edges.child)
            head[at] = edges.head * 4 + edges.generation * 2 + edges.has_job
            generation[at] = edges.generation.astype(bool)
            if edges.generation.any():
                for child, edge in generated:
                    self._edges[child] = edge
                children = np.array([child for child, _edge in generated], oids.dtype)
                bound[place(children)] = [self.walk._bound_established(edge) for _child, edge in generated]
                if any(child not in self._edges for child in edges.child[edges.generation != 0].tolist()):
                    raise _Declined()

        # what else counts, record by record: few records have any
        named: dict[int, list] = {}
        for instance in read:
            facts = self.walk._file_facts(instance)
            if facts.record_parts:
                for oid, *what in store.record_member_parts(instance):
                    named.setdefault(oid, []).append(("part", *what))
            if facts.record_links:
                for oid, *what in store.record_link_parts(instance):
                    named.setdefault(oid, []).append(("link", *what))
            if facts.has_weak:
                for oid in store.weak_record_ids(instance):
                    named.setdefault(oid, []).append(("weak",))
        for ref in self.walk.request.records:
            if ref.instance_id in read:
                oid = store.occurrence_id(ref)
                if oid is not None:
                    named.setdefault(oid, []).append(("requested",))

        # the inputs, by child and position
        children = np.concatenate([columns[2].child for columns in read.values()])
        positions = np.concatenate([columns[2].position for columns in read.values()])
        parents = np.concatenate([columns[2].parent for columns in read.values()])
        flags = np.concatenate([columns[2].used * 2 + columns[2].selected for columns in read.values()])
        child_at = place(children)
        kept = head[child_at] != 0  # the walk reads no edge of an artifact it saw none in
        order = np.lexsort((positions, child_at))
        order = order[kept[order]]
        child_at, parents, flags = child_at[order], parents[order], flags[order]
        if parents.shape[0] and (parents.min() < 0 or parents.max() >= self._size):
            raise _Declined()
        count = np.bincount(child_at, minlength=total)
        start = np.cumsum(count) - count
        rank = np.arange(child_at.shape[0]) - start[child_at]  # 0, 1, ... within a record
        self._start[oids] = start + self._parents.shape[0]
        self._count[oids] = count
        self._parents = np.concatenate((self._parents, parents))

        # one record named twice by an edge, or more inputs than are compared: alone
        by_parent = np.lexsort((parents, child_at))
        twice = child_at[by_parent][1:][(child_at[by_parent][1:] == child_at[by_parent][:-1])
                                        & (parents[by_parent][1:] == parents[by_parent][:-1])]
        alone = np.union1d(twice, np.nonzero(count > _MOST_INPUTS)[0])
        for at, oid in zip(alone.tolist(), oids[alone].tolist()):
            named.setdefault(oid, []).append(("alone", oid))
        extras: dict[tuple, int] = {}
        for oid, what in named.items():
            at = np.searchsorted(oids, oid)
            if at < total and oids[at] == oid:
                number = extras.setdefault(tuple(what), len(said))
                if number == len(said):
                    said.append(tuple(what))
                extra[at] = number

        width = int(min(count.max(initial=0), _MOST_INPUTS))
        pending = np.ones(total, bool)
        for _pass in range(_PASSES):
            unready = np.zeros(total, bool)
            unready[child_at[self._kind[parents] < 0]] = True
            ready = np.nonzero(pending & ~unready)[0]
            if not ready.shape[0]:
                break
            keys = np.zeros((ready.shape[0], 5 + width), np.int64)
            keys[:, 0] = artifact[ready]
            keys[:, 1] = head[ready]
            keys[:, 2] = extra[ready]
            keys[:, 3] = bound[ready]
            row_of = np.full(total, -1, np.int64)
            row_of[ready] = np.arange(ready.shape[0])
            listed = (row_of[child_at] >= 0) & (rank < width)
            keys[row_of[child_at[listed]], 5 + rank[listed]] = self._kind[parents[listed]] * 4 + flags[listed] + 1
            keys[:, 4] = np.minimum(count[ready], _MOST_INPUTS + 1)
            whole = np.ascontiguousarray(keys).view(np.dtype((np.void, keys.shape[1] * 8))).ravel()
            _values, first, inverse = np.unique(whole, return_index=True, return_inverse=True)
            numbers = np.empty(first.shape[0], np.int64)
            jobbed = list(self._jobbed.tolist())
            names = list(read)
            for index, at in enumerate(first.tolist()):
                row = keys[at].tolist()
                inputs = row[5:5 + min(row[4], width)]
                key = (names[row[0]], row[1], said[row[2]], row[3], row[4], *inputs)
                number = self._numbers.get(key)
                if number is None:
                    number = self._numbers[key] = len(jobbed)
                    jobbed.append(bool(generation[ready[at]]) or any(jobbed[(x - 1) // 4] for x in inputs))
                numbers[index] = number
            self._jobbed = np.array(jobbed, bool)
            self._kind[oids[ready]] = numbers[inverse.ravel()]
            pending[ready] = False

        left = np.nonzero(pending)[0]
        if left.shape[0]:
            first_number = self._jobbed.shape[0]
            for offset, oid in enumerate(oids[left].tolist()):
                self._numbers[("left", oid)] = first_number + offset
            self._jobbed = np.concatenate((self._jobbed, np.ones(left.shape[0], bool)))
            self._kind[oids[left]] = np.arange(first_number, first_number + left.shape[0])
        if (self._kind[parents] < 0).any():
            raise _Declined()  # a parent that is a record of no line of its artifact


def _reads_of(instances) -> list[Callable]:
    return [partial(method, instance_id=instance)
            for instance in instances
            for method in (_record_ids, _edges, _inputs, _generation)]


def _tried(task: Callable) -> Callable:
    """``task``, giving None where it cannot be done."""
    def tried(store):
        try:
            return task(store)
        except Exception:
            return None
    return tried


def _record_ids(store, *, instance_id):
    return store.record_id_column(instance_id)


def _edges(store, *, instance_id):
    return store.edge_columns(instance_id)


def _inputs(store, *, instance_id):
    return store.input_columns(instance_id)


def _generation(store, *, instance_id):
    return store.generation_edges(instance_id)


def _with_jobs(status: Status, jobs: tuple[str, ...]) -> Status:
    return status if jobs == status.jobs else replace(status, jobs=jobs)
