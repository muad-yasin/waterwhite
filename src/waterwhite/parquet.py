"""Parquet: write one text column of a file as JSONL and ingest that (docs/parquet.md).

The store holds the JSONL file, never the Parquet file, so every answer is about the
converted file. The same rows in the same order give the same bytes, whatever the row
groups, the compression or the string type of the Parquet file. A null stays ``null``: the
line gives no text and counts as not read (docs/recovery.md, "Lines that cannot be read"),
until the user states that it holds no record. Nothing here makes that statement.

pyarrow is an optional dependency (the ``parquet`` extra). It is imported when a file is
converted, and nothing else of the tool needs it.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from . import capture, ids
from .errors import InputNotRead, InvalidRecord, PyarrowUnavailable, WaterwhiteError, WriteRefused

__all__ = ["ParquetIngest", "ingest_parquet"]

# Rows read from the Parquet file and held at a time.
BATCH_ROWS = 1_000
# Bytes read ahead in a column chunk. Without it a chunk is read whole, and memory grows
# with the size of a row group.
BUFFER_BYTES = 1 << 20
# The note of a conversion stands beside the output, under the output's name and this.
NOTE_SUFFIX = ".note.json"


@dataclass(frozen=True)
class ParquetIngest:
    """What one call wrote and registered."""

    instance: str
    artifact: str
    records: int  # rows of the Parquet file, which are lines of the output
    null_lines: tuple[int, ...]  # the lines written from a null, counted from 1
    output: str
    content_digest: str  # SHA-256 of the output
    parquet_digest: str  # SHA-256 of the Parquet file
    note: str

    @property
    def null_lines_argument(self) -> str | None:
        """The null lines in the form ``--holds-no-record`` takes, or None without one."""
        if not self.null_lines:
            return None
        return f"{self.artifact}:{','.join(map(str, self.null_lines))}"


def _pyarrow():
    try:
        import pyarrow
        import pyarrow.parquet
    except ImportError as error:
        raise PyarrowUnavailable(
            "reading Parquet needs pyarrow, which cannot be imported; install it from a "
            'checkout of waterwhite with: python -m pip install ".[parquet]"',
            cause=str(error),
        ) from None
    return pyarrow, pyarrow.parquet


def _texts(path: Path, column: str) -> Iterator[str | None]:
    """The values of one text column, row by row, read a batch at a time."""
    pa, pq = _pyarrow()

    def unread(error: Exception) -> InputNotRead:
        return InputNotRead(f"{path} cannot be read as Parquet: {error}", file=str(path))

    try:
        file = pq.ParquetFile(path, pre_buffer=False, buffer_size=BUFFER_BYTES)
        schema = file.schema_arrow
    except (pa.ArrowException, OSError) as error:
        raise unread(error) from None
    found = schema.names.count(column)
    if found != 1:
        raise InputNotRead(
            f"{path} has {'more than one column' if found else 'no column'} {column!r}; its "
            f"columns are: {', '.join(schema.names)}",
            file=str(path), column=column,
        )
    kind = schema.field(column).type
    value = kind.value_type if pa.types.is_dictionary(kind) else kind
    string_view = getattr(pa.types, "is_string_view", None)  # not in every pyarrow
    if not (pa.types.is_string(value) or pa.types.is_large_string(value)
            or pa.types.is_null(value) or (string_view is not None and string_view(value))):
        raise InputNotRead(
            f"the column {column!r} of {path} is not a text column: its type is {kind}",
            file=str(path), column=column,
        )
    try:
        for batch in file.iter_batches(batch_size=BATCH_ROWS, columns=[column]):
            # A name with a dot also selects a nested field of that path: take it by name.
            yield from batch.column(batch.schema.get_field_index(column)).to_pylist()
    except UnicodeDecodeError:
        raise InputNotRead(f"the column {column!r} of {path} holds bytes that are not UTF-8 text",
                           file=str(path), column=column) from None
    except (pa.ArrowException, OSError) as error:
        raise unread(error) from None


def _convert(path: Path, target: Path, column: str, normaliser: str) -> tuple[int, list[int]]:
    """Write the column to ``target``, one line a row. Returns the rows and the null lines.
    A column in which no row holds a text is refused."""
    rows, nulls, has_text = 0, [], False
    try:
        with open(target, "x", encoding="utf-8", newline="") as out:
            for value in _texts(path, column):
                rows += 1
                if value is None:
                    nulls.append(rows)
                elif not has_text:
                    has_text = bool(capture.normalise_text(normaliser, value))
                out.write(json.dumps({"text": value}, ensure_ascii=False) + "\n")
    except OSError as error:
        raise WriteRefused(f"the output cannot be written: {error}") from None
    if not has_text:
        raise InputNotRead(
            f"{path} holds no text in the column {column!r}: {rows} rows, {len(nulls)} of them "
            "null and the others empty",
            file=str(path), column=column,
        )
    return rows, nulls


def _noted_output(note: Path) -> object:
    """The output digest a note names, or None for a file that is no note."""
    try:
        held = json.loads(note.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return held.get("output_digest") if isinstance(held, dict) else None


def ingest_parquet(
    store,
    path: capture.PathLike,
    out: capture.PathLike,
    *,
    source: str,
    member: str,
    revision: str,
    name: str | None = None,
    column: str = "text",
) -> ParquetIngest:
    """Write the column ``column`` of the Parquet file ``path`` to the JSONL file ``out``,
    ingest that file as a member of ``source`` (``capture.ingest_jsonl``) and write a note
    of the conversion beside it.

    A refusal raises a named error and leaves no output, no note and nothing in the store.
    An ``out`` that already holds these very bytes is taken as it is; any other file there
    is refused and never written over."""
    artifact = member if name is None else name
    capture.require_member_free(store, source=source, member=member, revision=revision)
    if not artifact:
        raise InvalidRecord("the artifact name is missing")
    _pyarrow()  # named before anything is looked at
    path, out = Path(path), Path(out)
    if not path.is_file():
        raise InputNotRead(f"there is no file at {path}", file=str(path))
    if not out.parent.is_dir():
        raise InvalidRecord(f"there is no folder {out.parent} to write the output in")
    note = out.with_name(out.name + NOTE_SUFFIX)
    drafts = [out.parent / f".waterwhite-{uuid.uuid4().hex}.part" for _ in range(2)]
    draft, draft_note = drafts
    before = ids.file_digest(path)
    try:
        rows, nulls = _convert(path, draft, column, capture.store_normaliser(store))
        if ids.file_digest(path) != before:
            raise InputNotRead(f"{path} changed while it was read", file=str(path))
        digest = ids.file_digest(draft)
        there = out.exists() or out.is_symlink()
        if there and not (out.is_file() and ids.file_digest(out) == digest):
            raise InvalidRecord(
                f"another file stands at {out} and is not written over; name another output")
        if note.exists() and _noted_output(note) != digest:
            raise InvalidRecord(
                f"another file stands at {note} and is not written over; name another output")
        draft_note.write_text(json.dumps(
            {"parquet_digest": before, "rows": rows, "column": column, "output_digest": digest},
            indent=2) + "\n", encoding="utf-8")
        if not there:
            os.replace(draft, out)
        try:
            instance = capture.ingest_jsonl(store, out, source=source, member=member,
                                            revision=revision, name=artifact)
        except WaterwhiteError:
            if not there:
                out.unlink()  # this call wrote it, and the store did not take it
            raise
        os.replace(draft_note, note)
    finally:
        for left in drafts:
            left.unlink(missing_ok=True)
    return ParquetIngest(instance=instance, artifact=artifact, records=rows,
                         null_lines=tuple(nulls), output=str(out), content_digest=digest,
                         parquet_digest=before, note=str(note))
