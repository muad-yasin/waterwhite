"""Lines that were not read (docs/recovery.md, "Lines that cannot be read").

A line of a JSONL file that is not blank and gives no text in the field that is read (it is
no JSON, no object, has no such field, holds something other than text there, is not UTF-8)
could hold any text, so it is never passed over in silence. A blank line, and a text that is
empty after the normaliser, are known to hold nothing."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from pathlib import Path

from .. import capture, ids, normalise
from ..errors import UnknownNormaliser


def step_6(conn: sqlite3.Connection, statements: list[str]) -> None:
    """Create the two tables, read every JSONL file that holds a line without a
    fingerprint, and mark as weak the recovered links a line that was not read may
    undermine. The caller holds the transaction: a stop leaves the store at version 5."""
    for statement in statements:
        conn.execute(statement)
    store_file = next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")
    folder = Path(store_file).parent
    files = conn.execute(
        "SELECT artifact_id, path, content_digest FROM artifact WHERE kind = 'jsonl' "
        "ORDER BY artifact_id"
    ).fetchall()
    if not files:
        return  # a new store, which names its normaliser only after the steps
    try:
        function = normalise.get(
            conn.execute("SELECT value FROM meta WHERE key = 'normaliser'").fetchone()[0])
    except UnknownNormaliser:
        function = None
    for artifact_id, path, digest in files:
        without = conn.execute(
            "SELECT COUNT(*) FROM occurrence WHERE artifact_id = ? AND fingerprint IS NULL",
            (artifact_id,),
        ).fetchone()[0]
        field, unread, looked = None, 0, 1
        if without:
            found = None
            if path is not None:
                file = Path(path) if Path(path).is_absolute() else folder / path
                found = _read_again(conn, artifact_id, file, digest, function)
            field, unread, looked = (None, without, 0) if found is None else (*found, 1)
        conn.execute(
            "INSERT INTO file_text (artifact_id, text_field, unread, looked) VALUES (?, ?, ?, ?)",
            (artifact_id, field, unread, looked),
        )
    # A file is never its own input, so its own unread lines put none of its links in doubt.
    conn.execute(
        "INSERT INTO weak_link (occurrence_id) "
        "SELECT e.child_id FROM edge e JOIN occurrence o ON o.occurrence_id = e.child_id "
        "WHERE e.derivation IN ('fingerprint', 'function') AND EXISTS "
        "(SELECT 1 FROM file_text f WHERE f.unread > 0 AND f.artifact_id <> o.artifact_id)"
    )


def _read_again(
    conn: sqlite3.Connection,
    artifact_id: int,
    file: Path,
    digest: str,
    function: Callable[[str], str] | None,
) -> tuple[str | None, int] | None:
    """(text field, unread lines) of a file registered before version 6, or None when it
    cannot be read as it was registered. The store did not keep the field. A line with a
    fingerprint shows it; a file with no such line was read with a field that is not known."""
    stored = dict(conn.execute(
        "SELECT CAST(substr(locator, 2) AS INTEGER), fingerprint FROM occurrence "
        "WHERE artifact_id = ?", (artifact_id,)))
    if not file.is_file():
        return None
    fields: set[str] | None = None  # the fields that give every fingerprint seen
    empty_handed: list[bytes] = []  # the lines without one that are not blank
    hasher = ids.ContentHasher()
    try:
        for number, raw in enumerate(ids.read_lines(file, hasher), start=1):
            fingerprint = stored.get(number)
            if fingerprint is None:
                if raw.strip():
                    empty_handed.append(raw)
            elif function is not None and (fields is None or len(fields) > 1):
                here = _fields_giving(raw, fingerprint, function)
                fields = here if fields is None else fields & here
    except OSError:
        return None
    if hasher.hexdigest() != digest:
        return None
    read_with = sorted(fields) if fields else ["text"]
    unread = sum(
        1 for raw in empty_handed
        if not all(_holds_nothing(raw, field, function) for field in read_with)
    )
    return (read_with[0] if fields is not None and len(fields) == 1 else None), unread


def _fields_giving(raw: bytes, fingerprint: bytes, function: Callable[[str], str]) -> set[str]:
    try:
        row = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return set()
    if not isinstance(row, dict):
        return set()
    found = set()
    for key, value in row.items():
        if isinstance(value, str):
            try:
                if ids.fingerprint(function(value)) == fingerprint:
                    found.add(key)
            except UnicodeEncodeError:
                pass
    return found


def _holds_nothing(raw: bytes, field: str, function: Callable[[str], str] | None) -> bool:
    text = capture.line_text(raw, field)
    return text is not None and (text if function is None else function(text)) == ""
