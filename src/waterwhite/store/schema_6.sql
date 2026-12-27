-- Step 6 of the store's schema (versioned and migrated stepwise, as the steps before it).
-- This script brings a version-5 store to version 6. A new store runs steps 1 to 6,
-- so a new store and a migrated one hold the same schema.

-- What was read of each JSONL file. ``unread`` counts the lines that are not blank and gave
-- no text in the field that was read: such a line could hold any text. ``text_field`` is NULL
-- where it is not known (a file registered before version 6 whose lines do not show it).
-- ``looked`` is 0 when the migration could not read the file again (it is away, or it is not
-- the file that was registered); ``unread`` then counts every line without a fingerprint.
CREATE TABLE file_text (
    artifact_id INTEGER PRIMARY KEY REFERENCES artifact(artifact_id),
    text_field  TEXT,
    unread      INTEGER NOT NULL CHECK (unread >= 0),
    looked      INTEGER NOT NULL DEFAULT 1 CHECK (looked IN (0, 1))
);

-- The recovered links, by the record that has them, that were made before version 6 while
-- another file of the store had lines that were not read. The store never recorded which
-- files a recovery was given, so none of them can be told from a link that left such a line
-- out. A weak link shows nothing: its record reads "may contain" until the recovery is run
-- again with every input read in full (``Store.add_recovered_edges`` then replaces it).
CREATE TABLE weak_link (
    occurrence_id INTEGER PRIMARY KEY REFERENCES occurrence(occurrence_id)
);

-- A user's statement, given to one recovery, that a named line of one of its inputs holds no
-- record although it cannot be read. The recovered links of that run rest on it, so it is kept
-- with them and an answer of "does not contain" that rests on them names it.
CREATE TABLE stated_no_record (
    artifact_id       INTEGER NOT NULL REFERENCES artifact(artifact_id),  -- the file the step wrote
    derivation        TEXT NOT NULL CHECK (derivation IN ('fingerprint', 'function')),
    step_name         TEXT NOT NULL,
    step_version      TEXT NOT NULL,
    param_digest      TEXT NOT NULL,
    input_artifact_id INTEGER NOT NULL REFERENCES artifact(artifact_id),
    line              INTEGER NOT NULL CHECK (line >= 1),
    PRIMARY KEY (artifact_id, derivation, step_name, step_version, param_digest,
                 input_artifact_id, line)
) WITHOUT ROWID;
