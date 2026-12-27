# Data in Parquet

The tool reads JSONL. `ingest-parquet` writes one text column of a Parquet file to a JSONL
file, ingests that file as a member of a source, and writes a note of the conversion beside
it. **The store holds the JSONL file and never the Parquet file**, so every answer is about
the converted file.

## Install

From a checkout of the repository:

```
python -m pip install ".[parquet]"
```

This adds pyarrow, which is large (163 MB unpacked for the 26.0.0 copy this page was tried
with). It is needed to convert a file and for nothing else: a question of a store needs no
pyarrow.

## Convert and ingest

```
waterwhite ingest-parquet A.parquet --out A.jsonl \
    --source A --member A/r1 --revision r1 --store evidence.db
```

From Python:

```python
from waterwhite import parquet
from waterwhite.store import Store

with Store.open("evidence.db") as store:
    made = parquet.ingest_parquet(store, "A.parquet", "A.jsonl",
                                  source="A", member="A/r1", revision="r1")
    print(made.records, made.null_lines)
```

- The column is `text`, or the one `--column` names. It becomes the field `text` of each
  line. No other column is written.
- Row n of the Parquet file is line n of the output, and the record is `NAME:Ln`. `NAME` is
  `--name`, or the member's name without it.
- `A.jsonl` is the file the store registers. Keep it.
- The note `A.jsonl.note.json` holds the SHA-256 of the Parquet file, the row count, the
  column and the SHA-256 of the output. No command reads it to answer or to check anything;
  it is there so that you can say which file was converted.

The column may be of a string type (`string`, `large_string`, `string_view`) or a
dictionary of strings.

## What an answer rests on

Two conditions. The tool cannot check either.

1. **Every Parquet file of every source is converted and ingested.** A Parquet file nobody
   converted is not searched, and no answer says that it was left out.
2. **Every later step is recorded, or is one that can be recovered.** Where your pipeline
   records its steps with the capture calls ([capture.md](capture.md)), it states which line
   each record came from. Where it did not, `recover` links records by equal text after the
   store's normaliser ([recovery.md](recovery.md)). A record whose text a step changed
   without recording it matches nothing and reads "may contain".

**"does not contain" is about the converted file.** The tool saw the Parquet file once, to
convert it. If the pipeline's data is not what was converted, the answer does not cover it.

Only the input side changes. What your pipeline writes is still JSONL or Megatron shards.

## Rows with no text (null)

A null is written as `{"text": null}`, never as `""`. The command counts such rows
(`null_rows`) and names their lines in the form `--holds-no-record` takes:

```json
"null_rows": 2,
"null_lines": "A/r1:3,6"
```

A line with no text could hold anything. So **while a source file holds one, a recovery that
reads that file links nothing**: every record of the later file reads "may contain", under
every source. Steps your pipeline recorded itself are not affected.

If you have looked, and these rows hold no record, state it:

```
waterwhite recover copy-step release --input A/r1 --input B/r1 --step-name shuffle \
    --holds-no-record A/r1:3,6 --store evidence.db
```

The claim is then yours, not the tool's. It is stored, and every "does not contain" that
rests on it says so. The command above never makes it for you. Writing an empty text for a
null in a script of your own makes the same claim and leaves no trace of it.

`--holds-no-record` takes line numbers one by one, with no ranges. It may be given several
times for one file, which is the way round the length a system allows one argument (128 KiB
on Linux). From Python the lines are a list (`holds_no_record={"A/r1": [3, 6]}`).

## A rewritten, reordered or extended Parquet file

- **The same rows in the same order** give the same JSONL bytes, whatever the row groups,
  the compression or the string type. Running the same command again is accepted as the same
  artifact, and the note takes the new Parquet digest.
- **Rows added, removed or reordered** give other bytes, and `Ln` then names another row.
  The command does not write over the earlier output. Treat the file as a new revision: a
  new `--out`, `--revision`, `--member` and, if you set it, `--name`. `Ln` of the earlier
  artifact still means line n of the earlier conversion.
- A member can hold several files. Other rows ingested under an existing member, at the same
  revision and with another `--name`, become a second file of that member, and the first
  stays.
- Do not name a revision by the Parquet file's digest. A rewrite that changes no row changes
  the digest, and the same member under another revision is refused.

## What is refused

Each of these exits 4, names what is wrong, and leaves no output, no note and nothing in the
store:

| Refused | Error |
|---|---|
| pyarrow cannot be imported | "pyarrow not available" |
| no such file, or not a Parquet file | "input not read" |
| no column of that name, or two | "input not read" |
| a column that is not text: numbers, bytes, nested or list columns | "input not read" |
| bytes in the column that are not UTF-8 | "input not read" |
| no row holds a text (all null or empty, or no rows) | "input not read" |
| the Parquet file changed while it was read | "input not read" |
| another file stands at `--out`, or at the note's place | "invalid record" |
| the output's folder is missing | "invalid record" |
| the output cannot be written | "write refused" |
| the member is registered under another source or revision | "invalid record" |
| the artifact name already names another file | "invalid record" |

A run that is killed, not refused, can leave a finished output file or a
`.waterwhite-*.part` file beside it. Running the same command again takes a finished output
as it is.

## Size and memory

Measured with 100,000 rows of 2,000 characters each (201 MB as Parquet, 201 MB as JSONL;
random hexadecimal text) on a laptop busy with other work (load average about 7):

| Row groups | Wall time | Peak resident memory |
|---|---|---|
| 10 | 8.8 s | 139 MB |
| 1 | 12.1 s | 124 MB |

The Parquet file is read in batches. The ingest that follows keeps an entry for every line
in memory, as every ingest does, so memory grows with the number of rows. Nothing above
100,000 rows was measured.

## Not built

Records named by an id column; nested or list columns; a conversation spread over several
columns; Parquet as a format of the store.
