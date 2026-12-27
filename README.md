# Waterwhite

Waterwhite is a free, open-source command-line tool for teams that train language models. When a data source has to be withdrawn, it tells you three things: which of your files, tokenized shards, mixtures and checkpoints the source reaches, which records a rebuilt file can keep, and what has to be built again. That includes what was derived from the source through recorded steps, such as a translation. It answers from evidence recorded about how those artifacts were made. It does not do the rebuilding itself.

## A short example

A source file `A.jsonl` holds three records. A step copies lines 1 and 3 into a release file. The [quickstart](docs/quickstart.md) records this in a store, `evidence.db`. Then you ask what withdrawing one record reaches. Line 3 of the source is in the release, as its line 2:

```console
$ waterwhite query withdraw A --record src/A:L3 --artifact release --store evidence.db --format text
release (jsonl) under withdraw A (members: A/r1), records: src/A:L3
  contains
  chain: release:L2 <- src/A:L3
```

Line 2 of the source is not in the release:

```console
$ waterwhite query withdraw A --record src/A:L2 --artifact release --store evidence.db --format text
release (jsonl) under withdraw A (members: A/r1), records: src/A:L2
  does not contain
  scope: source A, members A/r1
    records: src/A:L2
    records walked: 2
```

Without `--record`, the question is about the whole source.

## What you get

**An answer for each artifact**, one of four:

| Answer | What it means |
|---|---|
| contains | a recorded chain of evidence leads from the artifact to a record of the source |
| may contain | the artifact has its own record, and a link on the way is missing, weak or unverified |
| does not contain | a proof holds: every record of the artifact is traced to its origin, and none of the origins is in the request. The scope of the proof is printed with it |
| not covered | the artifact's own record is missing, or the store was never told of the artifact |

**A rebuild report** (`waterwhite report withdraw <source>`): for every release, import, shard and mixture the action to take, for every record of a file that has to be rewritten its own action and the reason, and for every training run the points to restart from.

**A check of the repair** (`waterwhite verify`): you hand it what your builder made, and it checks that against the report. By default `verify` exits 0 whenever it made the verification, even when the two sides differ. A script that gates on it reads [docs/cli.md](docs/cli.md), under "verify", and uses `--require-held`.

## Before you trust an answer

- **Exact about recorded evidence, not about the world.** The parents a step states for its output, such as the list a generation job gives, are stored and not compared with what the job read.
- **Withdrawal follows the source you name.** The same text that arrived under another source is outside it.
- **A generating model is not counted by default.** What a model carries into the text it generates is not assessed, and a "does not contain" past a generation step says so.
- **No defence against someone editing the database.** A store whose rows were edited outside the tool is read as stored.
- **No claim of legal compliance**, and no claim about cost or effect beyond what was measured on a named workload.
- **This is a first build**, tested against a hand-checked fixture and a pipeline replica.

The full statement, and everything that is not built or not checked, is in [docs/limits.md](docs/limits.md).

## What it works with today

It works with:

- **JSONL files.** Your pipeline records them by calling the capture functions from Python. No command ingests a JSONL file.
- **Parquet source files, through a conversion.** `ingest-parquet` writes one text column to a JSONL file and ingests that; every answer is then about the converted file ([docs/parquet.md](docs/parquet.md)).
- **Some steps that ran without those calls.** `recover` derives the links from the files left behind for copy steps (shuffle, chunk, merge), for tokenization, and for a cleaning step whose function is the store's normaliser. A generation step is not recovered.
- **Tokenized shards in Megatron's `.bin` and `.idx` form**, and mixtures of them. A wrapper around your tokenizer run records which line each document came from.
- **Training runs on Megatron `core_v0.20.0`**, read with its sequential or cyclic sampler. A run on another release or sampler gets no data-order trace, and its checkpoints answer "may contain".

It does not:

- take any input format other than JSONL, those shards and, converted to JSONL first, Parquet;
- support other training frameworks;
- ship ready connectors to pipeline tools, or a training wrapper: your training code writes the run record ([docs/interfaces.md](docs/interfaces.md), section 8.1);
- carry out a repair: it rewrites no file, regenerates no record and trains nothing.

## The size it was measured at

The largest workload measured has 100,000 source records of generated data from the project's pipeline replica (2,000 characters each, one derivation, four sources, partitioned layout). Nothing larger has been measured.

**Time to answer grows with the store.** Measured on one laptop (Fedora 44, 13 GB of memory, a four-core quota), one run at a time, median of three, on an earlier state of the code (tree `47a506ae`):

| Question | 10,000 source records | 100,000 source records |
|---|---|---|
| about one checkpoint | 1.77 s | 18.06 s |
| across the whole store | 2.21 s | 21.37 s |

**Recording evidence slows the build.** Source records built per second by the replica, median of three runs, on one cloud server (16 shared virtual CPUs, about 32.9 GB, Ubuntu 24.04.4), with builds launched several at a time, on the tree of the first commit:

| Workload | Recording off | Recording on |
|---|---|---|
| 10,000 records, one worker | 315.6 | 192.4 |
| 10,000 records, four workers | 804.8 | 297.7 |
| 100,000 records, one worker | 1,562.6 | 446.6 |
| 100,000 records, four workers | 2,748.4 | 522.4 |

On the tree of the first commit, the store file for 100,000 source records was 125,243,392 bytes (about 125 MB); the schema has changed since, and a store is larger today. These figures hold for that workload on those machines and for nothing else. Conditions and the other figures: [docs/costs.md](docs/costs.md) and [docs/measurements.md](docs/measurements.md).

## Install

You need Python 3.12 or newer and numpy 2 or newer, which `pip` installs. From a checkout of this repository:

```
python -m pip install .
```

It has been tried on Fedora 44 and on Ubuntu 24.04 servers. No support for another operating system is claimed. Optional parts, each needed only for what it names:

- `python -m pip install ".[cyclic]"` adds torch, to register a run read with the cyclic sampler.
- The confined harness, which restricts which files a job can open, needs Linux and bubblewrap.
- The pipeline replica and the oracle need a Megatron environment (`tools/setup_megatron_env.sh`). Recording evidence and asking questions do not.

A store made by an earlier state of this repository may need `waterwhite migrate`; a command that refuses such a store says so. The commands and more detail: [docs/install.md](docs/install.md).

## Read more

- [docs/quickstart.md](docs/quickstart.md): from an empty folder to an answer
- [docs/cli.md](docs/cli.md): every command, its exit codes and errors
- [docs/capture.md](docs/capture.md): the capture calls your pipeline makes
- [docs/coverage.md](docs/coverage.md): how an answer is proved
- [docs/rebuild.md](docs/rebuild.md): the report, restart points and verification
- [docs/limits.md](docs/limits.md): what the answers are exact about, and known limits
- [docs/costs.md](docs/costs.md): the measured costs
- [docs/status.md](docs/status.md): status, history and the comparison with other tools on questions written by this project
- [DECISIONS.md](DECISIONS.md) and [the build plan](docs/WATERWHITE_BUILD_PLAN.markdown): why it is built this way

## Licence

MIT. See `LICENSE`.
