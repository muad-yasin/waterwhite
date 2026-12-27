# Install and use

Moved here word for word from the README. "Known limits", named under "Install", is in [limits.md](limits.md).

## Install

You need Python 3.12 or newer and numpy 2 or newer; `pip` installs numpy as the one required dependency. Waterwhite was built and tried on Fedora 44, where the tests used CPython 3.12 with the Megatron environment and, without it, CPython 3.14. Tests also ran on Ubuntu 24.04 servers. The measurement batch ran on Ubuntu 24.04.4 LTS. These are the operating systems the project has tried. No support for any other operating system is claimed. See Known limits for the test branch that uses a worker for each core, at most 16. From a checkout of this repository:

```
python -m pip install .
```

This line, and the wheel built from the checkout, were run in a fresh virtual environment on one laptop, on Python 3.12 and on 3.14, and the commands of `docs/quickstart.md` were run there against the installed wheel. Nothing is claimed for a hosted runner. A test run uses the checkout's own sources unless `WATERWHITE_EXPECT_INSTALLED` is set, as `.github/workflows/tests.yml` sets it.

Optional parts, each needed only for what it names:

- `python -m pip install ".[cyclic]"` adds torch. It is needed only to register a run that was read with the cyclic sampler, whose shuffle the join computes.
- `python -m pip install ".[parquet]"` adds pyarrow. It is needed only to convert a Parquet file (`docs/parquet.md`).
- `python -m pip install ".[test]"` adds pytest.
- The confined harness needs Linux and bubblewrap (`docs/confine.md`). The pipeline replica and the oracle need a Megatron environment built by `tools/setup_megatron_env.sh`. Neither is needed to record evidence with the capture calls or to ask a question of a store.

## Use

```
waterwhite <command> --store <file> [--format json|text] ...
```

The commands are `init`, `ingest-parquet`, `query`, `show`, `check`, `migrate`, `register-run`, `compare-hand-off`, `replay`, `recover`, `report` and `verify`. Every command prints one JSON document (or a few lines of text with `--format text`); an error prints one JSON object on standard error. `docs/cli.md` describes each command, its exit codes and the form of every error.

`docs/quickstart.md` is one small path from an empty folder to an answer: make a store, record a tiny pipeline with the capture calls, check the store, and ask what a withdrawn record reaches. The commands it shows are run by a test and their output is compared with what the page states.

A script that gates on `verify` reads `docs/cli.md`, under "verify", before it relies on the command's exit status. By default `verify` exits 0 whenever it made the verification, even when the two sides differ; `--require-held` makes it exit 5 when the conditions listed there are not all held, and the document is printed either way.
