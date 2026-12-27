"""pyarrow is optional (docs/parquet.md): the tool loads without it, and a conversion
asked for without it is refused. These tests need no pyarrow.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

from waterwhite import cli
from waterwhite.store import Store


def test_the_tool_loads_without_pyarrow():
    """In a process of its own: nothing of the tool imports pyarrow until a file is converted."""
    source = str(Path(cli.__file__).parents[1])  # the tree under test, or the installed package
    path = os.pathsep.join(p for p in (source, os.environ.get("PYTHONPATH")) if p)
    loaded = subprocess.run(
        [sys.executable, "-c",
         "import sys, waterwhite.cli, waterwhite.capture, waterwhite.parquet\n"
         "print(sorted(m for m in sys.modules if m.split('.')[0] == 'pyarrow'))"],
        capture_output=True, text=True, check=True, env=os.environ | {"PYTHONPATH": path})
    assert loaded.stdout == "[]\n"


def test_a_conversion_without_pyarrow_says_how_to_install_it_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)  # an import of it now fails
    db = tmp_path / "s.db"
    with Store.create(db, normaliser="control-chars/1"):
        pass
    (tmp_path / "a.parquet").write_bytes(b"not looked at")
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(["ingest-parquet", str(tmp_path / "a.parquet"), "--out", str(tmp_path / "a.jsonl"),
                     "--source", "A", "--member", "A/r1", "--revision", "r1", "--store", str(db)],
                    stdout=out, stderr=err)
    said = json.loads(err.getvalue())
    assert (code, out.getvalue(), said["error"]) == (4, "", "pyarrow not available")
    assert 'python -m pip install ".[parquet]"' in said["detail"]
    assert not (tmp_path / "a.jsonl").exists()
    with Store.open(db, readonly=True) as store:
        assert list(store.artifacts()) == []
