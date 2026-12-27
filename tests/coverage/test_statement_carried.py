"""A "does not contain" that rests on a statement that an input line holds no record names
the statement however long the way from the question to the recovered link is: through a
shard, a checkpoint, further copy steps and a generating model."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from waterwhite import capture, coverage, recovery, requests
from waterwhite import vocabulary as v

REPO = Path(__file__).resolve().parents[2]


def _kit():
    held = sys.modules.get("e2_kit")
    if held is not None:
        return held
    spec = importlib.util.spec_from_file_location("e2_kit", REPO / "tests" / "extensions" / "e2_kit.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["e2_kit"] = module
    spec.loader.exec_module(module)
    return module


kit = _kit()
ww = kit.ww

STATEMENT = [{"artifact": "X", "step": "export", "input": "src/J", "lines": [2]}]


@pytest.fixture
def world(tmp_path):
    """The library world, and beside it a file X recovered from the sources M and J, whose
    second line a user states to hold no record."""
    built = ww.build(tmp_path)
    store = built.store
    for name, content in (("M", '{"text": "m one"}\n'), ("J", '{"text": "j one"}\nnot a record {\n')):
        path = built.folder / f"src/{name}.jsonl"
        path.write_text(content)
        built.ids[f"src/{name}"] = capture.ingest_jsonl(
            store, path, source=name, member=f"{name}/r1", revision="r1", name=f"src/{name}")
    (built.folder / "X.jsonl").write_text('{"text": "m one"}\n')
    built.ids["X"] = recovery.register_found_file(store, built.folder / "X.jsonl", name="X")
    made = recovery.recover_copy_step(store, "X", ["src/M", "src/J"], step=capture.step_ref("export", "1"),
                                      holds_no_record={"src/J": [2]})
    assert made.recovered == 1
    yield built
    built.store.close()


def negative(world, artifact: str, source: str = "J", **narrowed) -> list:
    """The statements the "does not contain" of ``artifact`` names."""
    request = requests.withdraw(world.store, source, **narrowed)
    answer = coverage.answer(world.store, artifact, request).to_json()
    assert answer["answer"] == "does not contain", answer
    return answer["scope"].get("stated_no_record", [])


def test_a_shard_names_the_statement(world):
    kit.add_history(world, "s", ww.ref(world["X"], 1))
    assert negative(world, "shard-s") == STATEMENT


def test_a_checkpoint_names_the_statement(world):
    kit.add_history(world, "s", ww.ref(world["X"], 1))
    assert negative(world, "s@1") == STATEMENT


def test_a_statement_two_copy_steps_up_is_named(world):
    below = "X"
    for name in ("Y", "Z2"):
        world.ids[name] = ww.record(
            world.store, world.folder / f"{name}.jsonl", ["m one"], name, v.ROLE_INTERMEDIATE,
            ww.step("copy", name), [world[below]], [ww.copy_edge(1, ww.ref(world[below], 1))])
        below = name
    kit.add_history(world, "s", ww.ref(world["Z2"], 1))
    for artifact in ("Z2", "shard-s", "s@1"):
        assert negative(world, artifact) == STATEMENT, artifact


def test_the_negative_past_a_generating_model_names_the_statement_in_the_models_history(world):
    kit.add_history(world, "s", ww.ref(world["X"], 1))
    kit.set_model(world, "summary", "s@1")
    kit.turn_on(world)
    # gen/S is made by the model s@1; its own inputs are lines of A and C.
    assert negative(world, "gen/S", "A", records=kit.SUMMARY_RECORDS) == STATEMENT
