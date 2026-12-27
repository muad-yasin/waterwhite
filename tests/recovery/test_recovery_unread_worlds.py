"""Small random worlds with one line of one input made unreadable: no question may answer
"does not contain" where the same world with that line readable answers otherwise."""

from __future__ import annotations

import json
import random

from waterwhite import capture, coverage, recovery, requests
from waterwhite.errors import InputNotRead
from waterwhite.store import Store

WORDS = ["one", "two", "three", "four", "five", "six"]
WORLDS = 200


def broken(rng: random.Random, text: str) -> str:
    """A line that holds ``text`` where a reader of the field "text" cannot get it."""
    return rng.choice([json.dumps({"content": text}), json.dumps({"text": [text]}),
                       '{"text": "' + text])


def build(folder, files: dict[str, list[str]]) -> dict[str, str]:
    """A and B are sources, a copy step wrote "merged" from them and a cleaning step
    wrote "release" from "merged"; both steps are recovered. The answer per source."""
    folder.mkdir()
    for name, lines in files.items():
        (folder / f"{name}.jsonl").write_text("".join(line + "\n" for line in lines))
    Store.create(folder / "evidence.db", normaliser="control-chars/1").close()
    with Store.open(folder / "evidence.db") as store:
        for name in ("A", "B"):
            capture.ingest_jsonl(store, folder / f"{name}.jsonl", source=name, member=f"{name}/r1",
                                 revision="r1", name=name, allow_no_text=True)
        for name, role in (("merged", "intermediate"), ("release", "release")):
            recovery.register_found_file(store, folder / f"{name}.jsonl", name=name, role=role,
                                         allow_no_text=True)
        for run in (
            lambda: recovery.recover_copy_step(store, "merged", ["A", "B"],
                                               step=capture.step_ref("merge", "1")),
            lambda: recovery.recover_sanitizer(store, "release", "merged",
                                               step=capture.step_ref("clean", "1")),
        ):
            try:
                run()
            except InputNotRead:
                pass  # refused: nothing linked
        return {source: coverage.answer(store, "release", requests.withdraw(store, source)).to_json()["answer"]
                for source in ("A", "B")}


def test_an_unreadable_line_never_turns_an_answer_into_does_not_contain(tmp_path):
    rng = random.Random(20261227)
    proofs = blocked = 0
    for number in range(WORLDS):
        a = [rng.choice(WORDS) for _ in range(rng.randint(1, 3))]
        b = [rng.choice(WORDS) for _ in range(rng.randint(1, 3))]
        merged = rng.sample(a + b, rng.randint(1, len(a) + len(b)))  # a step may leave lines out
        release = rng.sample(merged, rng.randint(1, len(merged)))
        files = {name: [json.dumps({"text": t}) for t in texts]
                 for name, texts in (("A", a), ("B", b), ("merged", merged), ("release", release))}
        name = rng.choice(["A", "B", "merged"])
        place = rng.randrange(len(files[name]))
        readable = build(tmp_path / f"{number}-readable", files)
        files[name][place] = broken(rng, {"A": a, "B": b, "merged": merged}[name][place])
        unreadable = build(tmp_path / f"{number}-unreadable", files)
        for source in ("A", "B"):
            proofs += readable[source] == "does not contain"
            blocked += unreadable[source] != "does not contain"
            if readable[source] != "does not contain":
                assert unreadable[source] != "does not contain", (number, name, place, files)
    assert proofs and blocked  # the worlds reach both answers
