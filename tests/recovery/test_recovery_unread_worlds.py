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


def test_a_statement_about_one_line_silences_no_other_unread_line(tmp_path):
    """Two lines of the inputs of the first step cannot be read; one of them is stated to
    hold no record. The other still blocks: the answer is the one without any statement."""
    rng = random.Random(20261228)
    for number in range(WORLDS // 2):
        a = [rng.choice(WORDS) for _ in range(rng.randint(1, 3))]
        b = [rng.choice(WORDS) for _ in range(rng.randint(2, 3))]
        folder = tmp_path / str(number)
        folder.mkdir()
        files = {"A": [json.dumps({"text": t}) for t in a], "B": [json.dumps({"text": t}) for t in b]}
        places = [(name, n) for name in files for n in range(len(files[name]))]
        stated, other = rng.sample(places, 2)
        for name, place in (stated, other):
            files[name][place] = broken(rng, {"A": a, "B": b}[name][place])
        release = rng.sample(a + b, rng.randint(1, len(a) + len(b)))
        files["release"] = [json.dumps({"text": t}) for t in release]
        for name, lines in files.items():
            (folder / f"{name}.jsonl").write_text("".join(line + "\n" for line in lines))
        Store.create(folder / "evidence.db", normaliser="control-chars/1").close()
        with Store.open(folder / "evidence.db") as store:
            for name in ("A", "B"):
                capture.ingest_jsonl(store, folder / f"{name}.jsonl", source=name,
                                     member=f"{name}/r1", revision="r1", name=name, allow_no_text=True)
            recovery.register_found_file(store, folder / "release.jsonl", name="release", role="release")
            try:
                result = recovery.recover_copy_step(
                    store, "release", ["A", "B"], step=capture.step_ref("merge", "1"),
                    holds_no_record={stated[0]: [stated[1] + 1]})
            except InputNotRead:
                result = None
            assert result is None or (result.unread_input_lines, result.recovered,
                                      result.candidates) == (1, 0, 0), (number, files)
            assert store.statements() == []
            for source in ("A", "B"):
                asked = coverage.answer(store, "release", requests.withdraw(store, source))
                assert asked.to_json()["answer"] != "does not contain", (number, source, files)
