"""The loud check counts lines without making each one; it counts what ``split_lines`` gives."""

import random

from waterwhite import ids


def test_the_count_is_the_number_of_lines_split_lines_gives(tmp_path, monkeypatch):
    path = tmp_path / "f.jsonl"
    pick = random.Random(7)
    shapes = [b"", b"\n", b"a", b"a\n", b"\n\n", b"a\nb", b"a\r\nb\r\n", b"\r"]
    shapes += [bytes(pick.choice(b"ab\n\r") for _ in range(pick.randrange(1, 30))) for _ in range(300)]
    for chunk in (1, 2, 3, 7, ids._READ_CHUNK):  # a line feed on either side of a chunk's end
        monkeypatch.setattr(ids, "_READ_CHUNK", chunk)
        for data in shapes:
            path.write_bytes(data)
            hasher = ids.ContentHasher()
            assert ids.count_lines(path, hasher) == len(list(ids.read_lines(path))), (chunk, data)
            assert hasher.hexdigest() == ids.file_digest(path)
