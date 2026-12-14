import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from results_store import ResultStore, data_dir  # noqa: E402


def test_keeps_results_oldest_first_with_their_files(tmp_path):
    store = ResultStore(str(tmp_path / "history"), keep=5)
    first = store.add(b"png-1", {"seed": 1}, {"-photo.jpg": b"photo-1"})
    second = store.add(b"png-2", {"seed": 2})
    entries = store.entries()
    assert [e["stem"] for e in entries] == [first, second]
    assert [e["meta"]["seed"] for e in entries] == [1, 2]
    assert open(entries[0]["png"], "rb").read() == b"png-1"
    assert open(entries[0]["files"]["-photo.jpg"], "rb").read() == b"photo-1"
    assert entries[1]["files"] == {}


def test_keeps_only_the_newest(tmp_path):
    store = ResultStore(str(tmp_path), keep=3)
    for i in range(6):
        store.add(f"png-{i}".encode(), {"seed": i}, {"-thumb.jpg": b"t"})
    assert [e["meta"]["seed"] for e in store.entries()] == [3, 4, 5]
    assert len(os.listdir(tmp_path)) == 9  # png, json and thumbnail of each


def test_a_result_without_its_settings_is_skipped(tmp_path):
    # The settings are written last: without them it never finished saving.
    store = ResultStore(str(tmp_path), keep=5)
    stem = store.add(b"png", {"seed": 7})
    (tmp_path / "0000000000001-aaaaaa.png").write_bytes(b"half-written")
    (tmp_path / "0000000000002-bbbbbb.json").write_text("not json")
    (tmp_path / "0000000000003-cccccc.json").write_text(json.dumps({"seed": 9}))  # no png
    assert [e["stem"] for e in store.entries()] == [stem]


def test_an_unwritable_folder_keeps_nothing(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    store = ResultStore(str(blocker / "history"), keep=5)
    assert store.add(b"png", {"seed": 1}) is None
    assert store.entries() == []


def test_the_data_folder_follows_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert data_dir() == os.path.join(str(tmp_path), "vinyl-morph")
