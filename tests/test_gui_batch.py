"""Batch Folder with several Variations saves the most toy-like result of each
photo. Needs GTK, libadwaita, PyTorch and a display, so it is skipped in CI;
run locally with: xvfb-run -a python -m pytest tests/test_gui_batch.py
"""
import os
import threading

import pytest

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("needs a display (try xvfb-run)", allow_module_level=True)
pytest.importorskip("gi")
pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from test_gui_fallbacks import run_in_app  # noqa: E402


class FakeEngine:
    def __init__(self, scores):
        self.scores, self.seeds, self.cache = scores, [], None

    def morph(self, photo, params, **kw):
        self.seeds.append(params.seed)
        self.cache = f"cache {params.seed}"
        return Image.new("RGB", (16, 16), (params.seed % 256, 0, 0))

    def get_cache(self):
        return self.cache

    def set_cache(self, cache):
        self.cache = cache

    def toy_scores(self, images, source=None, keep_hair=False, check_colours=False, **_kw):
        if self.scores is None:
            raise RuntimeError("no CLIP")
        return self.scores


@pytest.mark.parametrize("scores,kept", [([0.1, 0.8, 0.3, 0.2], 21), (None, 20)])
def test_batch_saves_the_most_toy_like(monkeypatch, tmp_path, scores, kept):
    photos = tmp_path / "in"
    photos.mkdir()
    Image.new("RGB", (16, 16)).save(photos / "cat.png")
    out = tmp_path / "out"

    def check(win, result):
        win.engine = FakeEngine(scores)
        win._batch_upscale = False
        win._batch_settings = win._settings_dict()
        win._batch_variations = 4
        params = win._collect_params(20)
        win._worker_batch([str(photos / "cat.png")], str(out), params, False, threading.Event())
        result["seeds"] = win.engine.seeds
        result["cache"] = win.engine.cache

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["seeds"] == [20, 21, 22, 23]
    assert r["cache"] == f"cache {kept}"  # the kept result's layers, for export and history
    assert Image.open(out / "cat_pooltoy.png").getpixel((0, 0))[0] == kept
