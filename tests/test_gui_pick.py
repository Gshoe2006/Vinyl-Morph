"""Quick Preview and Variations select the most toy-like result. Needs GTK,
libadwaita, PyTorch and a display, so it is skipped in CI; run locally with:
xvfb-run -a python -m pytest tests/test_gui_pick.py
"""
import os

import pytest

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("needs a display (try xvfb-run)", allow_module_level=True)
pytest.importorskip("gi")
pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from test_gui_fallbacks import run_in_app  # noqa: E402

import app as vm  # noqa: E402


def test_drafts_select_the_most_toy_like(monkeypatch, tmp_path):
    def check(win, result):
        win._set_source_image(Image.new("RGB", (64, 64), (120, 90, 60)), "test")
        params = [win._collect_params(seed, preview=True) for seed in (10, 11, 12, 13)]
        for p in params:
            img = Image.new("RGB", (32, 32), (p.seed * 9, 40, 40))
            win._on_variation_done(vm.Variation(img, None, p.seed, preview=True), p, len(params))
        win._on_morph_complete(params, None, [0.2, 0.7, 0.9, 0.4])
        result["selected"] = win.selected_variation
        result["seed"] = int(win.seed_spin.get_value())
        result["status"] = win.status_label.get_label()
        thumb = win.var_strip.get_first_child().get_next_sibling().get_next_sibling()
        result["tooltip"] = thumb.get_tooltip_text()

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["selected"] == 2 and r["seed"] == 12
    assert "picked draft 3" in r["status"] and "most toy-like" in r["status"]
    assert r["tooltip"] == "Draft 3 (seed 12): 1st of 4 for toy look (picked)"


def test_without_scores_the_first_stays_selected(monkeypatch, tmp_path):
    def check(win, result):
        win._set_source_image(Image.new("RGB", (64, 64), (120, 90, 60)), "test")
        params = [win._collect_params(seed) for seed in (1, 2)]
        for p in params:
            win._on_variation_done(vm.Variation(Image.new("RGB", (32, 32)), None, p.seed), p, 2)
        win._on_morph_complete(params, None, None)  # scoring failed or was skipped
        result["selected"] = win.selected_variation
        result["status"] = win.status_label.get_label()

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["selected"] == 0 and r["status"].startswith("Made 2 variations. Click one")


def test_variations_fetch_the_picking_model_meanwhile_and_show_its_download(monkeypatch, tmp_path):
    import threading

    from gi.repository import GLib

    class Engine:
        download_fraction = None
        prefetches = 0

        def morph(self, src, params, status_cb=None, step_cb=None, cancel_event=None):
            step_cb(1, 2)
            return Image.new("RGB", (32, 32))

        def get_cache(self):
            return None

        def prefetch_scorer(self):
            self.prefetches += 1

        def toy_scores(self, images, status_cb=None, **_kw):
            self.download_fraction = 0.4
            status_cb("Downloading the model that picks the best result (first time only): ...")
            self.download_fraction = None
            return [0.1, 0.9]

    class Bar:
        def __init__(self):
            self.fractions = []

        def set_fraction(self, f):
            self.fractions.append(f)

    def check(win, result):
        win._set_source_image(Image.new("RGB", (64, 64), (120, 90, 60)), "test")
        engine, bar = Engine(), Bar()
        win.engine, win.progress = engine, bar
        params = [win._collect_params(seed) for seed in (1, 2)]
        win._worker_morph(win.source_image, params, threading.Event())
        context = GLib.MainContext.default()
        while context.pending():
            context.iteration(False)
        result["prefetches"] = engine.prefetches
        result["fractions"] = bar.fractions

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["prefetches"] >= 1  # started while the variations were generating
    assert 0.4 in r["fractions"]  # the bar showed the download
