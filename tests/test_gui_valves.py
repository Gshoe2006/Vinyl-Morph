"""Valve design, second valve and Shape Guide controls in the window. Needs GTK,
libadwaita, PyTorch and a display, so it is skipped in CI; run locally with:
xvfb-run -a python -m pytest tests/test_gui_valves.py
"""
import os

import pytest

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("needs a display (try xvfb-run)", allow_module_level=True)
pytest.importorskip("gi")
pytest.importorskip("torch")

from test_gui_fallbacks import run_in_app  # noqa: E402

import app as vm  # noqa: E402


def test_second_valve_is_placed_by_clicking_near_it(monkeypatch, tmp_path):
    def check(win, result):
        canvas = win.input_canvas
        canvas._img_rect = (0.0, 0.0, 200.0, 200.0)
        canvas.surface = object()  # a photo is loaded
        win.valve_switch.set_active(True)
        win.extra_valve_switch.set_active(True)
        result["status"] = win.status_label.get_label()
        canvas._on_click(None, 1, 60.0, 80.0)    # nearer the second (0.32, 0.36)
        canvas._on_click(None, 1, 150.0, 160.0)  # nearer the first (0.72, 0.75)
        result["first"], result["second"] = canvas.valve_xy, canvas.valve2_xy
        win.valve_style_dropdown.set_selected(vm.VALVE_STYLE_KEYS.index("none"))
        result["sensitive"] = (win.extra_valve_box.get_sensitive(), win.manual_valve_box.get_sensitive())
        result["markers"] = canvas.manual_mode
        win.valve_style_dropdown.set_selected(vm.VALVE_STYLE_KEYS.index("stem"))
        win.shape_guide_scale.set_value(0.8)
        result["params"] = win._collect_params(seed=1)
        result["settings"] = win._settings_dict()

    r = run_in_app(monkeypatch, tmp_path, check)
    assert "nearer one" in r["status"]
    assert r["second"] == (0.3, 0.4) and r["first"] == (0.75, 0.8)
    assert r["sensitive"] == (False, False) and r["markers"] is False  # no valve to place
    p = r["params"]
    assert (p.valve_style, p.extra_valve, p.manual_valve) == ("stem", True, True)
    assert p.valve2_xy == (0.3, 0.4) and p.shape_guide == pytest.approx(0.8)
    assert r["settings"]["valve_style"] == "stem" and r["settings"]["extra_valve"] is True


def test_valve_settings_are_restored(monkeypatch, tmp_path):
    def check(win, result):
        before = win.status_label.get_label()
        win._apply_settings({"valve_style": "boston", "extra_valve": True, "shape_guide": 0.25})
        result["status_kept"] = win.status_label.get_label() == before
        win.extra_valve_switch.set_active(False)
        result["off_message"] = win.status_label.get_label()
        win.extra_valve_switch.set_active(True)
        result["values"] = (vm.VALVE_STYLE_KEYS[win.valve_style_dropdown.get_selected()],
                            win.extra_valve_switch.get_active(), win.shape_guide_scale.get_value())

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["values"] == ("boston", True, pytest.approx(0.25))
    assert r["status_kept"]  # restoring settings doesn't replace the status message
    assert r["off_message"] == "The air valve will be placed automatically."
