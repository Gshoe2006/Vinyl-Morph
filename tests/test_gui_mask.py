"""Painting the mask with the keyboard. Needs GTK, libadwaita, PyTorch and a
display, so it is skipped in CI; run locally with:
    xvfb-run -a python -m pytest tests/test_gui_mask.py
"""
import os

import time

import pytest

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("needs a display (try xvfb-run)", allow_module_level=True)
gi = pytest.importorskip("gi")
pytest.importorskip("torch")
gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Gdk, GLib  # noqa: E402
from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402

import app as vm  # noqa: E402


def test_keyboard_painting(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(vm, "SETTINGS_PATH", str(tmp_path / "config" / "settings.json"))
    # Automatic would probe this machine's real GPUs, which takes seconds and
    # locks the brush meanwhile (as on a computer with a graphics card).
    monkeypatch.setattr(vm, "resolve_device", lambda d: "cpu" if d == "auto" else d)
    photo = tmp_path / "photo.png"
    Image.new("RGB", (200, 300), (90, 120, 150)).save(photo)
    application = vm.InflatoMorphApp()
    # Its own instance, even while Vinyl-Morph is open on this desktop.
    application.set_flags(application.get_flags() | vm.Gio.ApplicationFlags.NON_UNIQUE)
    result = {}

    def check():
        try:
            win = application.props.active_window
            win._load_source_photo(str(photo))
            # The photo's cut-out runs in the background and locks the brush
            # until it's done (seconds where the cut-out models are installed)
            end = time.time() + 60
            while win._working and time.time() < end:
                GLib.MainContext.default().iteration(False)
                time.sleep(0.02)
            result["idle"] = not win._working
            canvas = win.input_canvas
            canvas.set_mask(Image.new("L", (200, 300), 0))
            win.auto_mask = canvas.mask.copy()
            win.mask_btn.set_active(True)
            canvas.queue_draw()
            GLib.MainContext.default().iteration(False)
            press = lambda key, state=Gdk.ModifierType(0): canvas._on_key_pressed(None, key, 0, state)
            result["focusable"] = canvas.get_focusable()
            start = canvas._key_brush
            press(Gdk.KEY_Right)
            press(Gdk.KEY_Down, Gdk.ModifierType.SHIFT_MASK)
            result["moved"] = (canvas._key_brush[0] > start[0], canvas._key_brush[1] - start[1])
            press(Gdk.KEY_space)
            result["painted"] = int(np.asarray(canvas.mask).max())
            result["edited"] = win.mask_edited
            size = canvas.brush_size
            press(Gdk.KEY_plus)
            result["bigger"] = canvas.brush_size > size
            result["slider"] = abs(win.brush_scale.get_value() - canvas.brush_size) < 1e-9
            canvas.set_mask(Image.new("L", (200, 300), 0))
            result["ctrl_enter_passed"] = press(Gdk.KEY_Return, Gdk.ModifierType.CONTROL_MASK) is False
            result["ctrl_enter_no_paint"] = int(np.asarray(canvas.mask).max())
            canvas.paint_locked = True
            press(Gdk.KEY_Return)
            result["locked"] = int(np.asarray(canvas.mask).max())
            locked_size = canvas.brush_size
            press(Gdk.KEY_plus)
            result["size_locked"] = canvas.brush_size == locked_size
            win.mask_btn.set_active(False)
            result["ignored_off"] = press(Gdk.KEY_space) is False
        except Exception as exc:
            result["error"] = exc
        finally:
            application.quit()
        return False

    application.connect("activate", lambda *_: GLib.timeout_add(500, check))
    application.run(None)
    if "error" in result:
        raise result["error"]
    assert result["idle"]
    assert result["focusable"]
    assert result["moved"][0] and result["moved"][1] == pytest.approx(0.08)
    assert result["painted"] == 255 and result["edited"]
    assert result["bigger"] and result["slider"]
    assert result["ctrl_enter_passed"] and result["ctrl_enter_no_paint"] == 0  # Ctrl+Enter morphs
    assert result["locked"] == 0  # no painting while a morph runs
    assert result["size_locked"]  # nor brush resizing
    assert result["ignored_off"]  # keys pass through when Edit Mask is off
