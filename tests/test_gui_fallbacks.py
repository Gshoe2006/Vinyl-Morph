"""The window's dialogs on older libadwaita: Preferences, About and switch rows
have fallbacks for versions without AdwPreferencesDialog/AdwAboutDialog (1.5)
or AdwSwitchRow (1.4). Needs GTK, libadwaita, PyTorch and a display, so it is
skipped in CI; run locally with:  xvfb-run -a python -m pytest tests/test_gui_fallbacks.py
"""
import os
import time

import pytest

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("needs a display (try xvfb-run)", allow_module_level=True)
gi = pytest.importorskip("gi")
pytest.importorskip("torch")
gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GLib, Gtk  # noqa: E402

import app as vm  # noqa: E402

NEW_WIDGETS = ("PreferencesDialog", "AboutDialog", "Dialog", "SwitchRow")


class OldAdw:
    """Adw as libadwaita 1.3 would look: the newer widgets are missing."""

    def __getattr__(self, name):
        if name in NEW_WIDGETS:
            raise AttributeError(name)
        return getattr(Adw, name)


def run_in_app(monkeypatch, tmp_path, check):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(vm, "CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(vm, "SETTINGS_PATH", str(tmp_path / "config" / "settings.json"))
    # Automatic would probe this machine's real GPUs, which takes seconds.
    monkeypatch.setattr(vm, "resolve_device", lambda d: "cpu" if d == "auto" else d)
    application = vm.InflatoMorphApp()
    # Its own instance, even while Vinyl-Morph is open on this desktop.
    application.set_flags(application.get_flags() | vm.Gio.ApplicationFlags.NON_UNIQUE)
    result = {}

    def go():
        try:
            check(application.props.active_window, result)
        except Exception as exc:  # reported after the main loop stops
            result["error"] = exc
        finally:
            application.quit()
        return False

    application.connect("activate", lambda *_: GLib.timeout_add(500, go))
    application.run(None)
    if "error" in result:
        raise result["error"]
    return result


def toplevel_types():
    return {type(w).__name__ for w in Gtk.Window.list_toplevels() if w.get_visible()}


def test_preferences_and_about_fall_back_to_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(vm, "Adw", OldAdw())

    def check(win, result):
        win.open_preferences()
        GLib.MainContext.default().iteration(False)
        result["after_prefs"] = toplevel_types()
        rows = win._processing_rows
        assert rows is not None
        group, (device_row, memory_row) = rows
        assert type(memory_row).__name__ == "ActionRow"  # SwitchRow fallback
        win.open_about()
        GLib.MainContext.default().iteration(False)
        result["after_about"] = toplevel_types()

    result = run_in_app(monkeypatch, tmp_path, check)
    assert "PreferencesWindow" in result["after_prefs"]
    assert "AboutWindow" in result["after_about"]


def test_switch_row_fallback_toggles_the_setting(monkeypatch, tmp_path):
    monkeypatch.setattr(vm, "Adw", OldAdw())
    # As if this machine's GPUs were checked already: the switch applies at once.
    monkeypatch.setattr(vm, "check_device", lambda d: None)
    monkeypatch.setattr(vm, "device_checked", lambda d: True)

    def check(win, result):
        win.open_preferences()
        _group, (_device_row, memory_row) = win._processing_rows
        switch = memory_row.get_activatable_widget()
        switch.set_active(True)
        result["low_memory"] = win.low_memory

    assert run_in_app(monkeypatch, tmp_path, check)["low_memory"] is True


def test_preferences_refuse_a_gpu_pytorch_cannot_run(monkeypatch, tmp_path):
    devices = [("auto", "Automatic"), ("cpu", "CPU"), ("cuda:1", "GPU 1: Radeon 610M")]
    monkeypatch.setattr(vm, "list_devices", lambda: devices)
    monkeypatch.setattr(vm, "check_device",
                        lambda d: "invalid kernel file" if d == "cuda:1" else None)
    # On a machine with real GPUs, earlier tests leave their checks cached, and
    # a cached GPU needs no background check.
    import backend
    monkeypatch.setattr(backend, "_device_problems", {})

    def check(win, result):
        win.open_preferences()
        _group, (device_row, _memory_row) = win._processing_rows
        device_row.set_selected(2)  # the GPU that fails
        result["probing"] = win.device_probing  # checked in the background
        context = GLib.MainContext.default()
        for _ in range(200):  # wait for the background check to report
            if not win.device_probing:
                break
            context.iteration(False)
            GLib.usleep(10000)
        result["choice"] = win.device_choice
        result["row"] = device_row.get_selected()
        result["status"] = win.status_label.get_label()

    result = run_in_app(monkeypatch, tmp_path, check)
    assert result["probing"] is True
    assert result["choice"] == "auto" and result["row"] == 0
    assert "can't run morphs" in result["status"] and "Radeon 610M" in result["status"]


def test_a_saved_gpu_pytorch_cannot_run_falls_back_at_startup(monkeypatch, tmp_path):
    import json
    import os

    devices = [("auto", "Automatic"), ("cpu", "CPU"), ("cuda:1", "GPU 1: Radeon 610M")]
    monkeypatch.setattr(vm, "list_devices", lambda: devices)
    monkeypatch.setattr(vm, "check_device",
                        lambda d: "invalid kernel file" if d == "cuda:1" else None)
    os.makedirs(tmp_path / "config", exist_ok=True)
    with open(tmp_path / "config" / "settings.json", "w") as f:
        json.dump({"preferences": {"device": "cuda:1"}}, f)

    def check(win, result):
        result["choice"] = win.device_choice
        result["status"] = win.status_label.get_label()

    # _apply_preferences checks the device against vm.list_devices too.
    result = run_in_app(monkeypatch, tmp_path, check)
    assert result["choice"] == "auto"
    assert result["status"].startswith("GPU 1: Radeon 610M can't run morphs")


def test_the_startup_gpu_check_runs_off_the_main_thread(monkeypatch, tmp_path):
    import threading

    calls = []
    release = threading.Event()

    def slow_check(device):
        calls.append(threading.current_thread() is threading.main_thread())
        release.wait(5)  # a slow first GPU set-up
        return None

    monkeypatch.setattr(vm, "check_device", slow_check)

    def check(win, result):
        result["probing"] = win.device_probing
        result["status"] = win.status_label.get_label()
        win._on_morph_clicked(None)
        result["morph_refused"] = win.status_label.get_label() == vm.BUSY_MESSAGE
        release.set()
        context = GLib.MainContext.default()
        for _ in range(300):
            if not win.device_probing:
                break
            context.iteration(False)
            GLib.usleep(10000)
        result["probing_after"] = win.device_probing

    result = run_in_app(monkeypatch, tmp_path, check)
    assert calls and not any(calls)  # never on the main thread
    assert result["probing"] and result["status"].startswith("Checking the graphics card")
    assert result["morph_refused"]
    assert result["probing_after"] is False


def find_row(widget, title):
    """The row titled `title` below `widget`."""
    if isinstance(widget, Adw.PreferencesRow) and widget.get_title() == title:
        return widget
    child = widget.get_first_child()
    while child is not None:
        found = find_row(child, title)
        if found is not None:
            return found
        child = child.get_next_sibling()
    return None


def test_the_photo_cut_out_choice_is_applied_and_saved(monkeypatch, tmp_path):
    import json

    def check(win, result):
        win.open_preferences()
        GLib.MainContext.default().iteration(False)
        group, _rows = win._processing_rows
        row = find_row(group, "Photo cut-out")
        result["first"] = row.get_selected()
        row.set_selected(2)  # Fast
        result["cutout"] = (win.cutout, win.engine.cutout)

    result = run_in_app(monkeypatch, tmp_path, check)
    assert result["first"] == 0 and result["cutout"] == ("fast", "fast")
    with open(tmp_path / "config" / "settings.json") as f:
        assert json.load(f)["preferences"]["cutout"] == "fast"


def test_free_memory_now_and_when_idle(monkeypatch, tmp_path):
    import json
    import time

    def check(win, result):
        freed = []
        win.engine.free_memory = lambda: freed.append(True) or True
        assert win._idle_timer is None and win.free_idle_minutes == vm.FREE_IDLE_DEFAULT
        # The menu's Free Memory, while idle: unloads, and says so.
        win.lookup_action("free-memory").activate(None)
        deadline = time.time() + 5
        while win.status_label.get_label() != vm.FREED_MESSAGE and time.time() < deadline:
            GLib.MainContext.default().iteration(False)
        result["menu"] = (len(freed), win.status_label.get_label(), win.engine_lock.locked())
        # Not while a morph holds the engine.
        assert win._enter_busy()
        assert win._idle_timer is None
        win.free_memory()
        result["busy"] = (len(freed), win.status_label.get_label())
        win._leave_busy()
        result["armed"] = win._idle_timer is not None  # the countdown starts when the work is done
        # When the countdown ends, it frees again; the choice is saved.
        win._on_idle()
        deadline = time.time() + 5
        while len(freed) < 2 and time.time() < deadline:
            GLib.MainContext.default().iteration(False)
        result["idle"] = len(freed)
        win.open_preferences()
        GLib.MainContext.default().iteration(False)
        group, _rows = win._processing_rows
        find_row(group, "Free memory when idle").set_selected(0)  # Never
        result["never"] = (win.free_idle_minutes, win._idle_timer)

    result = run_in_app(monkeypatch, tmp_path, check)
    assert result["menu"] == (1, vm.FREED_MESSAGE, False)
    assert result["busy"][0] == 1 and "in use" in result["busy"][1]
    assert result["armed"] and result["idle"] == 2
    assert result["never"] == (0, None)
    with open(tmp_path / "config" / "settings.json") as f:
        assert json.load(f)["preferences"]["free_idle_minutes"] == 0


@pytest.mark.parametrize("old", [False, True])
def test_phone_access_shares_the_engine_with_the_window(monkeypatch, tmp_path, old):
    import webui

    if old:
        monkeypatch.setattr(vm, "Adw", OldAdw())
    monkeypatch.setattr(webui, "DEFAULT_PORT", 0)  # any free port
    monkeypatch.setattr(webui, "tailnet_address", lambda: "100.101.7.42")  # as if on Tailscale

    def check(win, result):
        win.open_phone_access()
        switch, address_row, pin_row, state_row = win._phone_rows
        assert not address_row.get_visible()
        # The Android app's download code shows even with access off.
        assert win._phone_apk_qr.get_visible() and win._phone_apk_qr.get_parent() is not None
        assert webui.android_apk_url("0.7.1") == (
            "https://github.com/Gshoe2006/Vinyl-Morph/releases/download/v0.7.1/Vinyl-Morph-0.7.1.apk")
        switch.set_active(True)
        assert win.phone_server is not None
        assert address_row.get_visible() and address_row.get_subtitle().startswith("http://")
        assert pin_row.get_subtitle() == win.phone_server.pin
        win._sync_phone_rows()
        assert win._phone_away_row.get_visible()
        assert win._phone_away_row.get_subtitle() == f"http://100.101.7.42:{win.phone_server.port}"
        old_pin = win.phone_server.pin
        win.new_phone_pin()
        assert win.phone_server.pin != old_pin and pin_row.get_subtitle() == win.phone_server.pin
        assert win.phone_server.service.engine is win.engine
        # The QR code shows the address.
        assert win._phone_qr_group.get_visible()
        import cairo
        surface = cairo.ImageSurface(cairo.FORMAT_RGB24, vm.PHONE_QR_SIZE, vm.PHONE_QR_SIZE)
        win._draw_phone_qr(None, cairo.Context(surface), vm.PHONE_QR_SIZE, vm.PHONE_QR_SIZE)
        # Exactly the encoder's modules, inside a white quiet zone. (Decoding
        # the picture instead was flaky: OpenCV misreads about 1 address in 8,
        # as the port changes each run; tests/test_webui.py checks the codes
        # decode, with zbar.)
        import numpy as np
        pixels = np.frombuffer(surface.get_data(), np.uint8).reshape(
            vm.PHONE_QR_SIZE, surface.get_stride() // 4, 4)[:, :vm.PHONE_QR_SIZE, 0]
        matrix = np.array(webui.qr_matrix(win.phone_server.url()), bool)
        modules = len(matrix) + 8
        scale = vm.PHONE_QR_SIZE // modules
        x0 = (vm.PHONE_QR_SIZE - scale * modules) // 2
        centres = x0 + np.arange(modules) * scale + scale // 2
        drawn = pixels[np.ix_(centres, centres)] < 128
        expected = np.zeros((modules, modules), bool)
        expected[4:-4, 4:-4] = matrix
        assert (drawn == expected).all()
        # Phone morphs take the window's look settings.
        win.gloss_scale.set_value(0.25)
        assert win.phone_server.base_params().gloss == 0.25
        # A phone morph holds the engine: the window's jobs are refused.
        assert win.engine_lock.acquire(blocking=False)
        win._on_phone_job_changed(True)
        assert win._working and not win._enter_busy()
        assert win.status_label.get_label() == vm.PHONE_BUSY_MESSAGE
        win.engine_lock.release()
        win._on_phone_job_changed(False)
        assert not win.phone_morphing and not win._phone_has_engine  # the GPU check may still run
        # And the window's own morph holds it against the phone.
        assert win._enter_busy()
        assert not win.engine_lock.acquire(blocking=False)
        win._leave_busy()
        assert win.engine_lock.acquire(blocking=False)
        win.engine_lock.release()
        # Encrypting restarts the server on HTTPS, and is remembered.
        win._phone_https_switch.set_active(True)
        assert win.phone_server is not None and win.phone_server.url().startswith("https://")
        assert address_row.get_subtitle().startswith("https://")
        assert win._preferences_dict()["phone_https"] is True
        win._phone_https_switch.set_active(False)
        assert win.phone_server.url().startswith("http://")
        switch.set_active(False)
        assert win.phone_server is None and not address_row.get_visible()
        assert not win._phone_qr_group.get_visible()

    run_in_app(monkeypatch, tmp_path, check)


@pytest.mark.parametrize("old", [False, True])
def test_3d_model_window_opens_from_the_export_menu(monkeypatch, tmp_path, old):
    from PIL import Image, ImageDraw

    import model3d
    import viewer3d

    if old:  # libadwaita before 1.5: a window instead of an AdwDialog
        monkeypatch.setattr(viewer3d, "Adw", OldAdw())
    rgb = Image.new("RGB", (64, 64), (200, 80, 40))
    alpha = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(alpha).ellipse((8, 8, 56, 56), fill=255)
    mesh = model3d.relief_mesh(model3d.build_relief(rgb, alpha, None, max_side=32))
    opened = []
    real_viewer = viewer3d.ModelViewer

    def spy(*args, **kw):
        viewer = real_viewer(*args, **kw)
        opened.append(viewer)
        return viewer

    monkeypatch.setattr(viewer3d, "ModelViewer", spy)

    def check(win, result):
        context = GLib.MainContext.default()
        for _ in range(2000):  # the start-up engine check can outlast the 0.5 s wait
            if not win._working:
                break
            context.iteration(False)
            GLib.usleep(5000)
        win.lookup_action("export-3d").activate(None)
        result["no_result"] = win.status_label.get_label()
        win.result_image = rgb
        win.engine.toy_model = lambda status_cb=None: mesh
        win.lookup_action("export-3d").activate(None)
        context = GLib.MainContext.default()
        for _ in range(400):  # the model is built on a worker thread
            if opened and not win.is_busy:
                break
            context.iteration(False)
            GLib.usleep(5000)
        result["status"] = win.status_label.get_label()
        result["window"] = type(opened[0].window).__name__ if opened else None
        result["unlocked"] = not win.engine_lock.locked()
        if opened:
            viewer = opened[0]
            for _ in range(400):  # each format's size is measured in the background
                if len(viewer._model_bytes) == len(viewer3d.MODEL_CHOICES):
                    break
                context.iteration(False)
                GLib.usleep(5000)
            result["labels"] = [viewer.model_labels.get_string(i)
                                for i in range(viewer.model_labels.get_n_items())]
            viewer.model_dropdown.set_selected(1)  # STL
            viewer._save_model(str(tmp_path / "toy"))
            for _ in range(400):
                if not viewer._saving:
                    break
                context.iteration(False)
                GLib.usleep(5000)
            saved = tmp_path / "toy.stl"
            result["stl"] = saved.exists() and saved.read_bytes() == viewer._model_bytes[".stl"]
            viewer.window.close()

    result = run_in_app(monkeypatch, tmp_path, check)
    assert result["no_result"] == "Morph a photo first."
    assert result["window"] == ("Window" if old else "Dialog")
    assert result["status"].startswith("3D model ready")
    assert [label.split(" (")[0] for label in result["labels"]] == ["GLB", "STL", "USDZ"]
    assert all(label.endswith(("KB)", "MB)")) for label in result["labels"])
    assert result["stl"]  # the chosen format's extension, from the file already made
    assert result["unlocked"]


def test_morph_again_brings_back_an_earlier_sessions_result(monkeypatch, tmp_path):
    from PIL import Image as PILImage
    original = tmp_path / "corgi.png"
    PILImage.new("RGB", (80, 60), (200, 150, 90)).save(original)

    def check(win, result):
        # Morph Again waits for the app to be idle (its start-up GPU check)
        end = time.time() + 30
        while win._working and time.time() < end:
            GLib.MainContext.default().iteration(False)
            time.sleep(0.02)
        assert not win._working
        morphed = []
        win._on_morph_clicked = lambda _btn: morphed.append(int(win.seed_spin.get_value()))
        kept_photo = PILImage.new("RGB", (40, 30), (1, 2, 3))
        # A result kept from an earlier session: no layers, made from corgi.png
        earlier = vm.Variation(PILImage.new("RGBA", (40, 40)), None, 4321,
                               {"seed": 4321, "source_path": str(original)})
        win.history = [(earlier, kept_photo)]
        win._rebuild_history()
        win._on_history_clicked(None, 0)
        assert win.earlier_banner.get_revealed()
        win.morph_again()
        assert not win.earlier_banner.get_revealed()
        assert win.source_path == str(original) and win.source_image.size == (80, 60)
        assert not win.seed_random_check.get_active() and morphed == [4321]
        # Its photo was moved or deleted since: the copy kept with History
        original.unlink()
        win.history = [(earlier, kept_photo)]
        win._on_history_clicked(None, 0)
        win.morph_again()
        assert win.source_path is None and win.source_image.size == (40, 30)
        assert morphed == [4321, 4321]
        # Opening another photo puts the banner away
        win._on_history_clicked(None, 0)
        assert win.earlier_banner.get_revealed()
        win._set_source_image(PILImage.new("RGB", (30, 30)), "another photo")
        assert not win.earlier_banner.get_revealed()

    run_in_app(monkeypatch, tmp_path, check)
