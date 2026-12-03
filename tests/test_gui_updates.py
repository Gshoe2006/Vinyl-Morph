"""The update banner, menu check and dialog. Needs GTK, libadwaita, PyTorch and
a display, so it is skipped in CI; run locally with:
xvfb-run -a python -m pytest tests/test_gui_updates.py
"""
import os

import pytest

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("needs a display (try xvfb-run)", allow_module_level=True)
pytest.importorskip("gi")
pytest.importorskip("torch")

from test_gui_fallbacks import run_in_app  # noqa: E402

import app as vm  # noqa: E402
import updater  # noqa: E402

NEWER = updater.Release(
    version="9.0.0", notes="## Highlights\n- Everything", page_url="https://example.invalid/r",
    assets={"Vinyl-Morph-9.0.0-x86_64.AppImage": "https://example.invalid/a",
            "vinyl-morph_9.0.0_all.deb": "https://example.invalid/d"},
)


def test_a_newer_release_shows_the_banner_and_offers_the_right_update(monkeypatch, tmp_path):
    monkeypatch.setattr(updater, "install_kind", lambda *a, **k: updater.KIND_APPIMAGE)
    shown = {}
    monkeypatch.setattr(vm, "present_choice",
                        lambda parent, heading, body, responses, cb: shown.update(
                            heading=heading, body=body, ids=[r[0] for r in responses]))

    def check(win, result):
        before = win.status_label.get_label()
        win._on_update_checked(NEWER, None, manual=False)
        result["revealed"] = win.update_banner.get_revealed()
        result["title"] = win.update_banner.get_title()
        result["status_kept"] = win.status_label.get_label() == before  # automatic: no noise
        result["checked"] = win.last_update_check > 0
        win.open_update_dialog()

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["revealed"] and r["title"] == "Vinyl-Morph 9.0.0 is available"
    assert r["status_kept"] and r["checked"]
    assert shown["heading"] == "Update to Vinyl-Morph 9.0.0"
    assert "replace this one" in shown["body"] and "Everything" in shown["body"]
    assert shown["ids"] == ["later", "notes", "install"]


def test_manual_checks_report_up_to_date_and_failures(monkeypatch, tmp_path):
    def check(win, result):
        same = updater.Release(version=vm.__version__, notes="", page_url="")
        win._on_update_checked(same, None, manual=True)
        result["latest"] = win.status_label.get_label()
        result["banner"] = win.update_banner.get_revealed()
        win._on_update_checked(None, "no connection to GitHub", manual=True)
        result["failed"] = win.status_label.get_label()
        before = win.status_label.get_label()
        win._on_update_checked(None, "no connection to GitHub", manual=False)
        result["quiet"] = win.status_label.get_label() == before

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["latest"] == f"Vinyl-Morph {vm.__version__} is the latest version." and not r["banner"]
    assert r["failed"] == "Couldn't check for updates: no connection to GitHub."
    assert r["quiet"]  # an automatic check that fails says nothing


def test_the_daily_check_respects_the_preference_and_interval(monkeypatch, tmp_path):
    calls = []

    def check(win, result):
        monkeypatch.setattr(win, "check_for_updates", lambda manual: calls.append(manual))
        win.check_updates, win.last_update_check = False, 0.0
        win._maybe_check_for_updates()
        win.check_updates = True
        win.last_update_check = vm.time.time()  # checked a moment ago
        win._maybe_check_for_updates()
        win.last_update_check = 0.0
        win._maybe_check_for_updates()
        result["prefs"] = win._preferences_dict()

    r = run_in_app(monkeypatch, tmp_path, check)
    assert calls == [False]  # only the last call was due, and it's automatic
    assert r["prefs"]["check_updates"] is True


def test_the_banner_comes_back_after_a_restart(monkeypatch, tmp_path):
    def first(win, result):
        win._on_update_checked(NEWER, None, manual=False)  # saves the release with the settings
        win._save_settings()

    def second(win, result):
        result["revealed"] = win.update_banner.get_revealed()
        result["version"] = win.available_release.version if win.available_release else None

    (tmp_path / "config").mkdir()  # where run_in_app points the settings file
    run_in_app(monkeypatch, tmp_path, first)
    r = run_in_app(monkeypatch, tmp_path, second)
    assert r["version"] == "9.0.0", r
    assert r["revealed"]


def test_a_missing_appimage_path_is_reported_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.delenv("APPIMAGE", raising=False)

    def check(win, result):
        asset = ("Vinyl-Morph-9.0.0-x86_64.AppImage", "https://example.invalid/a")
        win._start_update_download(updater.KIND_APPIMAGE, NEWER, asset)
        result["status"] = win.status_label.get_label()
        result["busy"] = win._downloading_update

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["status"] == "Couldn't find this AppImage's file to update it." and not r["busy"]
