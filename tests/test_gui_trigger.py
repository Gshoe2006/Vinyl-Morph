"""The Trigger Words field: shown with a LoRA, remembered per LoRA, sent to the
morph. Needs GTK, libadwaita, PyTorch and a display, so it is skipped in CI;
run locally with: xvfb-run -a python -m pytest tests/test_gui_trigger.py
"""
import os

import pytest

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("needs a display (try xvfb-run)", allow_module_level=True)
pytest.importorskip("gi")
pytest.importorskip("torch")

from conftest import SDXL_KEYS, write_safetensors  # noqa: E402
from test_gui_fallbacks import run_in_app  # noqa: E402


def test_trigger_words_are_kept_per_lora(monkeypatch, tmp_path):
    first = write_safetensors(tmp_path / "a.safetensors", SDXL_KEYS, {"ss_base_model_version": "sdxl_1.0"})
    second = write_safetensors(tmp_path / "b.safetensors", SDXL_KEYS, {"ss_base_model_version": "sdxl_1.0"})

    def check(win, result):
        result["hidden_without_lora"] = not win.tags_row.get_visible()
        win._apply_lora(first, announce=False)
        result["shown"] = win.tags_row.get_visible() and win.lora_trigger_entry.get_visible()
        win.lora_trigger_entry.set_text("pooltoy, inflatable")
        result["params"] = win._collect_params(seed=1).lora_trigger
        win._apply_lora(second, announce=False)
        result["second_empty"] = win.lora_trigger_entry.get_text()
        win._apply_lora(first, announce=False)
        result["first_again"] = win.lora_trigger_entry.get_text()
        result["png"] = win._settings_dict()["lora_trigger"]

    r = run_in_app(monkeypatch, tmp_path, check)
    assert r["hidden_without_lora"] and r["shown"]
    assert r["params"] == "pooltoy, inflatable"
    assert r["second_empty"] == "" and r["first_again"] == "pooltoy, inflatable"
    assert r["png"] == "pooltoy, inflatable"
