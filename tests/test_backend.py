"""Fast checks of Vinyl-Morph's logic. No models are downloaded or loaded.

Run with:  .venv/bin/python -m pytest
"""
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import backend as b  # noqa: E402


# --- Puffiness and Vinyl Strength -------------------------------------------

def test_defaults_keep_the_tuned_strength():
    # Before the split, Inflation 0.75 gave strength 0.74; the defaults must too.
    assert b.morph_strength(0.75, "natural", has_lora=False) == pytest.approx(0.74)


def test_strength_rises_with_vinyl_strength_and_is_clamped():
    values = [b.morph_strength(v / 10, "natural", False) for v in range(11)]
    assert values == sorted(values)
    assert min(values) >= 0.60 and max(values) <= 0.78


def test_lora_and_translucent_shift_strength():
    plain = b.morph_strength(0.75, "natural", False)
    assert b.morph_strength(0.75, "natural", True) < plain
    assert b.morph_strength(0.75, "translucent", False) > plain


def test_puffiness_only_changes_shape_settings():
    # Puffiness drives blur and ControlNet; it must not touch strength.
    assert b.depth_blur_radius(0.2) < b.depth_blur_radius(0.9)
    assert b.controlnet_scale(0.2) > b.controlnet_scale(0.9)
    assert 0.45 <= b.controlnet_scale(1.0) <= b.controlnet_scale(0.0) <= 0.80


def test_presets_are_in_range():
    for puffiness, vinyl in b.SUBJECT_PRESETS.values():
        assert 0.0 <= puffiness <= 1.0 and 0.0 <= vinyl <= 1.0
    assert set(b.SUBJECT_PRESET_LABELS) == set(b.SUBJECT_PRESETS)


# --- PNG metadata -----------------------------------------------------------

def test_metadata_round_trip(tmp_path):
    params = b.MorphParams(
        seed=42, subject="robin", inflation=0.25, vinyl_strength=0.8,
        tint_rgb=(1, 2, 3), valve_xy=(0.3, 0.6), manual_valve=True,
        subject_mask=Image.new("L", (4, 4), 255), preview=True,
    )
    path = tmp_path / "out.png"
    b.save_png_with_metadata(Image.new("RGB", (8, 8)), str(path), params)
    md = b.read_png_metadata(str(path))
    assert md["seed"] == 42 and md["subject"] == "robin"
    assert md["inflation"] == 0.25 and md["vinyl_strength"] == 0.8
    assert md["tint_rgb"] == [1, 2, 3] and md["valve_xy"] == [0.3, 0.6]
    assert md["version"] == b.PNG_METADATA_VERSION
    assert "subject_mask" not in md and "preview" not in md


def test_plain_and_broken_files_have_no_metadata(tmp_path):
    plain = tmp_path / "plain.png"
    Image.new("RGB", (4, 4)).save(plain)
    assert b.read_png_metadata(str(plain)) is None
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")
    assert b.read_png_metadata(str(broken)) is None
    assert b.read_png_metadata(str(tmp_path / "missing.png")) is None


def test_saving_without_params_writes_plain_png(tmp_path):
    path = tmp_path / "x.png"
    b.save_png_with_metadata(Image.new("RGB", (4, 4)), str(path), None)
    assert b.read_png_metadata(str(path)) is None


# --- Devices and memory -----------------------------------------------------

def test_device_list_starts_with_auto_and_cpu():
    keys = [k for k, _ in b.list_devices()]
    assert keys[:2] == [b.DEVICE_AUTO, b.DEVICE_CPU]


def test_missing_gpu_falls_back_to_cpu():
    assert b.resolve_device("cuda:99") == b.DEVICE_CPU
    assert b.resolve_device(b.DEVICE_CPU) == b.DEVICE_CPU


@pytest.mark.skipif(torch.cuda.is_available(), reason="CPU dtype checks")
def test_low_memory_uses_bfloat16_on_cpu():
    engine = b.InflatoEngine(device=b.DEVICE_CPU, low_memory=True)
    assert engine.dtype == torch.bfloat16 and "low memory" in engine.device_label()
    assert engine.configure(b.DEVICE_CPU, False) is True
    assert engine.dtype == torch.float32
    assert engine.configure(b.DEVICE_CPU, False) is False  # nothing changed


# --- Output size and edge softness ------------------------------------------

def _engine_with_cache():
    engine = b.InflatoEngine(device=b.DEVICE_CPU)
    alpha = Image.new("L", (64, 96), 0)
    alpha.paste(255, (16, 16, 48, 80))
    engine.set_cache(b.CachedMorphLayers(
        orig_size=(32, 48), work_img=Image.new("RGB", (64, 96), "blue"),
        morphed_studio=Image.new("RGB", (64, 96), "red"), final_alpha=alpha,
        vinyl_style="natural",
    ))
    return engine


def test_output_size_choice():
    engine = _engine_with_cache()
    assert engine.recomposite_cached("studio").size == (32, 48)
    assert engine.recomposite_cached("studio", output_size=b.OUTPUT_SIZE_GENERATION).size == (64, 96)
    # The choice is remembered for later background switches.
    assert engine.recomposite_cached("transparent").size == (64, 96)


def test_edge_softness_changes_the_edge_only():
    engine = _engine_with_cache()
    sharp = engine.recomposite_cached(
        "transparent", output_size=b.OUTPUT_SIZE_GENERATION, edge_softness=0
    ).getchannel("A")
    soft = engine.recomposite_cached("transparent", edge_softness=3).getchannel("A")
    sharp_values, soft_values = np.asarray(sharp), np.asarray(soft)
    assert set(np.unique(sharp_values)) <= {0, 255}
    assert ((soft_values > 0) & (soft_values < 255)).any()
    assert soft.getpixel((32, 48)) == 255  # the middle stays solid


def test_no_cache_means_nothing_to_recomposite():
    assert b.InflatoEngine(device=b.DEVICE_CPU).recomposite_cached("studio") is None
