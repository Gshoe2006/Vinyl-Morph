"""Puffiness/Vinyl Strength, subject types and the settings format. Pure
Python (core.py only), so these run in CI without PyTorch."""
import pytest

import core


def test_defaults_keep_the_tuned_strength():
    # Before the split, Inflation 0.75 gave strength 0.74; the defaults must too.
    assert core.morph_strength(0.75, "natural", has_lora=False) == pytest.approx(0.74)


def test_strength_rises_with_vinyl_strength_and_is_clamped():
    values = [core.morph_strength(v / 10, "natural", False) for v in range(11)]
    assert values == sorted(values)
    assert min(values) >= 0.60 and max(values) <= 0.78


def test_lora_and_translucent_shift_strength():
    plain = core.morph_strength(0.75, "natural", False)
    assert core.morph_strength(0.75, "natural", True) < plain
    assert core.morph_strength(0.75, "translucent", False) > plain


def test_puffiness_only_changes_shape_settings():
    assert core.depth_blur_radius(0.2) < core.depth_blur_radius(0.9)
    assert core.controlnet_scale(0.2) > core.controlnet_scale(0.9)
    assert 0.45 <= core.controlnet_scale(1.0) <= core.controlnet_scale(0.0) <= 0.80


def test_subject_types_are_in_range_and_labelled():
    for puffiness, vinyl in core.SUBJECT_TYPES.values():
        assert 0.0 <= puffiness <= 1.0 and 0.0 <= vinyl <= 1.0
    assert set(core.SUBJECT_TYPE_LABELS) == set(core.SUBJECT_TYPES)


def test_settings_round_trip():
    params = core.MorphParams(
        gloss=0.4, inflation=0.25, vinyl_strength=0.8, seam_prominence=0.3, lora_scale=1.1,
        vinyl_style="metallic", tint_rgb=(255, 128, 0), bg_mode="studio", steps=45, seed=42,
        subject="robin", detail_pass=True, lora_path="/x.safetensors", lora_tags=["glossy"],
    )
    back = core.settings_to_params(core.params_to_settings(params))
    for name in ("gloss", "inflation", "vinyl_strength", "seam_prominence", "lora_scale",
                 "vinyl_style", "tint_rgb", "bg_mode", "steps", "seed", "subject",
                 "detail_pass", "lora_path", "lora_tags"):
        assert getattr(back, name) == getattr(params, name), name


def test_settings_use_the_apps_keys():
    # The app's _settings_dict writes these keys into presets and result PNGs.
    settings = core.params_to_settings(core.MorphParams())
    for key in ("gloss", "inflation", "vinyl_strength", "seam", "tint", "quality", "bg_mode"):
        assert key in settings
    assert settings["quality"] == "balanced"  # 30 steps


def test_bad_settings_keep_the_base_values():
    base = core.MorphParams(gloss=0.5, steps=15)
    params = core.settings_to_params({"gloss": "shiny", "quality": "ultra", "seed": 7}, base)
    assert params.gloss == 0.5 and params.steps == 15 and params.seed == 7


def test_older_settings_without_vinyl_strength_keep_the_default():
    params = core.settings_to_params({"inflation": 0.3})
    assert params.inflation == 0.3 and params.vinyl_strength == 0.75
