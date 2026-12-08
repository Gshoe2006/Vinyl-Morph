"""Tests for core.py: LoRA/checkpoint inspection and prompt building.

core.py imports only the standard library, so these run without a GPU,
PyTorch or diffusers (and in CI).
"""
import itertools
import json

import pytest

import core
from conftest import SD15_KEYS, SDXL_KEYS, write_safetensors

BODY_TAGS = ["big breasts", "huge ass", "nipples", "spherical bulge"]


# --------------------------------------------------------------- headers

def test_read_header_returns_metadata_and_names(make_lora):
    path = make_lora(["a", "b"], {"ss_base_model_version": "sdxl_1.0"})
    metadata, names = core.read_safetensors_header(path)
    assert metadata == {"ss_base_model_version": "sdxl_1.0"}
    assert names == ["a", "b"]


def test_read_header_rejects_non_safetensors(tmp_path):
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"not a safetensors file at all")
    with pytest.raises(Exception):
        core.read_safetensors_header(str(bad))


# ------------------------------------------------------- LoRA family

@pytest.mark.parametrize("metadata", [
    {"ss_base_model_version": "sd_v1"},
    {"modelspec.architecture": "stable-diffusion-v1/lora"},
])
def test_sd15_lora_detected_from_metadata(make_lora, metadata):
    assert core.inspect_lora(make_lora(SD15_KEYS, metadata)).family == core.FAMILY_SD15


def test_sd15_lora_detected_from_tensor_names_without_metadata(make_lora):
    assert core.inspect_lora(make_lora(SD15_KEYS)).family == core.FAMILY_SD15


def test_sdxl_lora_detected(make_lora):
    info = core.inspect_lora(make_lora(SDXL_KEYS, {"ss_base_model_version": "sdxl_1.0"}))
    assert info.family == core.FAMILY_SDXL and info.problem is None


@pytest.mark.parametrize("metadata,keys,name", [
    ({"ss_base_model_version": "sd_v2"}, SD15_KEYS, "Stable Diffusion 2"),
    ({"modelspec.architecture": "flux-1-dev/lora"}, ["x"], "Flux"),
    ({}, ["lora_unet_double_blocks_0_img_attn_proj.lora_down.weight"], "Flux"),
    # An Anima LoRA (diffusion transformer), by its metadata and by its layers alone.
    ({"ss_base_model_version": "anima", "modelspec.architecture": "anima/lora"},
     ["diffusion_model.blocks.0.adaln_modulation_mlp.1.lora_A.weight"], "diffusion transformer"),
    ({}, ["diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight",
          "diffusion_model.blocks.1.mlp.layer1.lora_B.weight"], "diffusion transformer"),
    ({"ss_base_model_version": "mystery_v9"}, SDXL_KEYS, '"mystery_v9"'),
    ({"ss_base_model_version": "sd3"}, ["x"], "Stable Diffusion 3"),
])
def test_unsupported_families_are_refused_by_name(make_lora, metadata, keys, name):
    info = core.inspect_lora(make_lora(keys, metadata))
    assert info.family is None
    assert name in info.problem
    assert core.check_lora_compatibility(make_lora(keys, metadata)) == info.problem


def test_unreadable_lora_is_refused(tmp_path):
    bad = tmp_path / "x.safetensors"
    bad.write_text("nope")
    assert core.inspect_lora(str(bad)).problem == "Not a readable .safetensors LoRA file."


# ------------------------------------------------------------- LoRA tags

def _tag_frequency(tags):
    return json.dumps({"dataset": {t: 5 for t in tags}})


def test_trigger_read_from_training_comment(make_lora):
    info = core.inspect_lora(make_lora(SD15_KEYS, {
        "ss_base_model_version": "sd_v1", "ss_training_comment": "trigger: plinflatable",
        "ss_tag_frequency": _tag_frequency(["plinflatable", "glossy"]),
    }))
    assert info.trigger == ["plinflatable"]
    assert info.tags[0] == "plinflatable"


def test_trigger_read_from_modelspec(make_lora):
    info = core.inspect_lora(make_lora(SDXL_KEYS, {"modelspec.trigger_phrase": "toyA, toyB"}))
    assert info.trigger == ["toyA", "toyB"]


def test_only_safe_tags_are_offered(make_lora):
    trained = ["glossy", "matte", "valve on belly", "beach", "side view"] + BODY_TAGS
    info = core.inspect_lora(make_lora(SD15_KEYS, {
        "ss_base_model_version": "sd_v1", "ss_tag_frequency": _tag_frequency(trained),
    }))
    assert {"glossy", "matte", "valve on belly"} <= set(info.available)
    for tag in BODY_TAGS + ["beach", "side view"]:
        assert tag not in info.available
        assert tag not in info.tags
    assert set(info.available) <= set(core.SAFE_TOGGLE_TAGS) | set(core.LORA_MATERIAL_TAGS)


def test_lora_without_tags_gets_pooltoy_defaults(make_lora):
    # Pool Toys v2 records a tag frequency holding one empty tag.
    info = core.inspect_lora(make_lora(SDXL_KEYS, {"ss_tag_frequency": _tag_frequency([""])}))
    assert info.tags == core.DEFAULT_LORA_TAGS
    assert info.available == core.DEFAULT_LORA_AVAILABLE


# ------------------------------------------------------------ checkpoints

def test_checkpoint_check_spots_loras_sdxl_and_accepts_sd15(tmp_path):
    lora = write_safetensors(tmp_path / "l.safetensors", SD15_KEYS)
    sdxl = write_safetensors(tmp_path / "x.safetensors", ["conditioner.embedders.1.model.ln_final.weight"])
    sd15 = write_safetensors(tmp_path / "s.safetensors",
                             ["cond_stage_model.transformer.text_model.final_layer_norm.weight"])
    other = write_safetensors(tmp_path / "o.safetensors", ["model.diffusion_model.out.0.weight"])
    assert "LoRA" in core.check_sd15_checkpoint(lora)
    assert "SDXL" in core.check_sd15_checkpoint(sdxl)
    assert core.check_sd15_checkpoint(sd15) is None
    assert core.check_sd15_checkpoint(other) is not None


# ----------------------------------------------------------------- prompts

STYLES = ["natural", "tinted", "translucent", "glitter", "metallic", "beachball"]


def test_sd15_has_a_single_prompt():
    prompt, prompt_2, _neg = core.build_prompts(core.MorphParams(), core.FAMILY_SD15, ["plinflatable"])
    assert prompt_2 is None
    assert prompt.startswith("plinflatable, ")


def test_sdxl_splits_across_two_encoders():
    prompt, prompt_2, _neg = core.build_prompts(core.MorphParams(), core.FAMILY_SDXL, None)
    assert prompt_2 and "valve" in prompt_2


def test_body_tags_always_in_negative_prompt():
    for style in STYLES:
        _p, _p2, neg = core.build_prompts(core.MorphParams(vinyl_style=style), core.FAMILY_SDXL, None)
        for tag in ("nipples", "breasts", "bulge", "crotch"):
            assert tag in neg


def test_metallic_and_faceless_lift_their_negatives():
    _p, _p2, neg = core.build_prompts(core.MorphParams(vinyl_style="metallic"), core.FAMILY_SDXL, None)
    assert "metallic" not in neg
    _p, _p2, neg = core.build_prompts(core.MorphParams(), core.FAMILY_SDXL, ["faceless"])
    assert "faceless" not in neg


def test_subject_is_used():
    prompt, _p2, _neg = core.build_prompts(core.MorphParams(subject="tabby cat"), core.FAMILY_SD15, None)
    assert "tabby cat" in prompt


def test_fit_prompts_drops_trailing_tags_but_keeps_trigger():
    words = lambda text: len(text.split())  # a stand-in tokenizer
    tags = ["trigger"] + [f"tag{i}" for i in range(80)]
    prompt, _p2, _neg = core.fit_prompts(core.MorphParams(), core.FAMILY_SD15, tags, keep=1,
                                         count_tokens=words)
    assert prompt.startswith("trigger, ")
    assert words(prompt) <= core.CLIP_MAX_TOKENS
    assert "tag79" not in prompt


def test_every_prompt_fits_in_77_clip_tokens(clip_token_count):
    every_safe_tag = ["plinflatable"] + core.SAFE_TOGGLE_TAGS
    for family, style, gloss, inflation, seam, subject, valve in itertools.product(
        [core.FAMILY_SDXL, core.FAMILY_SD15], STYLES, [0.2, 0.9], [0.2, 0.5, 0.9],
        [0.2, 0.9], ["", "fluffy white golden retriever puppy", "young woman"],
        [("classic", False), ("tube", True), ("none", False)],
    ):
        params = core.MorphParams(vinyl_style=style, gloss=gloss, inflation=inflation,
                                  seam_prominence=seam, subject=subject, tint_rgb=(255, 95, 195),
                                  valve_style=valve[0], extra_valve=valve[1])
        prompt, prompt_2, neg = core.fit_prompts(params, family, every_safe_tag, keep=1,
                                                 count_tokens=clip_token_count)
        assert clip_token_count(prompt) <= core.CLIP_MAX_TOKENS, prompt
        assert clip_token_count(neg) <= core.CLIP_MAX_TOKENS
        if prompt_2 is not None:
            assert clip_token_count(prompt_2) <= core.CLIP_MAX_TOKENS


def test_edge_guide_stays_gentle_enough_for_the_valve():
    # Tuned on GPU: 0.6 or a full-length guide erased the valve and the vinyl look.
    assert core.EDGE_CONTROLNET.startswith("diffusers/controlnet-canny-sdxl")
    assert 0.2 <= core.EDGE_CONTROLNET_SCALE <= 0.5
    assert 0.3 <= core.EDGE_GUIDANCE_END < 1.0


def test_shape_guide_maps_to_the_tuned_edge_scale():
    assert core.edge_scale(core.MorphParams().shape_guide) == pytest.approx(0.4)
    assert core.edge_scale(0.0) == 0.0
    assert core.edge_scale(5.0) == core.EDGE_SCALE_MAX  # clamped


@pytest.mark.parametrize("style", list(core.VALVE_STYLES))
@pytest.mark.parametrize("two", [False, True])
def test_valve_designs_reach_every_prompt(style, two):
    p = core.MorphParams(valve_style=style, extra_valve=two, subject="corgi")
    _label, one, both, detail_one, detail_both = core.VALVE_STYLES[style]
    words = both if two else one
    prompt, prompt_2, negative = core.build_prompts(p, core.FAMILY_SDXL)
    assert words in prompt and (detail_both if two else detail_one) in prompt_2
    sd15, _none, _neg = core.build_prompts(p, core.FAMILY_SD15)
    assert words in sd15
    # "No valve" can't be said positively: the valve words go into the negative prompt.
    assert ("air valve" in negative) == (style == "none")
    if style == "none":
        assert "valve" not in prompt and "valve" not in prompt_2


def test_new_settings_round_trip():
    p = core.MorphParams(shape_guide=0.8, valve_style="boston", extra_valve=True)
    back = core.settings_to_params(core.params_to_settings(p))
    assert (back.shape_guide, back.valve_style, back.extra_valve) == (0.8, "boston", True)
    # An unknown design from a newer or edited file keeps the current one.
    assert core.settings_to_params({"valve_style": "rocket"}).valve_style == "classic"


def test_turbo_quality_round_trips_and_is_its_own_choice():
    turbo = core.settings_to_params({"quality": "turbo"})
    assert turbo.turbo and turbo.steps == core.TURBO_STEPS
    assert core.params_to_settings(turbo)["quality"] == "turbo"
    fast = core.settings_to_params({"quality": "fast"}, base=turbo)
    assert not fast.turbo and fast.steps == core.QUALITY_STEPS["fast"]
    # A plain 8-step render (CLI --steps 8) is not Turbo: it saves as the nearest quality.
    assert core.params_to_settings(core.MorphParams(steps=8))["quality"] == "fast"


def test_studio_images_come_from_every_cache_or_none():
    from types import SimpleNamespace
    caches = [SimpleNamespace(morphed_studio="a"), SimpleNamespace(morphed_studio="b")]
    assert core.studio_images(caches) == ["a", "b"]
    assert core.studio_images(caches + [None]) is None
    assert core.studio_images([]) is None


def test_best_index_picks_the_highest_and_the_first_on_a_tie():
    assert core.best_index([0.2, 0.9, 0.4]) == 1
    assert core.best_index([0.5, 0.5]) == 0
    assert core.best_index([0.1]) == 0


@pytest.mark.parametrize("subject,subject_type,expected", [
    ("", "person", True), ("young woman", "custom", True), ("two kids", "custom", True),
    ("corgi puppy", "custom", False), ("manatee", "custom", False), ("robin", "small_animal", False),
])
def test_people_get_the_doll_wording(subject, subject_type, expected):
    p = core.MorphParams(subject=subject, subject_type=subject_type)
    assert core.is_person(p) is expected
    prompt, prompt_2, negative = core.build_prompts(p, core.FAMILY_SDXL)
    assert (core.PERSON_FACE in prompt) is expected
    assert (core.PERSON_BODY in prompt_2) is expected
    assert ("realistic skin" in negative) is expected
    assert ("fur" in negative) is not expected  # real fur, or the pet's fur texture
    sd15, _none, _neg = core.build_prompts(p, core.FAMILY_SD15)
    assert (core.PERSON_FACE in sd15) is expected


@pytest.mark.parametrize("subject,subject_type,expected", [
    ("", "pet", True), ("tuxedo cat", "custom", True), ("corgi puppy", "", True),
    ("two dogs", "custom", True), ("robin", "small_animal", False), ("goldfish", "custom", False),
    ("woman with her dog", "custom", False), ("", "person", False),  # people get the doll wording
])
def test_furry_pets_get_the_vinyl_animal_wording(subject, subject_type, expected):
    p = core.MorphParams(subject=subject, subject_type=subject_type)
    assert core.is_furry_pet(p) is expected
    prompt, prompt_2, negative = core.build_prompts(p, core.FAMILY_SDXL)
    assert (core.PET_FACE in prompt) is expected
    assert (core.PET_BODY in prompt_2) is expected
    assert ("fur texture" in negative) is expected
    sd15, _none, sd15_negative = core.build_prompts(p, core.FAMILY_SD15)
    assert (core.PET_FACE in sd15) is expected and ("whiskers" in sd15_negative) is expected


def test_people_may_repaint_more_of_the_photo_than_animals():
    person = core.MorphParams(subject_type="person")
    infl, vinyl = core.SUBJECT_TYPES["person"]
    assert core.morph_strength(vinyl, "natural", False, person=True) == pytest.approx(0.848)
    assert core.morph_strength(1.0, "natural", False, person=True) == 0.85  # capped
    assert core.morph_strength(1.0, "natural", False) == 0.78  # animals keep the old cap
    assert core.is_person(person)


def test_typed_trigger_words_are_cleaned():
    assert core.parse_trigger_words(" pooltoy,  inflatable  toy ,,Pooltoy ") == ["pooltoy", "inflatable toy"]
    assert core.parse_trigger_words("") == []


def test_typed_trigger_words_lead_the_prompt_and_survive_fitting():
    p = core.MorphParams(subject="corgi", lora_trigger="pooltoy, inflatable")
    words = core.parse_trigger_words(p.lora_trigger)
    many = [f"tag{i}" for i in range(40)]  # far more than 77 tokens' worth
    prompt, _p2, _neg = core.fit_prompts(
        p, core.FAMILY_SDXL, words + many, keep=len(words),
        count_tokens=lambda text: len(text.split()),  # a rough stand-in for CLIP's tokenizer
    )
    assert prompt.startswith("pooltoy, inflatable, ")
    settings = core.params_to_settings(p)
    assert core.settings_to_params(settings).lora_trigger == "pooltoy, inflatable"


@pytest.mark.parametrize("style,subject_type,expected", [
    ("natural", "person", True), ("tinted", "person", True),
    ("glitter", "person", False), ("beachball", "person", False),  # meant to sparkle or stripe
    ("natural", "pet", False),
])
def test_people_avoid_rainbow_confetti(style, subject_type, expected):
    p = core.MorphParams(vinyl_style=style, subject_type=subject_type, subject="corgi")
    _a, _b, negative = core.build_prompts(p, core.FAMILY_SDXL)
    assert ("rainbow speckles" in negative) is expected
