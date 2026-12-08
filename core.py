"""Vinyl-Morph logic that needs no GPU libraries.

Everything here imports only the standard library, so it can be unit-tested
(and run in CI) without PyTorch, diffusers or a GPU: morph settings, LoRA and
checkpoint inspection from safetensors headers, and prompt building.
"""
import json
import re
import struct
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

__version__ = "0.6.1"
APP_ID = "io.github.gshoe2006.VinylMorph"
APP_WEBSITE = "https://github.com/Gshoe2006/Vinyl-Morph"

FAMILY_SDXL = "sdxl"
FAMILY_SD15 = "sd15"
FAMILY_LABELS = {FAMILY_SDXL: "SDXL", FAMILY_SD15: "Stable Diffusion 1.5"}

SD15_DEFAULT_BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD15_DEPTH_CONTROLNET = "lllyasviel/control_v11f1p_sd15_depth"
SD15_EDGE_CONTROLNET = "lllyasviel/control_v11p_sd15_canny"

# Trigger tags of booru-tagged pooltoy/inflatable LoRAs that describe the
# material or face. When a LoRA's training tags include any of these, they are
# added to the prompt. Body tags from such LoRAs are never added; the negative
# prompt pushes against them.
LORA_MATERIAL_TAGS = [
    "pooltoy", "pool toy", "inflatable", "shiny body", "glossy body", "glossy",
    "ultragloss", "shiny", "welded seams", "seams", "toy proportions", "flat eyes",
    "flat mouth", "permanent smile", "inflatable plug cap", "valve on belly", "valve",
]
# Used for a LoRA whose file records no training tags (e.g. Pool Toys v2).
DEFAULT_LORA_TAGS = [
    "pooltoy", "shiny body", "glossy body", "welded seams", "flat eyes", "flat mouth",
    "permanent smile", "inflatable plug cap",
]
# Tags offered as toggles in the UI: only material, valve, face and shape
# tags. A LoRA's other training tags are never offered: body tags for safety,
# and scene/camera tags (beach, side view...) because the morphed subject is
# cut out and placed back on the user's own photo.
SAFE_TOGGLE_TAGS = [
    "glossy", "ultragloss", "shiny", "shiny body", "glossy body", "matte",
    "translucent", "translucent body", "clear body", "translucent glow",
    "welded seams", "seams", "valve on belly", "valve on hip", "valve on back",
    "valve on head", "no valve", "inflatable plug cap", "toy proportions", "chonk",
    "slim", "thin arms", "flat face", "flat eyes", "flat mouth", "permanent smile",
    "smile", "faceless", "closed eyes",
]
# Toggles offered for a LoRA with no recorded tags, from the Pool Toys v2 guide.
DEFAULT_LORA_AVAILABLE = [
    "pooltoy", "shiny body", "glossy body", "welded seams", "translucent body",
    "translucent glow", "flat face", "flat eyes", "flat mouth", "permanent smile",
    "faceless", "inflatable plug cap",
]
CLIP_MAX_TOKENS = 77

DEVICE_AUTO = "auto"
DEVICE_CPU = "cpu"

OUTPUT_SIZE_ORIGINAL = "original"      # the result is scaled back to the photo's size
OUTPUT_SIZE_GENERATION = "generation"  # the result keeps the size it was generated at

# Quick previews: a small image rendered with Turbo, to compare seeds before a full render.
PREVIEW_SIDE = {FAMILY_SDXL: 640, FAMILY_SD15: 512}

QUALITY_STEPS = {"fast": 15, "balanced": 30, "best": 45}

# Turbo: the LCM LoRA for SDXL with its scheduler renders in 8 steps. On an
# RX 7800 XT a morph took 11 s instead of 30 s (Balanced) with no visible loss:
# glossier if anything. SDXL-Lightning was as fast but brought fur texture back
# and lost the valve. It stacks with a pooltoy LoRA (two adapters), and SD 1.5
# has its own LCM LoRA. Quick Preview drafts always use it.
QUALITY_TURBO = "turbo"
TURBO_LORAS = {
    FAMILY_SDXL: "latent-consistency/lcm-lora-sdxl",
    FAMILY_SD15: "latent-consistency/lcm-lora-sdv1-5",
}
TURBO_STEPS = 8
TURBO_GUIDANCE = 1.5

# Subject types: (Puffiness, Vinyl Strength), from Best-quality test sweeps
# over several seeds, with no LoRA:
# - Small animal (robin): high Puffiness loses the beak, eyes and legs; Vinyl
#   0.65 kept the gloss and gave legs on more seeds than 0.75 or 0.55.
# - Pet (sitting corgi puppy): 0.55/0.75 kept the shape on every seed and
#   looked like glossy vinyl on most; 0.35/0.65 was less glossy, no better.
# - Person (standing man): 0.45/0.70 and 0.30/0.60 stayed photo-like; 0.6/0.9
#   was the most toy-like while keeping the figure. People stay the weakest
#   subject without a pooltoy LoRA.
# Re-checked with the edge guide (Balanced, seeds 7/11/42): it keeps a robin's
# beak and eyes at higher Puffiness, so Small animal went from 0.25/0.65 to
# 0.45/0.75, the most toy-like setting that kept the face. Pet: 0.45-0.70
# looked alike. Person: Vinyl 1.0 or Puffiness 0.75 lost the valve without
# looking more like a toy.
SUBJECT_TYPES = {
    "small_animal": (0.45, 0.75),
    "pet": (0.55, 0.75),
    "person": (0.75, 0.95),
}
SUBJECT_TYPE_LABELS = {"small_animal": "Small animal", "pet": "Pet", "person": "Person"}

# People came out photo-like with the animal wording: the model keeps a real
# face and real fabric. Describing an inflatable doll instead (toy face, clothes
# painted on, puffy limbs) and keeping skin and fabric out turned the shirt and
# trousers to glossy vinyl on every test seed.
PERSON_WORDS = {"person", "man", "woman", "boy", "girl", "child", "kid", "baby", "lady",
                "guy", "people", "human", "teenager", "toddler", "grandma", "grandpa"}
PERSON_FACE = "same pose, simplified toy face with printed eyes"
PERSON_BODY = "inflatable vinyl doll, smooth seamless vinyl clothes painted on, rounded puffy limbs"
PERSON_NEGATIVE = "realistic skin, photo, fabric texture, wrinkles"


# Furry pets stayed photo-like at Balanced: real fur and whiskers survived the
# repaint. Describing a molded vinyl animal with fur only painted on, and keeping
# fur texture out, made a tuxedo cat a glossy toy on most test seeds; a
# corgi, already toy-like, kept its look. Birds and other non-furry animals keep
# the general wording.
PET_WORDS = {"pet", "cat", "kitten", "kitty", "dog", "puppy", "pup", "corgi", "rabbit", "bunny",
             "hamster", "fox", "bear", "ferret", "chinchilla"}
PET_FACE = "same pose and face, smooth toy surface"
PET_BODY = "smooth molded vinyl animal toy, fur shown only as simple painted shapes, rounded puffy body"
PET_NEGATIVE = "fur texture, fluffy, whiskers, realistic animal photo"


def parse_trigger_words(text: str) -> List[str]:
    """Trigger words typed for a LoRA ("pooltoy, inflatable") as a clean list."""
    words: List[str] = []
    for part in (text or "").split(","):
        word = " ".join(part.split())
        if word and word.lower() not in (w.lower() for w in words):
            words.append(word)
    return words


def is_person(params: "MorphParams") -> bool:
    """Whether to use the doll wording: Subject Type Person, or a Subject naming one."""
    if params.subject_type == "person":
        return True
    words = re.findall(r"[a-z]+", params.subject.lower())
    return any(w in PERSON_WORDS or w.rstrip("s") in PERSON_WORDS for w in words)


def is_furry_pet(params: "MorphParams") -> bool:
    """Whether to use the vinyl-animal wording: Subject Type Pet, or a Subject
    naming a furry animal (and not a person)."""
    if is_person(params):
        return False
    if params.subject_type == "pet":
        return True
    words = re.findall(r"[a-z]+", params.subject.lower())
    return any(w in PET_WORDS or w.rstrip("s") in PET_WORDS for w in words)

# Picking the most toy-like of several drafts: CLIP compares each result with
# these descriptions. The score is the image's similarity to the toy texts minus
# its similarity to the closest photo text; only the order matters. Checked
# against results judged by eye: ViT-L/14 put the glossy toy first among six
# robin drafts and ranked a toy-like person above a photo-like one 84% of the
# time; ViT-B/32 managed 70% and is not used.
TOY_SCORER = "openai/clip-vit-large-patch14"
TOY_LOOK_TEXTS = [
    "a glossy inflatable vinyl pool toy",
    "a shiny smooth plastic inflatable toy with seams",
]
PHOTO_LOOK_TEXTS = [
    "a photo of a real animal",
    "a photo of a real person",
    "a realistic photo with natural fur, feathers, skin or fabric",
]


# For people whose photo shows their hair, results whose top part reads as
# hair rather than a hat or cap rank higher: curly hair often became a cap, and
# the toy-look score alone can't tell. Checked on eight Turbo drafts of a curly-
# haired man: only the one that kept its hair scored positive; a boy in a knit
# hat reads as "hat" in the photo, so his hat isn't penalised.
HAIR_TEXTS = ["a person with their hair showing", "a person wearing a hat or cap"]
HAIR_WEIGHT = 1.0
HEAD_FRACTION = 0.35  # the top of the frame, where a standing or seated person's head is

# For people, results whose face reads as a different skin tone from the photo's
# rank lower: a dark-skinned man came out light-skinned on 2 of 4 seeds, and
# the toy-look score picked one. On his face, the light-skinned seed read 0.06
# lighter than the photo; every other seed of 4 people was within 0.013. Faces
# narrower than SKIN_MIN_FACE of the picture (a bride in a full-length photo)
# read too noisily to judge.
SKIN_TEXTS = ["a face with dark brown skin", "a face with light pale skin"]
SKIN_FREE = 0.02      # this much difference is ignored
SKIN_WEIGHT = 2.0     # score lost per unit of difference beyond SKIN_FREE
SKIN_MIN_FACE = 0.15  # face width / picture width


def checks_colours(params: "MorphParams") -> bool:
    """Whether picking should mark down colours the photo doesn't have: not
    with a finish that adds colour on purpose, or a LoRA that may recolour."""
    return params.vinyl_style == "natural" and not params.lora_path


def studio_images(caches) -> Optional[list]:
    """Each result on the studio grey, from its cached layers, for picking's
    colour checks; None unless every result has them."""
    studio = [getattr(c, "morphed_studio", None) for c in caches]
    return studio if studio and all(s is not None for s in studio) else None


def best_index(scores: List[float]) -> int:
    """Index of the highest score; the first one on a tie."""
    return max(range(len(scores)), key=lambda i: (scores[i], -i))


# Air valve designs: (label, prompt words for one valve, for two, detail for
# SDXL's second prompt with one valve, with two).
VALVE_STYLES = {
    "classic": ("Classic plug", "clear plastic air valve", "two clear plastic air valves",
                "small clear plastic inflation valve with stopper plug",
                "two small clear plastic inflation valves with stopper plugs"),
    # "Clear" stems came out as rainbow-coloured blobs at Balanced; white rendered a
    # clean stem with its cap.
    "stem": ("Tube stem", "white plastic tube air valve with cap", "two white plastic tube air valves with caps",
             "short white plastic valve stem with a white cap on a strap",
             "two short white plastic valve stems with white caps on straps"),
    "boston": ("Flat screw cap", "flat round screw-cap valve", "two flat round screw-cap valves",
               "flat recessed boston valve with a round screw cap",
               "two flat recessed boston valves with round screw caps"),
    # Prompts can't say "no valve" (the model still sees "valve"): the body is
    # described as smooth and the valve words go into the negative prompt.
    "none": ("No valve", "smooth unbroken vinyl body", "smooth unbroken vinyl body",
             "smooth uninterrupted vinyl surface", "smooth uninterrupted vinyl surface"),
}

PNG_SETTINGS_KEY = "vinyl-morph"  # PNG text chunk holding how a result was made


@dataclass
class MorphParams:
    gloss: float = 0.85                           # 0.0 to 1.0
    inflation: float = 0.75                       # "Puffiness", 0.0 to 1.0: depth blur, silhouette spread
    vinyl_strength: float = 0.75                  # 0.0 to 1.0: how much of the photo is repainted
    seam_prominence: float = 0.70                 # 0.0 to 1.0
    manual_valve: bool = False
    valve_xy: Tuple[float, float] = (0.72, 0.75)  # Normalized (0..1, 0..1)
    lora_path: Optional[str] = None
    lora_scale: float = 0.85
    isolate_subject: bool = True
    bg_mode: str = "original"                     # "original", "studio", or "transparent"
    vinyl_style: str = "natural"                  # "natural", "tinted", or "translucent"
    tint_rgb: Tuple[int, int, int] = (0, 175, 255)
    seed: int = -1
    steps: int = 30                               # scheduler steps before img2img strength
    subject: str = ""                             # e.g. "white puppy"; empty = let SDXL infer it
    sd15_base: Optional[str] = None               # SD 1.5 checkpoint file; None = SD15_DEFAULT_BASE
    lora_tags: Optional[List[str]] = None         # chosen tag toggles; None = the LoRA's defaults
    detail_pass: bool = False                     # re-render the subject area at full resolution
    subject_mask: Optional[Any] = None            # PIL "L" mask the user painted; None = rembg
    preview: bool = False                         # small, fast draft render
    output_size: str = OUTPUT_SIZE_ORIGINAL       # OUTPUT_SIZE_ORIGINAL or OUTPUT_SIZE_GENERATION
    edge_softness: float = 1.0                    # blur radius of the cut-out edge, in pixels
    shape_guide: float = 0.5                      # 0.0 to 1.0: how closely edges are followed
    valve_style: str = "classic"                  # a VALVE_STYLES key
    extra_valve: bool = False                     # a second valve
    valve2_xy: Tuple[float, float] = (0.32, 0.36)  # the second valve, when placed by hand
    turbo: bool = False                           # 8-step LCM render
    subject_type: str = "custom"                  # a SUBJECT_TYPES key, or "custom"
    lora_trigger: str = ""                        # extra trigger words for the LoRA, comma-separated


def morph_strength(
    vinyl_strength: float, vinyl_style: str, has_lora: bool, person: bool = False
) -> float:
    """img2img strength: how much of the photo SDXL repaints.

    Tested on the reference photo (seed 42): below about 0.7 the photo comes
    through unchanged; around 0.74 gives glossy vinyl; at 0.8 and above the
    subject turns into a shapeless blob. The default (0.75) lands at 0.74.
    """
    base = 0.65 if vinyl_style == "translucent" else 0.62
    if has_lora:
        # A pooltoy LoRA supplies the vinyl look by itself, so less of the
        # photo needs repainting: 0.68 kept the face and turned it glossy,
        # while 0.74 with the LoRA lost the face again.
        base -= 0.06
    if person:
        # People need more of the photo repainted to stop looking like a photo.
        # With the edge guide and the doll wording, 0.85 kept the figure, the
        # valve and (on 2 of 3 seeds) the hair; a robin at 0.85 lost its colours,
        # so animals keep the 0.78 cap. Vinyl Strength 0.95 reaches 0.85.
        return min(0.85, max(0.60, base + vinyl_strength * 0.24))
    return min(0.78, max(0.60, base + vinyl_strength * 0.16))


def controlnet_scale(puffiness: float) -> float:
    """How closely the depth map's shape is followed; puffier toys follow it loosely."""
    return min(0.80, max(0.45, 0.78 - puffiness * 0.25))


# Edge guide (SDXL): a canny ControlNet next to the depth one keeps faces,
# hair and outlines in place; without it a person's hair often became a hat.
# Tuned on a robin, a corgi and a person: at 0.4, released after 60% of the
# steps so the vinyl surface and the valve still form (0.6 erased the valve).
EDGE_CONTROLNET = "diffusers/controlnet-canny-sdxl-1.0-small"
EDGE_SCALE_MAX = 0.8     # the edge ControlNet scale at Shape Guide 1.0
EDGE_GUIDANCE_END = 0.6


def edge_scale(shape_guide: float) -> float:
    """The edge ControlNet scale for the Shape Guide slider (0-1); the default 0.5 gives 0.4."""
    return EDGE_SCALE_MAX * min(1.0, max(0.0, shape_guide))


EDGE_CONTROLNET_SCALE = edge_scale(0.5)


def depth_blur_radius(puffiness: float) -> float:
    # The blur is what makes the result read as inflated: a sharp depth map
    # makes SDXL paint the real animal again. It also softens the face, which
    # is why Puffiness and Vinyl Strength are separate: a small subject keeps
    # its beak and eyes at low Puffiness while Vinyl Strength keeps the gloss.
    return 1.5 + puffiness * 7.5


def settings_to_params(settings: Dict[str, Any], base: Optional[MorphParams] = None) -> MorphParams:
    """MorphParams from the app's settings format (saved settings, a preset or
    a result PNG's metadata). Missing or bad values keep `base`'s."""
    params = base or MorphParams()
    changes: Dict[str, Any] = {}

    def take(key, field_name, convert):
        if key in settings:
            try:
                changes[field_name] = convert(settings[key])
            except (TypeError, ValueError, KeyError, IndexError):
                pass

    take("gloss", "gloss", float)
    take("inflation", "inflation", float)
    take("vinyl_strength", "vinyl_strength", float)
    take("seam", "seam_prominence", float)
    take("lora_scale", "lora_scale", float)
    take("vinyl_style", "vinyl_style", str)
    take("tint", "tint_rgb", lambda v: tuple(int(round(float(c) * 255)) for c in v[:3]))
    take("bg_mode", "bg_mode", str)
    if settings.get("quality") == QUALITY_TURBO:
        changes["turbo"], changes["steps"] = True, TURBO_STEPS
    elif settings.get("quality") in QUALITY_STEPS:
        changes["turbo"], changes["steps"] = False, QUALITY_STEPS[settings["quality"]]
    take("seed", "seed", int)
    take("subject", "subject", str)
    take("detail_pass", "detail_pass", bool)
    take("lora_path", "lora_path", lambda v: v if v is None else str(v))
    take("sd15_base_path", "sd15_base", lambda v: v if v is None else str(v))
    take("lora_tags", "lora_tags", lambda v: v if v is None else [str(t) for t in v])
    take("shape_guide", "shape_guide", float)
    take("valve_style", "valve_style", lambda v: v if v in VALVE_STYLES else VALVE_STYLES[v])
    take("extra_valve", "extra_valve", bool)
    take("lora_trigger", "lora_trigger", str)
    take("subject_type", "subject_type",
         lambda v: v if v in SUBJECT_TYPES or v == "custom" else SUBJECT_TYPES[v])
    return replace(params, **changes)


def params_to_settings(params: MorphParams) -> Dict[str, Any]:
    """The app's settings format for `params`, as written into result PNGs."""
    quality = QUALITY_TURBO if params.turbo else min(
        QUALITY_STEPS, key=lambda k: abs(QUALITY_STEPS[k] - params.steps))
    return {
        "gloss": params.gloss,
        "inflation": params.inflation,
        "vinyl_strength": params.vinyl_strength,
        "seam": params.seam_prominence,
        "lora_scale": params.lora_scale,
        "vinyl_style": params.vinyl_style,
        "tint": [c / 255.0 for c in params.tint_rgb],
        "bg_mode": params.bg_mode,
        "quality": quality,
        "seed": params.seed,
        "subject": params.subject,
        "detail_pass": params.detail_pass,
        "lora_path": params.lora_path,
        "sd15_base_path": params.sd15_base,
        "lora_tags": params.lora_tags,
        "shape_guide": params.shape_guide,
        "valve_style": params.valve_style,
        "extra_valve": params.extra_valve,
        "subject_type": params.subject_type,
        "lora_trigger": params.lora_trigger,
    }


class MorphCancelled(Exception):
    """Raised by InflatoEngine.morph when its cancel event is set."""


@dataclass
class LoraInfo:
    family: Optional[str]                  # FAMILY_SDXL, FAMILY_SD15, or None if unusable
    problem: Optional[str] = None          # why it can't be used, when family is None
    tags: List[str] = field(default_factory=list)       # trigger + default-on tags
    trigger: List[str] = field(default_factory=list)    # always in the prompt
    available: List[str] = field(default_factory=list)  # tags offered as toggles


def read_safetensors_header(path: str) -> Tuple[dict, List[str]]:
    """Returns (metadata, tensor names) from a .safetensors file.

    The format starts with an 8-byte little-endian header length followed by
    a JSON header, so this reads only that header, never the weights.
    """
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError("file too short to be safetensors")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len <= 0 or header_len > 100 * 1024 * 1024:
            raise ValueError("implausible safetensors header length")
        header = json.loads(f.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not a JSON object")
    metadata = header.pop("__metadata__", None) or {}
    return {str(k): str(v) for k, v in metadata.items()}, list(header.keys())


# Base-model names SDXL-family LoRAs record (ss_base_model_version or
# modelspec.architecture); Pony, Illustrious and NoobAI are SDXL fine-tunes.
_SDXL_MARKERS = ("sdxl", "stable-diffusion-xl", "pony", "illustrious", "noobai")


def _is_transformer_lora(keys: List[str]) -> bool:
    """True when every LoRA layer targets a diffusion transformer's blocks
    (diffusion_model.blocks..., transformer_blocks...) and none an SD UNet or
    text encoder, which SD 1.5 and SDXL pipelines would silently ignore."""
    sd_layers = ("lora_unet_", "lora_te", "unet.", "text_encoder", "lora_unet.")
    if not keys or any(k.startswith(sd_layers) or ".unet." in k for k in keys):
        return False
    dit = [k for k in keys if k.startswith(("diffusion_model.", "transformer.", "model.diffusion_model."))
           and ("blocks." in k or "transformer_blocks" in k)]
    return len(dit) == len(keys)


def inspect_lora(path: str) -> LoraInfo:
    """Works out which model family a LoRA is for, and which tags trigger it.

    Reads only the safetensors header (metadata and tensor names), so it is
    instant and loads no weights. When the file gives no clear answer it is
    treated as SDXL; a wrong guess still fails with an error when loaded.
    """
    try:
        metadata, keys = read_safetensors_header(path)
    except Exception:
        return LoraInfo(None, "Not a readable .safetensors LoRA file.")

    base = metadata.get("ss_base_model_version", "").lower()
    arch = metadata.get("modelspec.architecture", "").lower()
    unsupported = None
    family = FAMILY_SDXL
    if base.startswith("sd_v1") or arch.startswith("stable-diffusion-v1"):
        family = FAMILY_SD15
    elif base.startswith("sd_v2") or arch.startswith("stable-diffusion-v2"):
        unsupported = "Stable Diffusion 2"
    elif "flux" in base or "flux" in arch or any("double_blocks" in k for k in keys):
        unsupported = "Flux"
    elif "sd3" in base or arch.startswith("stable-diffusion-v3"):
        unsupported = "Stable Diffusion 3"
    elif _is_transformer_lora(keys):
        # e.g. Anima, Lumina or Cosmos LoRAs: every layer is in a diffusion
        # transformer's blocks, none in SDXL's UNet or text encoders.
        unsupported = f"a diffusion transformer ({base or arch or 'not SDXL'})"
    elif (base or arch) and not any(m in base or m in arch for m in _SDXL_MARKERS):
        unsupported = f'the "{base or arch}" model'
    elif not base and not arch:
        # No metadata: SDXL LoRAs in kohya format train two text encoders
        # (lora_te1_/lora_te2_); SD 1.x ones have a single lora_te_.
        has_single_te = any(k.startswith("lora_te_") for k in keys)
        has_dual_te = any(k.startswith(("lora_te1_", "lora_te2_")) for k in keys)
        if has_single_te and not has_dual_te:
            family = FAMILY_SD15

    if unsupported:
        return LoraInfo(
            None,
            f"This LoRA was made for {unsupported}, which Vinyl-Morph can't run. Choose one "
            "whose base model is SDXL 1.0, Pony, Illustrious, NoobAI or SD 1.5.",
        )
    trigger, defaults, available = _lora_prompt_tags(metadata)
    return LoraInfo(family, tags=trigger + defaults, trigger=trigger, available=available)


def _lora_prompt_tags(metadata: dict) -> Tuple[List[str], List[str], List[str]]:
    """Returns (trigger, default-on tags, tags offered as toggles) for a LoRA."""
    trigger: List[str] = []
    phrase = metadata.get("modelspec.trigger_phrase", "").strip()
    if not phrase:
        match = re.search(r"trigger(?: word)?s?\s*[:=]\s*([^\n]+)",
                          metadata.get("ss_training_comment", ""), re.IGNORECASE)
        phrase = match.group(1).strip() if match else ""
    if phrase:
        trigger = [t.strip() for t in phrase.split(",") if t.strip()]

    trained: set = set()
    try:
        for dataset in json.loads(metadata.get("ss_tag_frequency", "{}")).values():
            trained.update(t.strip().lower() for t in dataset)
    except (ValueError, AttributeError):
        pass
    trained.discard("")  # some files record a single empty tag
    if trained:
        defaults = [t for t in LORA_MATERIAL_TAGS if t in trained and t not in trigger]
        available = [t for t in SAFE_TOGGLE_TAGS if t in trained and t not in trigger]
        for t in defaults:  # default-on tags are always offered too
            if t not in available:
                available.append(t)
    elif trigger:
        defaults, available = [], []
    else:
        defaults, available = list(DEFAULT_LORA_TAGS), list(DEFAULT_LORA_AVAILABLE)
    return trigger, defaults, available


def check_lora_compatibility(path: str) -> Optional[str]:
    """Returns why a LoRA file can't be used, or None if it can."""
    return inspect_lora(path).problem


def check_sd15_checkpoint(path: str) -> Optional[str]:
    """Returns why a file isn't a usable SD 1.5 base checkpoint, or None if it is."""
    try:
        metadata, keys = read_safetensors_header(path)
    except Exception:
        return "Not a readable .safetensors checkpoint."
    if any(k.startswith("lora_") or ".lora_" in k for k in keys[:50]):
        return "This is a LoRA, not a base checkpoint. Load it with the LoRA button."
    if any(k.startswith("conditioner.embedders.1") for k in keys):
        return "This is an SDXL checkpoint. The SD 1.5 base must be an SD 1.5 model."
    if not any(k.startswith("cond_stage_model.transformer") for k in keys):
        return "This doesn't look like an SD 1.5 checkpoint (no CLIP text encoder found)."
    return None



def rgb_to_color_name(rgb: Tuple[int, int, int]) -> str:
    r, g, b = rgb
    if max(rgb) - min(rgb) < 28:
        return "crystal-clear colorless" if max(rgb) > 190 else "smoky gray"
    palette = [
        ((255, 60, 60), "cherry red"),
        ((255, 145, 35), "tangerine orange"),
        ((255, 225, 55), "sunny yellow"),
        ((65, 215, 95), "lime green"),
        ((0, 185, 255), "aqua cyan-blue"),
        ((45, 95, 255), "cobalt blue"),
        ((175, 75, 255), "violet purple"),
        ((255, 95, 195), "bubblegum pink"),
    ]
    best_name = "vibrant tinted"
    best_dist = float("inf")
    for prgb, name in palette:
        dist = (r - prgb[0]) ** 2 + (g - prgb[1]) ** 2 + (b - prgb[2]) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def build_prompts(
    p: MorphParams, family: str = FAMILY_SDXL, lora_tags: Optional[List[str]] = None
) -> Tuple[str, Optional[str], str]:
    """Returns (prompt, prompt_2, negative_prompt); prompt_2 is None for SD 1.5.

    SDXL has two text encoders and each reads only 77 CLIP tokens, so the
    description is split: `prompt` (CLIP ViT-L) says what the object is and
    keeps the subject's identity; `prompt_2` (OpenCLIP bigG) carries the
    material, inflation, seam and valve details. Keep each under 77 tokens.
    """
    color_label = rgb_to_color_name(p.tint_rgb)
    subject = p.subject.strip() or "animal or person from the photo"

    if p.vinyl_style == "translucent":
        color_word = f"clear {color_label}-tinted"
        material_desc = (
            f"transparent {color_label} tinted beach-ball vinyl, see-through hollow walls, "
            f"refractions, mirror-gloss highlights"
        )
    elif p.vinyl_style == "tinted":
        color_word = color_label
        gloss = "mirror-gloss wet-look" if p.gloss > 0.65 else "smooth semi-gloss"
        material_desc = f"{gloss} {color_label} PVC vinyl, crisp specular reflections"
    elif p.vinyl_style == "glitter":
        color_word = f"{color_label} glitter"
        material_desc = (
            f"{color_label} glitter vinyl with embedded holographic sparkle flakes, "
            f"glossy clear coat"
        )
    elif p.vinyl_style == "metallic":
        color_word = f"metallic {color_label}"
        material_desc = (
            f"chrome-like metallic {color_label} foil vinyl, mirror reflections, "
            f"high-shine balloon finish"
        )
    elif p.vinyl_style == "beachball":
        color_word = "red, yellow, blue and white striped"
        material_desc = (
            "classic beach-ball vinyl with bold red, yellow, blue and white panels, "
            "glossy highlights"
        )
    else:
        color_word = "glossy"
        material_desc = (
            "mirror-gloss wet-look PVC vinyl, sharp specular reflections"
            if p.gloss > 0.65
            else "semi-gloss smooth PVC vinyl, soft sheen"
            if p.gloss > 0.3
            else "satin-finish PVC vinyl"
        )

    inflation_desc = (
        "taut over-inflated puffy chambers, plump rounded limbs"
        if p.inflation > 0.65
        else "inflated hollow pool toy proportions, rounded tubular limbs"
        if p.inflation > 0.35
        else "lightly inflated soft pool float"
    )

    seam_desc = (
        "raised heat-welded pinch seams along the outline"
        if p.seam_prominence > 0.65
        else "visible welded seams between vinyl panels"
        if p.seam_prominence > 0.3
        else "subtle flush seams"
    )

    _label, valve_one, valve_two, valve_detail_one, valve_detail_two = VALVE_STYLES.get(
        p.valve_style, VALVE_STYLES["classic"])
    two = p.extra_valve and p.valve_style != "none"
    valve_words = valve_two if two else valve_one
    valve_detail = valve_detail_two if two else valve_detail_one

    prompt = (
        f"studio photo of an inflatable {color_word} vinyl pool toy shaped like a {subject}, "
        f"same pose and face, printed cartoon eyes and nose, {valve_words}, "
        f"dark studio backdrop"
    )
    if lora_tags:
        # The LoRA's trigger and material/face tags (see _lora_prompt_tags).
        tags = list(lora_tags)
        if p.vinyl_style == "translucent":
            tags.append("translucent body")
        prompt = f"{', '.join(tags)}, {prompt}"
    prompt_2: Optional[str] = (
        f"{material_desc}, {inflation_desc}, {seam_desc}, {valve_detail}, "
        f"product photography, rim lighting"
    )
    if family == FAMILY_SD15:
        # SD 1.5 has a single 77-token text encoder, so this is a shorter
        # prompt: the core description plus the first material phrase.
        prompt = (
            f"inflatable {color_word} vinyl pool toy shaped like a {subject}, same pose "
            f"and face, printed cartoon eyes, {valve_words}, "
            f"{material_desc.split(',')[0]}"
        )
        if lora_tags:
            prompt = f"{', '.join(tags)}, {prompt}"
        prompt_2 = None

    negative_prompt = (
        "nipples, breasts, ass, bulge, crotch, nude, navel, "
        "handlebars, safety label, lock symbol, "
        "vinyl record, real fur, hair strands, skin texture, "
        "plushie, stuffed animal, faceless, blob, shapeless, "
        "cluttered background, metallic, blurry, deformed, watermark, text"
    )
    if p.vinyl_style == "metallic":
        negative_prompt = negative_prompt.replace("metallic, ", "")
    if p.valve_style == "none":
        negative_prompt = negative_prompt.replace("lock symbol, ", "lock symbol, air valve, nozzle, ")
    if lora_tags and "faceless" in lora_tags:
        negative_prompt = negative_prompt.replace("faceless, ", "")
    if is_person(p):
        # An inflatable doll rather than a pool toy with a real face (see PERSON_FACE).
        prompt = prompt.replace("same pose and face, printed cartoon eyes and nose", PERSON_FACE)
        prompt = prompt.replace("same pose and face, printed cartoon eyes", PERSON_FACE)
        if prompt_2 is not None:
            # In place of the generic inflation words, to stay under 77 tokens.
            prompt_2 = prompt_2.replace(inflation_desc, PERSON_BODY)
        # Fur, and hair strands (which also pushed curly hair toward a hat), don't
        # apply; the doll's own terms take their room under the 77-token limit.
        negative_prompt = negative_prompt.replace(
            "real fur, hair strands, skin texture, ", f"{PERSON_NEGATIVE}, ")
        if p.vinyl_style not in ("glitter", "beachball"):  # those are meant to be sparkly or striped
            # Lace, knits and prints came out as rainbow confetti; this kept a bride's lace
            # dress white and glossy. Pool-toy handlebars and safety labels don't
            # apply to people, and dropping them keeps this under 77 tokens.
            negative_prompt = negative_prompt.replace(
                "handlebars, safety label, ", "rainbow speckles, confetti, ")
    elif is_furry_pet(p):
        # A molded vinyl animal with painted-on fur (see PET_BODY).
        prompt = prompt.replace("same pose and face", PET_FACE, 1)
        if prompt_2 is not None:
            # First, where the words weigh most (after the material, the cat kept a
            # photo-like face), and in place of the generic inflation words, to stay
            # under 77 tokens.
            prompt_2 = f"{PET_BODY}, " + prompt_2.replace(f"{inflation_desc}, ", "")
        negative_prompt = negative_prompt.replace(
            "real fur, hair strands, skin texture, ", f"{PET_NEGATIVE}, ")
    return prompt, prompt_2, negative_prompt


def fit_prompts(
    p: MorphParams,
    family: str,
    lora_tags: List[str],
    keep: int,
    count_tokens: Optional[Callable[[str], int]] = None,
) -> Tuple[str, Optional[str], str]:
    """Builds the prompts, dropping trailing LoRA tags until `prompt` fits in
    CLIP's 77 tokens. The first `keep` tags (the trigger) are never dropped.
    `count_tokens` returns a prompt's token count, start/end tokens included."""
    tags = list(lora_tags)
    while True:
        built = build_prompts(p, family, tags or None)
        if count_tokens is None or len(tags) <= keep:
            return built
        if count_tokens(built[0]) <= CLIP_MAX_TOKENS:
            return built
        tags.pop()
