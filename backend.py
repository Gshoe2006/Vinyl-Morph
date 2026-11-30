import gc
import json
import math
import re
import threading
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter
from rembg import new_session, remove
from transformers import DPTForDepthEstimation, DPTImageProcessor
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
    StableDiffusionXLControlNetImg2ImgPipeline,
)

FAMILY_SDXL = "sdxl"
FAMILY_SD15 = "sd15"
FAMILY_LABELS = {FAMILY_SDXL: "SDXL", FAMILY_SD15: "Stable Diffusion 1.5"}

SD15_DEFAULT_BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD15_DEPTH_CONTROLNET = "lllyasviel/control_v11f1p_sd15_depth"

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


@dataclass
class MorphParams:
    gloss: float = 0.85                           # 0.0 to 1.0
    inflation: float = 0.75                       # 0.0 to 1.0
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


class MorphCancelled(Exception):
    """Raised by InflatoEngine.morph when its cancel event is set."""


@dataclass
class LoraInfo:
    family: Optional[str]                  # FAMILY_SDXL, FAMILY_SD15, or None if unusable
    problem: Optional[str] = None          # why it can't be used, when family is None
    tags: List[str] = field(default_factory=list)       # trigger + default-on tags
    trigger: List[str] = field(default_factory=list)    # always in the prompt
    available: List[str] = field(default_factory=list)  # tags offered as toggles


def _read_safetensors_header(path: str) -> Tuple[dict, List[str]]:
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        return f.metadata() or {}, list(f.keys())


def inspect_lora(path: str) -> LoraInfo:
    """Works out which model family a LoRA is for, and which tags trigger it.

    Reads only the safetensors header (metadata and tensor names), so it is
    instant and loads no weights. When the file gives no clear answer it is
    treated as SDXL; a wrong guess still fails with an error when loaded.
    """
    try:
        metadata, keys = _read_safetensors_header(path)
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
        metadata, keys = _read_safetensors_header(path)
    except Exception:
        return "Not a readable .safetensors checkpoint."
    if any(k.startswith("lora_") or ".lora_" in k for k in keys[:50]):
        return "This is a LoRA, not a base checkpoint. Load it with the LoRA button."
    if any(k.startswith("conditioner.embedders.1") for k in keys):
        return "This is an SDXL checkpoint. The SD 1.5 base must be an SD 1.5 model."
    if not any(k.startswith("cond_stage_model.transformer") for k in keys):
        return "This doesn't look like an SD 1.5 checkpoint (no CLIP text encoder found)."
    return None


@dataclass
class CachedMorphLayers:
    orig_size: Tuple[int, int]
    work_img: Image.Image
    morphed_studio: Image.Image
    final_alpha: Optional[Image.Image]
    vinyl_style: str


class InflatoEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.rembg_session = None
        self.depth_processor: Optional[DPTImageProcessor] = None
        self.depth_model: Optional[DPTForDepthEstimation] = None
        self.pipe = None  # SDXL or SD 1.5 ControlNet img2img pipeline, per self.family
        self.family: Optional[str] = None
        self._sd15_base_loaded: Optional[str] = None
        self._loaded_lora: Optional[str] = None
        self._cache: Optional[CachedMorphLayers] = None

    def has_cache(self) -> bool:
        return self._cache is not None

    def clear_cache(self):
        self._cache = None

    def load_models(
        self,
        status_cb: Optional[Callable[[str], None]] = None,
        family: str = FAMILY_SDXL,
        sd15_base: Optional[str] = None,
    ):
        """Loads the shared models and the pipeline for `family`.

        Only one diffusion pipeline is kept: switching family (or SD 1.5 base
        checkpoint) frees the current one first, since both together would not
        fit in an integrated GPU's share of memory.
        """
        def notify(msg: str):
            if status_cb:
                status_cb(msg)

        if self.rembg_session is None:
            notify("Loading rembg subject isolation model (isnet-general-use)...")
            self.rembg_session = new_session("isnet-general-use")

        if self.depth_model is None:
            notify("Loading MiDaS depth estimator...")
            self.depth_processor = DPTImageProcessor.from_pretrained("Intel/dpt-hybrid-midas")
            self.depth_model = DPTForDepthEstimation.from_pretrained(
                "Intel/dpt-hybrid-midas",
                torch_dtype=self.dtype,
            ).to(self.device)

        wanted_base = sd15_base if family == FAMILY_SD15 else None
        if self.pipe is not None and self.family == family and self._sd15_base_loaded == wanted_base:
            return

        if self.pipe is not None:
            notify(f"Unloading {FAMILY_LABELS[self.family]} to switch models...")
            self.pipe = None
            self._loaded_lora = None
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()

        if family == FAMILY_SD15:
            self._load_sd15(notify, sd15_base)
        else:
            self._load_sdxl(notify)
        self.family = family
        self._sd15_base_loaded = wanted_base

    def _load_sd15(self, notify: Callable[[str], None], base_path: Optional[str]):
        notify("Loading SD 1.5 Depth ControlNet...")
        try:
            controlnet = ControlNetModel.from_pretrained(
                SD15_DEPTH_CONTROLNET, torch_dtype=self.dtype, use_safetensors=True,
                variant="fp16" if self.device == "cuda" else None,
            )
        except (OSError, ValueError):
            controlnet = ControlNetModel.from_pretrained(
                SD15_DEPTH_CONTROLNET, torch_dtype=self.dtype, use_safetensors=True
            )

        if base_path:
            notify("Loading SD 1.5 base checkpoint from file...")
            self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_single_file(
                base_path, controlnet=controlnet, torch_dtype=self.dtype,
                safety_checker=None, requires_safety_checker=False,
            )
        else:
            notify("Loading Stable Diffusion 1.5 pipeline...")
            self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                SD15_DEFAULT_BASE, controlnet=controlnet, torch_dtype=self.dtype,
                use_safetensors=True, variant="fp16" if self.device == "cuda" else None,
                safety_checker=None, requires_safety_checker=False,
            )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config, use_karras_sigmas=True
        )
        # SD 1.5 runs attention at its highest-resolution UNet level (SDXL
        # doesn't). Without a memory-efficient attention kernel (experimental
        # on ROCm) a 768 px image builds multi-GB score matrices and runs out
        # of memory, so compute attention in slices and decode the VAE in tiles.
        self.pipe.enable_attention_slicing()
        self.pipe.vae.enable_tiling()
        if self.device == "cuda":
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to("cpu")

    def _load_sdxl(self, notify: Callable[[str], None]):
        notify("Loading SDXL Depth ControlNet & FP16 VAE...")
        controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-depth-sdxl-1.0-small",
            torch_dtype=self.dtype,
            use_safetensors=True,
        )
        vae = AutoencoderKL.from_pretrained(
            "madebyollin/sdxl-vae-fp16-fix",
            torch_dtype=self.dtype,
            use_safetensors=True,
        )

        notify("Loading SDXL Base 1.0 pipeline...")
        self.pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            controlnet=controlnet,
            vae=vae,
            torch_dtype=self.dtype,
            use_safetensors=True,
            variant="fp16" if self.device == "cuda" else None,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config, use_karras_sigmas=True
        )

        if self.device == "cuda":
            self.pipe.enable_model_cpu_offload()
            # Pipeline-level enable_vae_tiling() was removed in newer diffusers.
            self.pipe.vae.enable_tiling()
        else:
            self.pipe.to("cpu")

    @staticmethod
    def _fit_dimensions(img: Image.Image, side: int) -> Tuple[int, int]:
        """Scales to about side x side pixels in total, in multiples of 64."""
        w, h = img.size
        scale = math.sqrt((side * side) / (w * h))
        floor = side // 2
        new_w = max(floor, int(round((w * scale) / 64.0)) * 64)
        new_h = max(floor, int(round((h * scale) / 64.0)) * 64)
        return new_w, new_h

    def _extract_subject_mask(self, image: Image.Image) -> Image.Image:
        mask = remove(
            image,
            session=self.rembg_session,
            only_mask=True,
            post_process_mask=True,
        )
        return mask.convert("L") if mask.mode != "L" else mask

    @staticmethod
    def _dilate_mask(mask: Image.Image, inflation: float) -> Image.Image:
        radius = int(round(5 + inflation * 16))
        kernel_size = radius * 2 + 1
        expanded = mask.filter(ImageFilter.MaxFilter(size=kernel_size))
        return expanded.filter(ImageFilter.GaussianBlur(radius=4.0))

    @staticmethod
    def _find_auto_valve_point(mask: Image.Image) -> Tuple[int, int]:
        arr = np.array(mask) > 128
        ys, xs = np.where(arr)
        if len(xs) == 0:
            return int(mask.width * 0.72), int(mask.height * 0.74)

        y_min, y_max = ys.min(), ys.max()
        target_y = int(y_min + (y_max - y_min) * 0.70)

        row_xs = np.where(arr[target_y])[0]
        if len(row_xs) > 0:
            target_x = int(row_xs.min() + (row_xs.max() - row_xs.min()) * 0.68)
            return target_x, target_y

        return int(xs.mean()), int(ys.mean())

    @staticmethod
    def _apply_vinyl_color_prep(
        subject_img: Image.Image,
        subject_mask: Optional[Image.Image],
        studio_bg: Image.Image,
        vinyl_style: str,
        tint_rgb: Tuple[int, int, int],
    ) -> Image.Image:
        """Tints or lightens the isolated subject prior to img2img while preserving shading."""
        if vinyl_style == "natural":
            return subject_img

        lum = subject_img.convert("L")
        lum_arr = np.array(lum, dtype=np.float32) / 255.0
        tint_arr = np.array(tint_rgb, dtype=np.float32).reshape((1, 1, 3))

        if vinyl_style in ("tinted", "glitter"):
            shaded_tint = np.clip(
                tint_arr * (0.35 + 0.85 * lum_arr[:, :, None]), 0, 255
            ).astype(np.uint8)
            tinted_pil = Image.fromarray(shaded_tint, mode="RGB")
            stylized = Image.blend(subject_img, tinted_pil, alpha=0.72)
            if vinyl_style == "glitter":
                # Sprinkle bright specks so img2img starts from a sparkly surface.
                rng = np.random.default_rng(7)
                arr = np.array(stylized, dtype=np.float32)
                specks = rng.random(lum_arr.shape) > 0.985
                arr[specks] = np.clip(arr[specks] * 0.4 + 255 * 0.6, 0, 255)
                stylized = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        elif vinyl_style == "metallic":
            # Exaggerated contrast reads as mirror-like reflections.
            mirror_lum = np.power(lum_arr, 1.8)
            shaded = np.clip(
                tint_arr * (0.15 + 1.0 * mirror_lum[:, :, None]) + 70.0 * np.power(lum_arr[:, :, None], 6),
                0, 255,
            ).astype(np.uint8)
            stylized = ImageEnhance.Contrast(Image.fromarray(shaded, mode="RGB")).enhance(1.3)
        elif vinyl_style == "beachball":
            # Classic beach-ball panels: vertical stripes across the subject.
            panel_colors = np.array(
                [(230, 40, 40), (255, 255, 255), (250, 210, 30), (255, 255, 255),
                 (30, 110, 230), (255, 255, 255)], dtype=np.float32,
            )
            width = subject_img.width
            if subject_mask is not None:
                cols = np.where(np.array(subject_mask).max(axis=0) > 127)[0]
                x0, x1 = (cols.min(), cols.max()) if cols.size else (0, width - 1)
            else:
                x0, x1 = 0, width - 1
            xs = np.clip((np.arange(width) - x0) / max(1, x1 - x0), 0, 0.9999)
            stripe = panel_colors[(xs * len(panel_colors)).astype(int)]  # (W, 3)
            shaded = np.clip(
                stripe[None, :, :] * (0.4 + 0.75 * lum_arr[:, :, None]), 0, 255
            ).astype(np.uint8)
            stylized = Image.fromarray(shaded, mode="RGB")
        else:
            high_contrast_lum = np.power(lum_arr, 0.85)
            clear_tint = np.clip(
                tint_arr * (0.45 + 0.55 * high_contrast_lum[:, :, None])
                + 55.0 * np.power(lum_arr[:, :, None], 2.2),
                0,
                255,
            ).astype(np.uint8)
            tinted_pil = Image.fromarray(clear_tint, mode="RGB")
            stylized = ImageEnhance.Contrast(tinted_pil).enhance(1.15)

        if subject_mask is not None:
            soft_mask = subject_mask.filter(ImageFilter.GaussianBlur(radius=1.2))
            return Image.composite(stylized, studio_bg, soft_mask)
        return stylized

    @staticmethod
    def _rgb_to_color_name(rgb: Tuple[int, int, int]) -> str:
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

    def _estimate_puffed_depth(
        self,
        subject_on_studio: Image.Image,
        subject_mask: Optional[Image.Image],
        inflation: float,
        valve_px: Optional[Tuple[int, int]],
    ) -> Image.Image:
        inputs = self.depth_processor(images=subject_on_studio, return_tensors="pt").to(
            self.device, dtype=self.dtype
        )
        with torch.no_grad():
            depth = self.depth_model(**inputs).predicted_depth

        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1).float(),
            size=(subject_on_studio.height, subject_on_studio.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        d_min, d_max = depth.min(), depth.max()
        depth_norm = (
            ((depth - d_min) / (d_max - d_min + 1e-6) * 235.0 + 20.0)
            .cpu()
            .numpy()
            .astype(np.uint8)
        )
        depth_img = Image.fromarray(depth_norm, mode="L")

        if subject_mask is not None:
            puffed_mask = self._dilate_mask(subject_mask, inflation * 0.55)
            black_bg = Image.new("L", depth_img.size, 0)
            depth_img = Image.composite(depth_img, black_bg, puffed_mask)

        # The blur is what makes the result read as inflated: a sharp depth map
        # makes SDXL paint the real animal again. It also softens the face,
        # which is the trade-off a pooltoy LoRA avoids.
        blur_radius = 1.5 + (inflation * 7.5)
        depth_img = depth_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        if valve_px is not None:
            vx, vy = valve_px
            r = int(min(subject_on_studio.width, subject_on_studio.height) * 0.048)
            draw = ImageDraw.Draw(depth_img)
            draw.ellipse((vx - r, vy - r, vx + r, vy + r), fill=228)
            draw.ellipse((vx - r // 3, vy - r // 3, vx + r // 3, vy + r // 3), fill=252)

        return Image.merge("RGB", (depth_img, depth_img, depth_img))

    @staticmethod
    def _stamp_valve_guide(image: Image.Image, valve_px: Tuple[int, int]) -> Image.Image:
        base = image.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        vx, vy = valve_px
        r = int(min(base.width, base.height) * 0.05)

        draw.ellipse(
            (vx - r, vy - r, vx + r, vy + r),
            fill=(235, 242, 248, 125),
            outline=(255, 255, 255, 195),
            width=3,
        )
        draw.arc(
            (vx - int(r * 0.5), vy - int(r * 0.6), vx + int(r * 1.4), vy + int(r * 0.9)),
            start=15,
            end=195,
            fill=(240, 245, 250, 175),
            width=4,
        )
        r_stem = max(6, int(r * 0.38))
        draw.ellipse(
            (vx - r_stem, vy - r_stem, vx + r_stem, vy + r_stem),
            fill=(215, 225, 235, 185),
            outline=(255, 255, 255, 230),
            width=2,
        )
        draw.ellipse(
            (vx - r_stem // 2, vy - r_stem // 2, vx - 1, vy - 1),
            fill=(255, 255, 255, 230),
        )

        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.8))
        return Image.alpha_composite(base, overlay).convert("RGB")

    def _build_prompts(
        self, p: MorphParams, family: str = FAMILY_SDXL, lora_tags: Optional[List[str]] = None
    ) -> Tuple[str, Optional[str], str]:
        """Returns (prompt, prompt_2, negative_prompt); prompt_2 is None for SD 1.5.

        SDXL has two text encoders and each reads only 77 CLIP tokens, so the
        description is split: `prompt` (CLIP ViT-L) says what the object is and
        keeps the subject's identity; `prompt_2` (OpenCLIP bigG) carries the
        material, inflation, seam and valve details. Keep each under 77 tokens.
        """
        color_label = self._rgb_to_color_name(p.tint_rgb)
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

        prompt = (
            f"studio photo of an inflatable {color_word} vinyl pool toy shaped like a {subject}, "
            f"same pose and face, printed cartoon eyes and nose, clear plastic air valve, "
            f"dark studio backdrop"
        )
        if lora_tags:
            # The LoRA's trigger and material/face tags (see _lora_prompt_tags).
            tags = list(lora_tags)
            if p.vinyl_style == "translucent":
                tags.append("translucent body")
            prompt = f"{', '.join(tags)}, {prompt}"
        prompt_2: Optional[str] = (
            f"{material_desc}, {inflation_desc}, {seam_desc}, small clear plastic inflation "
            f"valve with stopper plug, product photography, rim lighting"
        )
        if family == FAMILY_SD15:
            # SD 1.5 has a single 77-token text encoder, so this is a shorter
            # prompt: the core description plus the first material phrase.
            prompt = (
                f"inflatable {color_word} vinyl pool toy shaped like a {subject}, same pose "
                f"and face, printed cartoon eyes, clear plastic air valve, "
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
        if lora_tags and "faceless" in lora_tags:
            negative_prompt = negative_prompt.replace("faceless, ", "")
        return prompt, prompt_2, negative_prompt

    def _fit_prompts(
        self, p: MorphParams, family: str, lora_tags: List[str], keep: int
    ) -> Tuple[str, Optional[str], str]:
        """Builds the prompts, dropping trailing LoRA tags until `prompt` fits in
        CLIP's 77 tokens. The first `keep` tags (the trigger) are never dropped."""
        tags = list(lora_tags)
        tokenizer = getattr(self.pipe, "tokenizer", None)
        while True:
            built = self._build_prompts(p, family, tags or None)
            if tokenizer is None or len(tags) <= keep:
                return built
            if len(tokenizer(built[0]).input_ids) <= CLIP_MAX_TOKENS:
                return built
            tags.pop()

    def get_cache(self) -> Optional[CachedMorphLayers]:
        return self._cache

    def set_cache(self, cache: Optional[CachedMorphLayers]):
        """Selects which morph (e.g. one of several variations) background
        switching and recompositing work on."""
        self._cache = cache

    @staticmethod
    def _build_translucent_alpha(
        morphed_studio: Image.Image, solid_alpha: Image.Image
    ) -> Image.Image:
        """Modulates alpha so interior clear-vinyl areas are partially see-through while edges, seams, and specular glints remain solid."""
        mask_f = np.array(solid_alpha, dtype=np.float32) / 255.0

        eroded = solid_alpha.filter(ImageFilter.MinFilter(size=9))
        rim_f = np.clip(
            (np.array(solid_alpha, dtype=np.float32) - np.array(eroded, dtype=np.float32)) / 255.0,
            0.0,
            1.0,
        )

        lum_f = np.array(morphed_studio.convert("L"), dtype=np.float32) / 255.0
        specular_boost = np.power(np.clip((lum_f - 0.55) / 0.45, 0.0, 1.0), 1.4) * 0.42

        translucent_f = mask_f * np.clip(0.56 + 0.38 * rim_f + specular_boost, 0.0, 1.0)
        return Image.fromarray((translucent_f * 255.0).astype(np.uint8), mode="L")

    def recomposite_cached(self, bg_mode: str) -> Optional[Image.Image]:
        """Instantly re-composites the last morphed pooltoy onto a new background without re-running SDXL."""
        if self._cache is None:
            return None

        c = self._cache
        if c.final_alpha is None:
            return c.morphed_studio.resize(c.orig_size, Image.Resampling.LANCZOS)

        effective_alpha = (
            self._build_translucent_alpha(c.morphed_studio, c.final_alpha)
            if c.vinyl_style == "translucent" and bg_mode in ("original", "transparent")
            else c.final_alpha
        )

        if bg_mode == "original":
            bg_clean = c.work_img.filter(ImageFilter.GaussianBlur(radius=2.5))
            composited = Image.composite(c.morphed_studio, bg_clean, effective_alpha)
            return composited.resize(c.orig_size, Image.Resampling.LANCZOS)

        if bg_mode == "studio":
            clean_studio = Image.new("RGB", c.morphed_studio.size, (34, 36, 40))
            composited = Image.composite(c.morphed_studio, clean_studio, c.final_alpha)
            return composited.resize(c.orig_size, Image.Resampling.LANCZOS)

        rgba_out = c.morphed_studio.convert("RGBA")
        rgba_out.putalpha(effective_alpha)
        return rgba_out.resize(c.orig_size, Image.Resampling.LANCZOS)

    def morph(
        self,
        source_img: Image.Image,
        params: MorphParams,
        status_cb: Optional[Callable[[str], None]] = None,
        step_cb: Optional[Callable[[int, int], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Image.Image:
        def check_cancel():
            if cancel_event is not None and cancel_event.is_set():
                raise MorphCancelled()

        lora_info = inspect_lora(params.lora_path) if params.lora_path else None
        if lora_info is not None and lora_info.problem:
            raise ValueError(lora_info.problem)
        family = lora_info.family if lora_info else FAMILY_SDXL

        self.load_models(status_cb=status_cb, family=family, sd15_base=params.sd15_base)
        check_cancel()

        if params.lora_path != self._loaded_lora:
            if self._loaded_lora is not None:
                self.pipe.unload_lora_weights()
                self._loaded_lora = None
            if params.lora_path:
                if status_cb:
                    status_cb("Loading custom LoRA weights...")
                self.pipe.load_lora_weights(params.lora_path)
                self._loaded_lora = params.lora_path

        # SD 1.5 (and LoRAs for it) are trained around 512-768 px; SDXL at 1024.
        target_w, target_h = self._fit_dimensions(
            source_img, 768 if family == FAMILY_SD15 else 1024
        )
        work_img = source_img.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)

        subject_mask: Optional[Image.Image] = None
        studio_bg = Image.new("RGB", (target_w, target_h), (38, 40, 44))

        if params.isolate_subject:
            if status_cb:
                status_cb("Isolating human/animal silhouette with rembg...")
            subject_mask = self._extract_subject_mask(work_img)
            soft_mask = subject_mask.filter(ImageFilter.GaussianBlur(radius=1.2))
            isolated_subject = Image.composite(work_img, studio_bg, soft_mask)
        else:
            isolated_subject = work_img

        styled_subject = self._apply_vinyl_color_prep(
            isolated_subject,
            subject_mask,
            studio_bg,
            params.vinyl_style,
            params.tint_rgb,
        )

        pre_smooth = 1.0 + (params.gloss * 2.5)
        init_img = styled_subject.filter(ImageFilter.GaussianBlur(radius=pre_smooth))

        if params.manual_valve:
            valve_px = (
                int(params.valve_xy[0] * target_w),
                int(params.valve_xy[1] * target_h),
            )
        elif subject_mask is not None:
            valve_px = self._find_auto_valve_point(subject_mask)
        else:
            valve_px = (int(0.73 * target_w), int(0.74 * target_h))

        init_img = self._stamp_valve_guide(init_img, valve_px)
        check_cancel()

        if status_cb:
            status_cb("Computing puffed 3D depth map...")
        depth_img = self._estimate_puffed_depth(
            isolated_subject, subject_mask, params.inflation, valve_px
        )

        if lora_info is None:
            prompt, prompt_2, neg_prompt = self._build_prompts(params, family, None)
        else:
            chosen = lora_info.tags[len(lora_info.trigger):] if params.lora_tags is None \
                else [t for t in params.lora_tags if t not in lora_info.trigger]
            prompt, prompt_2, neg_prompt = self._fit_prompts(
                params, family, lora_info.trigger + chosen, keep=len(lora_info.trigger)
            )

        # Tested on the reference photo (seed 42): below about 0.7 the photo
        # comes through unchanged; around 0.74 gives glossy vinyl; at 0.8 and
        # above the subject turns into a shapeless blob. Default inflation
        # (0.75) lands at 0.74.
        base_strength = 0.65 if params.vinyl_style == "translucent" else 0.62
        if self._loaded_lora:
            # A pooltoy LoRA supplies the vinyl look by itself, so less of the
            # photo needs repainting: 0.68 kept the face and turned it glossy,
            # while 0.74 with the LoRA lost the face again.
            base_strength -= 0.06
        strength = float(np.clip(base_strength + (params.inflation * 0.16), 0.60, 0.78))
        cn_scale = float(np.clip(0.78 - (params.inflation * 0.25), 0.45, 0.80))
        total_steps = max(1, int(params.steps))

        generator = None
        if params.seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)

        def on_step_end(pipe, step_idx, _timestep, callback_kwargs):
            if cancel_event is not None and cancel_event.is_set():
                # diffusers skips the remaining denoising steps once this is set.
                pipe._interrupt = True
            elif step_cb:
                # img2img only runs about steps * strength of the steps;
                # num_timesteps is the count actually being run.
                step_cb(step_idx + 1, pipe.num_timesteps or total_steps)
            return callback_kwargs

        check_cancel()
        if status_cb:
            status_cb("Synthesizing glossy PVC surface, seams & valve...")

        cross_attn_kwargs = {"scale": params.lora_scale} if self._loaded_lora else None

        extra_prompt_kwargs = {"prompt_2": prompt_2} if prompt_2 is not None else {}
        morphed_studio = self.pipe(
            prompt=prompt,
            **extra_prompt_kwargs,
            negative_prompt=neg_prompt,
            image=init_img,
            control_image=depth_img,
            strength=strength,
            controlnet_conditioning_scale=cn_scale,
            guidance_scale=8.0,
            num_inference_steps=total_steps,
            generator=generator,
            cross_attention_kwargs=cross_attn_kwargs,
            callback_on_step_end=on_step_end,
        ).images[0]
        check_cancel()

        final_alpha: Optional[Image.Image] = None
        if params.isolate_subject and subject_mask is not None:
            if status_cb:
                status_cb("Extracting morphed pooltoy alpha & caching layers...")
            morphed_alpha = self._extract_subject_mask(morphed_studio)
            allowed_region = self._dilate_mask(subject_mask, params.inflation)
            final_alpha = ImageChops.darker(morphed_alpha, allowed_region)
            final_alpha = final_alpha.filter(ImageFilter.GaussianBlur(radius=1.0))

        self._cache = CachedMorphLayers(
            orig_size=source_img.size,
            work_img=work_img,
            morphed_studio=morphed_studio,
            final_alpha=final_alpha,
            vinyl_style=params.vinyl_style,
        )

        return self.recomposite_cached(params.bg_mode)
