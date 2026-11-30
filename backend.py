import gc
import math
import threading
from dataclasses import dataclass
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

from upscale import Upscaler

# Pure logic lives in core.py (testable without GPU libraries); re-exported
# here so app.py and scripts can keep importing it from backend.
from core import (  # noqa: F401
    CLIP_MAX_TOKENS,
    FAMILY_LABELS,
    FAMILY_SD15,
    FAMILY_SDXL,
    SD15_DEFAULT_BASE,
    SD15_DEPTH_CONTROLNET,
    LoraInfo,
    MorphCancelled,
    MorphParams,
    build_prompts,
    check_lora_compatibility,
    check_sd15_checkpoint,
    fit_prompts,
    inspect_lora,
)


@dataclass
class CachedMorphLayers:
    orig_size: Tuple[int, int]
    work_img: Image.Image
    morphed_studio: Image.Image
    final_alpha: Optional[Image.Image]
    vinyl_style: str
    source_img: Optional[Image.Image] = None       # the full-resolution photo
    morphed_upscaled: Optional[Image.Image] = None  # filled by export_image(upscale=True)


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
        self._upscaler: Optional[Upscaler] = None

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
        # "max" slices one attention head at a time: the detail pass renders
        # SD 1.5 at 1.5x, where even 4 heads at once need ~3.5 GB.
        self.pipe.enable_attention_slicing("max")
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
            prompt, prompt_2, neg_prompt = build_prompts(params, family, None)
        else:
            chosen = lora_info.tags[len(lora_info.trigger):] if params.lora_tags is None \
                else [t for t in params.lora_tags if t not in lora_info.trigger]
            tokenizer = getattr(self.pipe, "tokenizer", None)
            prompt, prompt_2, neg_prompt = fit_prompts(
                params, family, lora_info.trigger + chosen, keep=len(lora_info.trigger),
                count_tokens=(lambda text: len(tokenizer(text).input_ids)) if tokenizer else None,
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

        shared_kwargs = dict(
            prompt=prompt,
            negative_prompt=neg_prompt,
            controlnet_conditioning_scale=cn_scale,
            guidance_scale=8.0,
            num_inference_steps=total_steps,
            cross_attention_kwargs=cross_attn_kwargs,
            callback_on_step_end=on_step_end,
        )
        if prompt_2 is not None:
            shared_kwargs["prompt_2"] = prompt_2
        morphed_studio = self.pipe(
            image=init_img,
            control_image=depth_img,
            strength=strength,
            generator=generator,
            **shared_kwargs,
        ).images[0]
        check_cancel()

        if params.detail_pass and subject_mask is not None:
            morphed_studio = self._detail_pass(
                morphed_studio, depth_img, subject_mask, params, family,
                shared_kwargs, status_cb,
            )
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
            source_img=source_img.convert("RGB"),
        )

        return self.recomposite_cached(params.bg_mode)

    def _detail_pass(
        self,
        morphed: Image.Image,
        depth_img: Image.Image,
        subject_mask: Image.Image,
        params: MorphParams,
        family: str,
        shared_kwargs: dict,
        status_cb: Optional[Callable[[str], None]],
    ) -> Image.Image:
        """Re-renders the subject's area at full model resolution and blends it
        back, so faces and details get more pixels than the whole-frame pass.

        Skipped when the subject already fills most of the frame, since zooming
        in would gain little.
        """
        region = self._dilate_mask(subject_mask, params.inflation)
        bbox = region.getbbox()
        if bbox is None:
            return morphed
        x0, y0, x1, y1 = bbox
        mx, my = int((x1 - x0) * 0.08), int((y1 - y0) * 0.08)
        x0, y0 = max(0, x0 - mx), max(0, y0 - my)
        x1, y1 = min(morphed.width, x1 + mx), min(morphed.height, y1 + my)
        crop_w, crop_h = x1 - x0, y1 - y0
        # Render the crop larger than the model's base size ("hires fix"):
        # zooming only to the base size gains nothing when the subject fills
        # most of the photo, as in a portrait. SD 1.5 uses attention slicing so
        # 1.5x fits; SDXL is kept to 1.3x for memory.
        side = int(768 * 1.5) if family == FAMILY_SD15 else int(1024 * 1.3)
        tw, th = self._fit_dimensions(Image.new("L", (crop_w, crop_h)), side)
        if tw / crop_w < 1.25:
            if status_cb:
                status_cb("Detail pass skipped: the subject already fills the frame.")
            return morphed

        if status_cb:
            status_cb("Detail pass: refining the subject at full resolution...")
        box = (x0, y0, x1, y1)
        crop_img = morphed.crop(box).resize((tw, th), Image.Resampling.LANCZOS)
        crop_depth = depth_img.crop(box).resize((tw, th), Image.Resampling.BICUBIC)
        generator = None
        if params.seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(params.seed + 1)
        try:
            refined = self.pipe(
                image=crop_img,
                control_image=crop_depth,
                strength=0.35,  # keep the composition; add detail
                generator=generator,
                **shared_kwargs,
            ).images[0]
        except torch.OutOfMemoryError:
            # Not enough GPU memory for the larger render (e.g. another app is
            # holding models): keep the normal result instead of failing.
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()
            if status_cb:
                status_cb("Detail pass skipped: not enough GPU memory. Kept the normal result.")
            return morphed
        refined = refined.resize((crop_w, crop_h), Image.Resampling.LANCZOS)
        feather = region.crop(box).filter(ImageFilter.GaussianBlur(radius=max(2, crop_w // 80)))
        out = morphed.copy()
        out.paste(refined, (x0, y0), feather)
        return out

    def export_image(
        self,
        bg_mode: str,
        upscale: bool,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> Optional[Image.Image]:
        """The selected result at the photo's full size, for saving.

        With `upscale`, the morph is enlarged 4x with Real-ESRGAN first and
        composited over the full-resolution original photo, instead of
        stretching the model-sized image. The upscaled morph is cached.
        """
        c = self._cache
        if c is None:
            return None
        if not upscale or c.source_img is None:
            return self.recomposite_cached(bg_mode)
        if max(c.orig_size) <= max(c.morphed_studio.size) * 1.3:
            return self.recomposite_cached(bg_mode)  # photo is small: nothing to gain

        if c.morphed_upscaled is None:
            if self._upscaler is None:
                self._upscaler = Upscaler(self.device, self.dtype)
            if status_cb:
                status_cb("Upscaling 4x with Real-ESRGAN...")
            c.morphed_upscaled = self._upscaler.upscale(
                c.morphed_studio, notify=status_cb or (lambda _m: None)
            )

        size = c.orig_size
        morphed = c.morphed_upscaled.resize(size, Image.Resampling.LANCZOS)
        if c.final_alpha is None:
            return morphed
        alpha_src = (
            self._build_translucent_alpha(c.morphed_studio, c.final_alpha)
            if c.vinyl_style == "translucent" and bg_mode in ("original", "transparent")
            else c.final_alpha
        )
        alpha = alpha_src.resize(size, Image.Resampling.LANCZOS)
        if bg_mode == "original":
            blur = 2.5 * size[0] / c.morphed_studio.width
            bg = c.source_img.filter(ImageFilter.GaussianBlur(radius=blur))
            return Image.composite(morphed, bg, alpha)
        if bg_mode == "studio":
            studio_alpha = c.final_alpha.resize(size, Image.Resampling.LANCZOS)
            return Image.composite(morphed, Image.new("RGB", size, (34, 36, 40)), studio_alpha)
        rgba = morphed.convert("RGBA")
        rgba.putalpha(alpha)
        return rgba
