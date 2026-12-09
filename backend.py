import ctypes
import gc
import hashlib
import math
import os
import signal
import subprocess
import sys
from collections import OrderedDict
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter
from rembg import new_session, remove
from transformers import DPTForDepthEstimation, DPTImageProcessor
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DPMSolverMultistepScheduler,
    LCMScheduler,
    StableDiffusionControlNetImg2ImgPipeline,
    StableDiffusionXLControlNetImg2ImgPipeline,
)
from diffusers.models import MultiControlNetModel

from upscale import Upscaler
import downloads

# Pure logic lives in core.py (testable without GPU libraries); re-exported
# here so app.py and scripts can keep importing it from backend.
from core import (  # noqa: F401
    CLIP_MAX_TOKENS,
    DEVICE_AUTO,
    DEVICE_CPU,
    EDGE_CONTROLNET,
    EDGE_GUIDANCE_END,
    edge_scale,
    is_furry_pet,
    is_person,
    parse_trigger_words,
    OUTPUT_SIZE_GENERATION,
    OUTPUT_SIZE_ORIGINAL,
    PREVIEW_SIDE,
    TURBO_GUIDANCE,
    TURBO_LORAS,
    TOY_SCORER,
    HAIR_TEXTS,
    HAIR_WEIGHT,
    HEAD_FRACTION,
    SKIN_FREE,
    SKIN_MIN_FACE,
    SKIN_TEXTS,
    SKIN_WEIGHT,
    TOY_LOOK_TEXTS,
    PHOTO_LOOK_TEXTS,
    TURBO_STEPS,
    controlnet_scale,
    depth_blur_radius,
    morph_strength,
    FAMILY_LABELS,
    FAMILY_SD15,
    FAMILY_SDXL,
    SD15_DEFAULT_BASE,
    SD15_DEPTH_CONTROLNET,
    SD15_EDGE_CONTROLNET,
    LoraInfo,
    MorphCancelled,
    MorphParams,
    build_prompts,
    check_lora_compatibility,
    check_sd15_checkpoint,
    fit_prompts,
    inspect_lora,
)




STUDIO_BG = (38, 40, 44)  # the grey backdrop the subject is morphed on

# The photo's cut-out. BiRefNet keeps a white puppy on a white blanket and a dark
# tabby on a dark rug whole, where isnet-general-use kept only their heads; it
# takes about 5 s on a CPU instead of 0.2 s, so each photo's mask is cached.
PHOTO_CUTOUT_MODEL = "birefnet-general"
# BiRefNet lite keeps the puppy and the tabby whole too, in half the time (3.5 s
# instead of 7 s per photo on 4 CPU cores), and a 0.2 GB download instead of
# 0.9 GB; its outlines are a little rougher (94-99% overlap with the full model's).
FAST_PHOTO_CUTOUT_MODEL = "birefnet-general-lite"
CUTOUT_AUTO, CUTOUT_BEST, CUTOUT_FAST = "auto", "best", "fast"
CUTOUT_CHOICES = (CUTOUT_AUTO, CUTOUT_BEST, CUTOUT_FAST)
FAST_CUTOUT_MAX_CPUS = 8  # Automatic uses the fast model on computers with this many threads or fewer
# The finished toy's cut-out runs on every result, against a plain grey backdrop.
RESULT_CUTOUT_MODEL = "isnet-general-use"
MASK_CACHE_SIZE = 4
# A GPU with this much memory holds the whole pipeline (a morph peaked at 11.5 GB
# on SDXL): no copy of it in RAM, which offloading builds up (about 6 GB).
WHOLE_PIPELINE_GPU_BYTES = 14 * 1024 ** 3
SCORER_DOWNLOAD = "the model that picks the best result"

# The edge guide's blur for furry pets. At sigma 1 it traced every strand of a
# shaggy coat, and an Old English sheepdog kept real-looking fur on all 4 test
# seeds; at 3 it keeps the outline, face and markings, and the sheepdog came out
# as vinyl on both seeds tried. Short-haired pets (a corgi, a white puppy, two
# tabbies) looked the same or smoother.
FUR_EDGE_SIGMA = 3.0

# Picking marks down a result with a patch of colour much more vivid than any
# of that hue on the subject in the photo: a corgi seed painted its belly bright
# red, a border collie seed took the grass's green on its chest. Those were 1.4%
# and 0.9% of the toy; good results 0-0.3%.
NEW_COLOUR_MARGIN = 0.2    # chroma (0-1) above the photo's own for that hue
NEW_COLOUR_FREE = 0.003    # this much of the toy is ignored (glints, the valve)
NEW_COLOUR_WEIGHT = 4.0    # score lost per whole toy of new colour
# Colours that changed hue from the photo at the same spot. A corgi rendered
# yellow with red patches changed hue on 4.9% of its body; six faithful seeds
# of it 0-0.5%, three of a macaw 0.2-1.9% (one with greener wing patches) and
# three of a tabby 0.4-0.7%. Picking had scored the yellow corgi highest.
HUE_CHANGE_CELL = 4        # compared on 4x4-pixel cells: the toy is puffier than the photo
HUE_CHANGE_CHROMA = 0.15   # only where both are coloured (0-1)
HUE_CHANGE_DEGREES = 20    # a turn of more than this is a change
HUE_CHANGE_REACH = 4       # cells around each spot whose photo hue also counts (a macaw's band edges move)
HUE_CHANGE_PLAIN = 0.4     # where the photo is plain, a toy this colourful (0-1) is a change
HUE_CHANGE_FREE = 0.025    # this much of the subject is ignored
HUE_CHANGE_WEIGHT = 4.0    # score lost per whole subject changed


@dataclass
class CachedMorphLayers:
    orig_size: Tuple[int, int]
    work_img: Image.Image
    morphed_studio: Image.Image
    final_alpha: Optional[Image.Image]
    vinyl_style: str
    source_img: Optional[Image.Image] = None       # the full-resolution photo
    morphed_upscaled: Optional[Image.Image] = None  # filled by export_image(upscale=True)
    output_size: str = OUTPUT_SIZE_ORIGINAL
    edge_softness: float = 1.0  # final_alpha is kept sharp; this blur is applied when compositing
    depth: Optional[np.ndarray] = None   # depth of morphed_studio, made for 3D models
    person: bool = False                 # a person: their 3D model's back is dressed like the front
    models: Dict[int, Any] = field(default_factory=dict)  # model3d.ReliefMesh by grid size


def _cutout_session(model: str):
    """A rembg session without ONNX Runtime's CPU memory pool: with it, BiRefNet
    kept 7.6 GB after one photo and 14 GB after two; without it, 1.8 GB and no
    slower."""
    try:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
    except Exception:  # an onnxruntime without SessionOptions: rembg's defaults
        return new_session(model)
    try:
        return new_session(model, sess_opts=opts)
    except TypeError:  # an older rembg without sess_opts
        return new_session(model)


def _fix_mmap_threshold() -> None:
    """Big allocations (model weights, images) get their own mapping, given back
    to the system when freed. By default glibc raises that threshold as big
    blocks are freed and then keeps them in its heap: after Free Memory,
    8 GB of an offloaded SDXL stayed with the process; with it fixed, 2.7 GB."""
    try:
        ctypes.CDLL("libc.so.6").mallopt(-3, 4 * 1024 * 1024)  # M_MMAP_THRESHOLD
    except (OSError, AttributeError):  # not glibc
        pass


_fix_mmap_threshold()


def return_memory() -> None:
    """Hands freed memory back to the system: Python and the libraries free it
    for reuse, but the C library keeps it reserved for the process."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc (musl, macOS): nothing to do
        pass


def list_devices() -> List[Tuple[str, str]]:
    """Returns (key, label) for each device a morph can run on, Automatic first."""
    devices = [(DEVICE_AUTO, "Automatic"), (DEVICE_CPU, "CPU")]
    try:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        count = 0
    for i in range(count):
        try:
            name = torch.cuda.get_device_name(i)
        except Exception:
            name = "GPU"
        devices.append((f"cuda:{i}", f"GPU {i}: {name}"))
    return devices


_device_problems: dict = {}

# A tiny half-precision operation; prints 24.0 when the GPU can run it.
_PROBE_CODE = (
    "import sys, torch\n"
    "d = sys.argv[1]\n"
    "x = torch.ones(8, device=d, dtype=torch.float16) * 2 + 1\n"
    "torch.cuda.synchronize(d)\n"
    "print(float(x.sum()))\n"
)
PROBE_TIMEOUT = 120  # seconds; a first use of a GPU can compile kernels


def _probe_in_process(device: str) -> Optional[str]:
    try:
        x = torch.ones(8, device=device, dtype=torch.float16) * 2 + 1
        torch.cuda.synchronize(device)
        float(x.sum())
        return None
    except Exception as exc:  # a GPU PyTorch can't use; the others still work
        return str(exc).splitlines()[0] if str(exc) else type(exc).__name__


def _probe_device(device: str) -> Optional[str]:
    """Runs the probe in a separate Python process: on a Radeon 610M iGPU,
    ROCm's driver crashed the whole process (SIGSEGV) instead of raising an
    error, which closed the app at startup."""
    try:
        run = subprocess.run([sys.executable, "-c", _PROBE_CODE, device],
                             capture_output=True, text=True, timeout=PROBE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return "the graphics card didn't answer a test in time"
    except OSError:  # no separate Python to run; probe here instead
        return _probe_in_process(device)
    if run.returncode == 0 and run.stdout.strip().endswith("24.0"):
        return None
    if run.returncode < 0:
        try:
            name = signal.Signals(-run.returncode).name
        except ValueError:
            name = f"signal {-run.returncode}"
        return f"the graphics driver crashed while testing this GPU ({name})"
    lines = [line for line in run.stderr.splitlines() if line.strip()]
    return lines[-1] if lines else f"the GPU test failed (exit code {run.returncode})"


def check_device(device: str) -> Optional[str]:
    """Why a device can't run morphs, or None if it can. A GPU is probed with a
    tiny half-precision operation: PyTorch can list a GPU it has no kernels
    for (e.g. the ROCm build and a Radeon 610M iGPU), which then fails every
    morph with "invalid kernel file", or crashes. The answer is cached per
    device."""
    if not device.startswith("cuda"):
        return None
    if device not in _device_problems:
        _device_problems[device] = _probe_device(device)
    return _device_problems[device]


def device_checked(device: str) -> bool:
    """Whether choosing `device` needs no GPU probe (the answers are cached)."""
    if device == DEVICE_AUTO:
        return all(k in _device_problems for k, _ in list_devices() if k.startswith("cuda"))
    return not device.startswith("cuda") or device in _device_problems


def resolve_device(device: str) -> str:
    """Turns a device key into a torch device string. Automatic picks the first
    GPU that passes check_device, else the CPU; a GPU that is not there (e.g. a
    saved setting from another machine) falls back to the CPU."""
    keys = [key for key, _ in list_devices()]
    if device == DEVICE_AUTO:
        for key in keys:
            if key.startswith("cuda") and check_device(key) is None:
                return key
        return DEVICE_CPU
    return device if device in keys else DEVICE_CPU


class InflatoEngine:
    def __init__(self, device: str = DEVICE_AUTO, low_memory: bool = False):
        self.device_choice = device
        self.low_memory = low_memory
        self.device = resolve_device(device)  # "cpu" or "cuda:<n>"
        self.dtype = self._pick_dtype()
        self.rembg_session = None  # RESULT_CUTOUT_MODEL
        self.cutout = CUTOUT_AUTO  # which photo cut-out model: see photo_cutout_model()
        self.photo_rembg_sessions: Dict[str, Any] = {}  # photo cut-out model -> session, loaded on first use
        self._photo_masks: "OrderedDict[str, Image.Image]" = OrderedDict()
        self.depth_processor: Optional[DPTImageProcessor] = None
        self.depth_model: Optional[DPTForDepthEstimation] = None
        self.pipe = None  # SDXL or SD 1.5 ControlNet img2img pipeline, per self.family
        self.family: Optional[str] = None
        self._sd15_base_loaded: Optional[str] = None
        self._loaded_lora: Optional[str] = None
        self._turbo_loaded = False  # the LCM LoRA is loaded as the "turbo" adapter
        self._default_scheduler = None  # the pipeline's own scheduler, while LCM's is in use
        self._cache: Optional[CachedMorphLayers] = None
        self._upscaler: Optional[Upscaler] = None
        self._toy_scorer = None  # (CLIP model, processor), loaded on first use
        self.download_fraction: Optional[float] = None  # while models download (0-1)
        self._scorer_thread: Optional[threading.Thread] = None  # prefetch_scorer's background download
        self._scorer_fraction: Optional[float] = None  # how far it has got (0-1)
        self._scorer_message = ""  # and its latest progress message

    @property
    def is_gpu(self) -> bool:
        return self.device.startswith("cuda")

    @property
    def gpu_id(self) -> int:
        return int(self.device.split(":")[1]) if self.is_gpu else 0

    def gpu_memory(self) -> int:
        """The GPU's total memory in bytes (0 on the CPU, or if it can't tell)."""
        if not self.is_gpu:
            return 0
        try:
            return int(torch.cuda.get_device_properties(self.gpu_id).total_memory)
        except Exception:
            return 0

    def _pick_dtype(self) -> torch.dtype:
        if self.device.startswith("cuda"):
            return torch.float16
        # SDXL in float32 needs about 14 GB of RAM; bfloat16 halves that.
        return torch.bfloat16 if self.low_memory else torch.float32

    def device_label(self) -> str:
        labels = dict(list_devices())
        name = labels.get(self.device, self.device.upper())
        return f"{name}, low memory" if self.low_memory else name

    def configure(self, device: str, low_memory: bool) -> bool:
        """Switches device or memory mode. Loaded models are freed and reload on
        the next morph. Returns True if anything changed."""
        new_device = resolve_device(device)
        if (device, low_memory) == (self.device_choice, self.low_memory) and new_device == self.device:
            return False
        self.device_choice = device
        self.low_memory = low_memory
        self.unload_models()
        self.device = new_device
        self.dtype = self._pick_dtype()
        return True

    def unload_models(self):
        was_gpu = self.is_gpu
        self.depth_processor = None
        self.depth_model = None
        if self.pipe is not None and hasattr(self.pipe, "remove_all_hooks"):
            try:  # offloading's hooks keep the models' weights alive otherwise
                self.pipe.remove_all_hooks()
            except Exception as exc:
                print(f"couldn't remove the offload hooks ({exc})")
        self.pipe = None
        self.family = None
        self._sd15_base_loaded = None
        self._loaded_lora = None
        self._turbo_loaded = False
        self._default_scheduler = None
        if self._upscaler is not None:
            self._upscaler.unload()
            self._upscaler = None
        gc.collect()
        if was_gpu:
            torch.cuda.empty_cache()
        return_memory()

    def free_memory(self) -> bool:
        """Unloads every model (the pipeline, depth, cut-outs, the pick's CLIP);
        the next morph loads them again. The result stays, for export and 3D.
        True if anything was loaded."""
        loaded = any(m is not None for m in (self.pipe, self.depth_model, self.rembg_session,
                                             self._toy_scorer, self._upscaler))
        loaded = loaded or bool(self.photo_rembg_sessions)
        self.rembg_session = None
        self.photo_rembg_sessions = {}
        self._toy_scorer = None
        self.unload_models()
        return loaded

    def models_loaded(self) -> bool:
        return self.pipe is not None

    def has_cache(self) -> bool:
        return self._cache is not None

    def clear_cache(self):
        self._cache = None

    def load_models(
        self,
        status_cb: Optional[Callable[[str], None]] = None,
        family: str = FAMILY_SDXL,
        sd15_base: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ):
        """Loads the shared models and the pipeline for `family`, downloading
        the ones not on this computer yet first (with progress in status_cb).

        Only one diffusion pipeline is kept: switching family (or SD 1.5 base
        checkpoint) frees the current one first, since both together would not
        fit in an integrated GPU's share of memory.
        """
        def notify(msg: str):
            if status_cb:
                status_cb(msg)

        self.download_models(family, sd15_base, notify, cancel_event)
        self._ensure_rembg(notify)

        self._ensure_depth_model(notify)

        wanted_base = sd15_base if family == FAMILY_SD15 else None
        if self.pipe is not None and self.family == family and self._sd15_base_loaded == wanted_base:
            return

        if self.pipe is not None:
            notify(f"Unloading {FAMILY_LABELS[self.family]} to switch models...")
            self.pipe = None
            self._loaded_lora = None
            self._turbo_loaded = False
            self._default_scheduler = None
            gc.collect()
            if self.is_gpu:
                torch.cuda.empty_cache()

        if family == FAMILY_SD15:
            self._load_sd15(notify, sd15_base)
        else:
            self._load_sdxl(notify)
        self.family = family
        self._sd15_base_loaded = wanted_base

    def missing_downloads(self, family: str = FAMILY_SDXL,
                          sd15_base: Optional[str] = None) -> List[downloads.ModelFile]:
        """The model files a morph on this device would still have to download
        (looks only at this computer's caches)."""
        if downloads.offline():
            return []
        return downloads.missing_files(downloads.needed_files(
            family, self.is_gpu, sd15_base, [RESULT_CUTOUT_MODEL, self.photo_cutout_model()]))

    def download_models(self, family: str = FAMILY_SDXL, sd15_base: Optional[str] = None,
                        notify: Callable[[str], None] = lambda _m: None,
                        cancel_event: Optional[threading.Event] = None) -> None:
        """Downloads the missing model files, reporting progress through notify.
        Without a connection it leaves them to the loaders, which say what failed."""
        self._download(self.missing_downloads(family, sd15_base), "the AI models", notify, cancel_event)

    def download_scorer(self, notify: Callable[[str], None] = lambda _m: None,
                        cancel_event: Optional[threading.Event] = None) -> bool:
        """Downloads the automatic pick's CLIP if it's missing: only picking
        between variations needs it, so the first-time setup leaves it out.
        True if it downloaded something."""
        if downloads.offline() or getattr(self, "_toy_scorer", None) is not None:
            return False
        fetched = self._wait_for_prefetch(notify, cancel_event)
        return self._download(downloads.missing_files(downloads.scorer_files()),
                              SCORER_DOWNLOAD, notify, cancel_event) or fetched

    def prefetch_scorer(self) -> None:
        """Starts downloading the picking model in the background if it's
        missing, so a run of several variations doesn't wait for it at the
        end. Call it once the first variation is generating, when the main
        models are in place. Does nothing if it's already started."""
        if (downloads.offline() or getattr(self, "_toy_scorer", None) is not None
                or getattr(self, "_scorer_thread", None) is not None):
            return

        def note(msg: str):
            self._scorer_message = msg

        def run():
            try:
                self._download(downloads.missing_files(downloads.scorer_files()), SCORER_DOWNLOAD,
                               note, None, fraction="_scorer_fraction")
            except Exception as exc:  # picking downloads it again, or reports why not
                print(f"couldn't download the picking model in the background ({exc})")

        self._scorer_thread = threading.Thread(target=run, daemon=True, name="picking-model-download")
        self._scorer_thread.start()

    def _wait_for_prefetch(self, notify: Callable[[str], None],
                           cancel_event: Optional[threading.Event]) -> bool:
        """Waits for prefetch_scorer's download, passing its progress on to
        notify and download_fraction. True if it was still downloading."""
        thread = getattr(self, "_scorer_thread", None)
        if thread is None or not thread.is_alive():
            return False
        try:
            while thread.is_alive():
                if cancel_event is not None and cancel_event.is_set():
                    raise MorphCancelled()
                if self._scorer_message:
                    self.download_fraction = self._scorer_fraction
                    notify(self._scorer_message)
                thread.join(0.25)
        finally:
            self.download_fraction = None
        return True

    def _download(self, missing: List[downloads.ModelFile], what: str, notify: Callable[[str], None],
                  cancel_event: Optional[threading.Event], fraction: str = "download_fraction") -> bool:
        """Downloads missing files with progress in notify; meanwhile the
        attribute named by fraction (download_fraction unless it's a background
        download) says how far it has got (0-1), for a progress bar."""
        if not missing:
            return False
        notify(f"Getting ready to download {what} (first time only)...")
        try:
            files = downloads.fill_sizes(missing)
        except Exception as exc:  # no connection: the loaders will report it
            print(f"couldn't look up the model downloads ({exc})")
            return False
        rate = downloads.Rate()

        def progress(done: int, total: int, _label: str):
            rate.add(done)
            setattr(self, fraction, done / total if total else 0.0)
            notify(f"Downloading {what} (first time only): "
                   f"{downloads.describe(done, total, rate.per_second())}")

        try:
            downloads.download(files, progress, cancel_event)
        except downloads.DownloadCancelled:
            raise MorphCancelled()
        finally:
            setattr(self, fraction, None)
        return True

    def _ensure_depth_model(self, notify: Callable[[str], None]):
        if self.depth_model is None:
            if not downloads.offline():  # a morph downloads it first; a 3D model of a reopened result may not have
                self._download(downloads.missing_files(downloads.depth_files()), "the depth model", notify, None)
            notify("Loading MiDaS depth estimator...")
            self.depth_processor = DPTImageProcessor.from_pretrained("Intel/dpt-hybrid-midas")
            self.depth_model = DPTForDepthEstimation.from_pretrained(
                "Intel/dpt-hybrid-midas",
                torch_dtype=self.dtype,
            ).to(self.device)

    def _raw_depth(self, image: Image.Image) -> torch.Tensor:
        """MiDaS depth (larger is nearer) at the image's size, on the device."""
        inputs = self.depth_processor(images=image, return_tensors="pt").to(
            self.device, dtype=self.dtype
        )
        with torch.no_grad():
            depth = self.depth_model(**inputs).predicted_depth
        return torch.nn.functional.interpolate(
            depth.unsqueeze(1).float(),
            size=(image.height, image.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    def toy_model(self, status_cb: Optional[Callable[[str], None]] = None,
                  max_side: Optional[int] = None):
        """A 3D relief model (model3d.ReliefMesh) of the selected result, built
        from its depth and cut-out, `max_side` cells along its longer side (a
        smaller model for phones). Kept with the result. None without one."""
        import model3d

        c = self._cache
        if c is None:
            return None
        max_side = max_side or model3d.MESH_MAX_SIDE
        if max_side not in c.models:
            notify = status_cb or (lambda _m: None)
            if c.depth is None:
                self._ensure_depth_model(notify)
                notify("Measuring the toy's depth...")
                c.depth = self._raw_depth(c.morphed_studio.convert("RGB")).cpu().numpy()
            notify("Building the 3D model...")
            person = getattr(c, "person", False)  # a result saved before 0.6.3 has none
            face = self._result_face(c) if person else None
            relief = model3d.build_relief(c.morphed_studio, c.final_alpha, c.depth,
                                          max_side=max_side, person=person, face=face)
            c.models[max_side] = model3d.relief_mesh(relief)
        return c.models[max_side]

    def _result_face(self, c: CachedMorphLayers) -> Optional[Tuple[int, int, int, int]]:
        """The face's box in the result's pixels, found in the photo: on the toy
        the detector took a round valve for a face."""
        face = self._detect_face(c.work_img)
        if face is None:
            return None
        sx = c.morphed_studio.width / float(c.work_img.width)
        sy = c.morphed_studio.height / float(c.work_img.height)
        return (round(face[0] * sx), round(face[1] * sy), round(face[2] * sx), round(face[3] * sy))

    def _ensure_rembg(self, notify: Callable[[str], None]):
        if self.rembg_session is None:
            notify(f"Loading rembg subject isolation model ({RESULT_CUTOUT_MODEL})...")
            self.rembg_session = _cutout_session(RESULT_CUTOUT_MODEL)

    def photo_cutout_model(self) -> str:
        """The model that cuts out photos: the full BiRefNet, or its lite version
        when chosen, or with Automatic on a computer with few CPU threads."""
        if self.cutout == CUTOUT_FAST:
            return FAST_PHOTO_CUTOUT_MODEL
        if self.cutout == CUTOUT_AUTO and (os.cpu_count() or 1) <= FAST_CUTOUT_MAX_CPUS:
            return FAST_PHOTO_CUTOUT_MODEL
        return PHOTO_CUTOUT_MODEL

    def photo_subject_mask(
        self, image: Image.Image, notify: Callable[[str], None] = lambda _msg: None
    ) -> Image.Image:
        """The photo's cut-out by photo_cutout_model(), remembered for the last
        few photos, so variations and re-morphs of one photo pay for it once."""
        image = image.convert("RGB")
        model = self.photo_cutout_model()
        key = f"{model}:{image.size}:{hashlib.sha1(image.tobytes()).hexdigest()}"
        cached = self._photo_masks.get(key)
        if cached is not None:
            self._photo_masks.move_to_end(key)
            return cached.copy()
        session = self.photo_rembg_sessions.get(model)
        if session is None:
            size = "0.2 GB" if model == FAST_PHOTO_CUTOUT_MODEL else "0.9 GB"
            notify(f"Loading the photo cut-out model ({model}; the first time downloads {size})...")
            try:
                session = _cutout_session(model)
            except Exception as exc:  # an old rembg without it, or no network
                print(f"{model} unavailable ({exc}); using {RESULT_CUTOUT_MODEL}")
                self._ensure_rembg(notify)
                session = self.rembg_session
            self.photo_rembg_sessions[model] = session
        notify("Isolating human/animal silhouette with rembg...")
        mask = self._extract_subject_mask(image, session)
        self._photo_masks[key] = mask
        while len(self._photo_masks) > MASK_CACHE_SIZE:
            self._photo_masks.popitem(last=False)
        return mask.copy()

    def compute_subject_mask(
        self, image: Image.Image, status_cb: Optional[Callable[[str], None]] = None
    ) -> Image.Image:
        """The cut-out mask rembg makes for a photo, at the photo's own size, so
        it can be shown and touched up before morphing."""
        return self.photo_subject_mask(image, status_cb or (lambda _msg: None))

    def _clip_sims(self, images: List[Image.Image], texts: List[str]):
        """Cosine similarities (images x texts) from CLIP on the CPU, so scoring
        doesn't compete with SDXL for GPU memory."""
        from transformers import CLIPModel, CLIPProcessor

        if self._toy_scorer is None:
            self._toy_scorer = (CLIPModel.from_pretrained(TOY_SCORER).eval(),
                                CLIPProcessor.from_pretrained(TOY_SCORER))
        model, processor = self._toy_scorer
        inputs = processor(text=texts, images=[im.convert("RGB") for im in images],
                           return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model(**inputs)
        return out.logits_per_image / model.logit_scale.exp()

    def toy_scores(
        self, images: List[Image.Image], source: Optional[Image.Image] = None,
        keep_hair: bool = False, check_colours: bool = False,
        subject_mask: Optional[Image.Image] = None,
        studio: Optional[List[Image.Image]] = None,
        status_cb: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[float]:
        """How good each result is compared with the others (higher is better):
        how toy-like it looks; with keep_hair (for a person), whether they kept
        their hair if the photo shows it, and their skin tone if the photo shows
        their face large enough; with check_colours, whether it added a patch
        of colour the photo doesn't have (on the subject: subject_mask when the
        user painted one). studio holds each result on the studio grey
        (CachedMorphLayers.morphed_studio): the colour checks need it, as a result
        on the photo or a colour background would count that as toy. The values
        only mean something relative to each other. The first time, it
        downloads its CLIP model, with progress in status_cb; it unloads it
        afterwards (1.6 GB of RAM, and a few seconds to load again)."""
        if self.download_scorer(status_cb or (lambda _m: None), cancel_event) and status_cb:
            status_cb("Picking the most toy-like result...")
        try:
            return self._toy_scores(images, source, keep_hair, check_colours, subject_mask, studio)
        finally:
            if getattr(self, "_toy_scorer", None) is not None:
                self._toy_scorer = None
                return_memory()

    def _toy_scores(self, images: List[Image.Image], source: Optional[Image.Image], keep_hair: bool,
                    check_colours: bool, subject_mask: Optional[Image.Image],
                    studio: Optional[List[Image.Image]]) -> List[float]:
        sims = self._clip_sims(images, TOY_LOOK_TEXTS + PHOTO_LOOK_TEXTS)
        toy = sims[:, :len(TOY_LOOK_TEXTS)].mean(dim=-1)
        photo = sims[:, len(TOY_LOOK_TEXTS):].max(dim=-1).values
        scores = (toy - photo).tolist()
        if keep_hair and source is not None:
            def head(im: Image.Image) -> Image.Image:
                return im.crop((0, 0, im.width, max(1, int(im.height * HEAD_FRACTION))))

            heads = self._clip_sims([head(source)] + [head(im) for im in images], HAIR_TEXTS)
            hair = (heads[:, 0] - heads[:, 1]).tolist()
            if hair[0] > 0:  # the photo shows hair, not a hat
                scores = [s + HAIR_WEIGHT * h for s, h in zip(scores, hair[1:])]
            changed = self.skin_tone_changes(images, source)
            scores = [s - SKIN_WEIGHT * max(0.0, c - SKIN_FREE) for s, c in zip(scores, changed)]
        if check_colours and source is not None:
            toys = studio if studio is not None else images
            new = self.new_colour_fractions(toys, source, subject_mask)
            scores = [s - NEW_COLOUR_WEIGHT * max(0.0, f - NEW_COLOUR_FREE)
                      for s, f in zip(scores, new)]
            if not keep_hair:  # tuned on animals; people have the skin tone check
                turned = self.hue_change_fractions(toys, source, subject_mask)
                scores = [s - HUE_CHANGE_WEIGHT * max(0.0, f - HUE_CHANGE_FREE)
                          for s, f in zip(scores, turned)]
        return scores

    def skin_tone_changes(self, images: List[Image.Image], source: Image.Image) -> List[float]:
        """For each result, how far its face's skin tone reads from the photo's
        (CLIP, darker vs lighter skin); zeros when the photo shows no face, or
        one too small to judge."""
        photo = source.convert("RGB").resize(images[0].size, Image.Resampling.LANCZOS)
        face = self._detect_face(photo)
        if face is None or face[2] - face[0] < SKIN_MIN_FACE * photo.width:
            return [0.0] * len(images)
        pad = int(0.15 * (face[2] - face[0]))
        box = (max(0, face[0] - pad), max(0, face[1] - pad),
               min(photo.width, face[2] + pad), min(photo.height, face[3] + pad))
        crops = [photo.crop(box)] + [im.convert("RGB").resize(photo.size).crop(box) for im in images]
        sims = self._clip_sims(crops, SKIN_TEXTS)
        tone = (sims[:, 0] - sims[:, 1]).tolist()
        return [abs(t - tone[0]) for t in tone[1:]]

    @staticmethod
    def _hue_chroma(image: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """Each pixel's hue bin (36 of 10 degrees) and chroma (0-1)."""
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        chroma = (rgb.max(axis=2) - rgb.min(axis=2)) / 255.0
        hue = np.asarray(image.convert("HSV"))[..., 0].astype(np.int32)
        return (hue * 36) // 256, chroma

    def new_colour_fractions(
        self, images: List[Image.Image], source: Image.Image,
        subject_mask: Optional[Image.Image] = None,
    ) -> List[float]:
        """For each result, the share of the toy painted much more vividly than
        any colour of that hue on the subject in the photo. Chroma, not just hue:
        the corgi's photo had reddish fur already, and the collie's white fur a
        green cast from the grass; the new patches were far more vivid. The
        subject is subject_mask, the mask the user painted, if given; otherwise
        the photo's cut-out."""
        # Resized like the morph's working image, so the cut-out is the cached one.
        photo = source.convert("RGB").resize(images[0].size, Image.Resampling.LANCZOS)
        if subject_mask is not None:
            mask = subject_mask.convert("L").resize(photo.size, Image.Resampling.BILINEAR)
        else:
            mask = self.photo_subject_mask(photo)
        inside = np.asarray(mask) > 128
        bins, chroma = self._hue_chroma(photo)
        top = np.zeros(36)
        for b in range(36):
            values = chroma[inside & (bins == b)]
            if values.size > 50:
                top[b] = np.percentile(values, 98)
        ceiling = np.maximum.reduce([np.roll(top, k) for k in (-1, 0, 1)])  # +-10 degrees
        fractions = []
        for im in images:
            im = im.convert("RGB").resize(images[0].size)
            rgb = np.asarray(im, dtype=np.int16)
            toy = np.abs(rgb - np.array(STUDIO_BG, dtype=np.int16)).sum(axis=2) > 36
            b, c = self._hue_chroma(im)
            new = toy & (c > ceiling[b] + NEW_COLOUR_MARGIN) & (c > 0.3)
            fractions.append(float(new.sum()) / max(1, int(toy.sum())))
        return fractions

    def hue_change_fractions(
        self, images: List[Image.Image], source: Image.Image,
        subject_mask: Optional[Image.Image] = None,
    ) -> List[float]:
        """For each result, the share of the subject whose colour changed hue
        from the photo at the same spot (the toy keeps the photo's layout).
        new_colour_fractions misses a corgi turned yellow with dull red patches:
        no colour there is more vivid than its orange fur, only different. Both
        images are compared coarsely, as the toy is puffier than the photo, and
        only where both are coloured: white fur turning cream isn't a change."""
        size = (max(1, images[0].width // HUE_CHANGE_CELL), max(1, images[0].height // HUE_CHANGE_CELL))
        full = source.convert("RGB").resize(images[0].size, Image.Resampling.LANCZOS)
        if subject_mask is not None:
            mask = subject_mask.convert("L").resize(size, Image.Resampling.BILINEAR)
        else:
            mask = self.photo_subject_mask(full).resize(size, Image.Resampling.BILINEAR)
        inside = np.asarray(mask) > 200  # well inside the subject: its edges move when puffed
        if not inside.any():
            return [0.0] * len(images)

        def hue_chroma(im: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
            rgb = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BOX), dtype=np.float32) / 255
            hue = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BOX).convert("HSV"))[..., 0]
            return hue.astype(np.float32) * (360.0 / 256), rgb.max(axis=2) - rgb.min(axis=2)

        photo_hue, photo_chroma = hue_chroma(full)
        coloured = photo_chroma > HUE_CHANGE_CHROMA
        # A colour counts as changed only if no coloured photo cell nearby had
        # that hue: puffing moves the edges between a macaw's colour bands.
        r = HUE_CHANGE_REACH
        h, w = photo_hue.shape
        pad_hue = np.pad(np.where(coloured, photo_hue, np.nan), r, constant_values=np.nan)
        fractions = []
        for im in images:
            hue, chroma = hue_chroma(im)
            nearest = np.full((h, w), 180.0, dtype=np.float32)
            for dy in range(2 * r + 1):
                for dx in range(2 * r + 1):
                    near = pad_hue[dy:dy + h, dx:dx + w]
                    turn = np.abs((hue - near + 180) % 360 - 180)
                    nearest = np.fmin(nearest, np.where(np.isnan(turn), 180.0, turn))
            # Plain in the photo (white, grey, black) and vivid in the toy counts
            # too: a white chest turned red has a hue the photo's orange fur has
            # elsewhere, so the new-colour check alone passes it.
            changed = (inside & (chroma > HUE_CHANGE_CHROMA) & (nearest > HUE_CHANGE_DEGREES)
                       & (coloured | (chroma > HUE_CHANGE_PLAIN)))
            fractions.append(float(changed.sum()) / float(inside.sum()))
        return fractions

    def _use_adapters(self, turbo: bool, lora_scale: float):
        """Turns the loaded LoRAs on or off for this render: the pooltoy LoRA
        ("user") at its strength and the LCM LoRA ("turbo"), with LCM's
        scheduler while Turbo is on."""
        names, weights = [], []
        if self._loaded_lora:
            names.append("user")
            weights.append(lora_scale)
        if turbo:
            names.append("turbo")
            weights.append(1.0)
        if names:
            self.pipe.enable_lora()
            self.pipe.set_adapters(names, adapter_weights=weights)
        elif self._turbo_loaded:
            self.pipe.disable_lora()
        if turbo and self._default_scheduler is None:
            self._default_scheduler = self.pipe.scheduler
            self.pipe.scheduler = LCMScheduler.from_config(self._default_scheduler.config)
        elif not turbo and self._default_scheduler is not None:
            self.pipe.scheduler = self._default_scheduler
            self._default_scheduler = None

    def _place_pipeline(self):
        """Moves the loaded pipeline onto the chosen device."""
        if self.is_gpu:
            # Offloading keeps only the running part of the pipeline on the GPU;
            # low memory mode offloads layer by layer (slower, least VRAM). A
            # GPU with room for all of it keeps it there: a little faster, and
            # no copy in RAM.
            if self.low_memory:
                self.pipe.enable_sequential_cpu_offload(gpu_id=self.gpu_id)
            elif self.gpu_memory() >= WHOLE_PIPELINE_GPU_BYTES:
                self.pipe.to(self.device)
            else:
                self.pipe.enable_model_cpu_offload(gpu_id=self.gpu_id)
        else:
            self.pipe.to("cpu")

    def _load_sd15(self, notify: Callable[[str], None], base_path: Optional[str]):
        notify("Loading SD 1.5 depth and edge ControlNets...")

        def load_controlnet(repo: str) -> ControlNetModel:
            try:
                return ControlNetModel.from_pretrained(
                    repo, torch_dtype=self.dtype, use_safetensors=True,
                    variant="fp16" if self.is_gpu else None,
                )
            except (OSError, ValueError):
                return ControlNetModel.from_pretrained(
                    repo, torch_dtype=self.dtype, use_safetensors=True
                )

        controlnet = MultiControlNetModel(
            [load_controlnet(SD15_DEPTH_CONTROLNET), load_controlnet(SD15_EDGE_CONTROLNET)]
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
                use_safetensors=True, variant="fp16" if self.is_gpu else None,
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
        # The pipeline doesn't reach into MultiControlNetModel: without this the
        # ControlNets ran full attention and needed 13.7 GB instead of 3.3 GB.
        for net in getattr(self.pipe.controlnet, "nets", []):
            net.set_attention_slice("max")
        self.pipe.vae.enable_tiling()
        self._place_pipeline()

    def _load_sdxl(self, notify: Callable[[str], None]):
        notify("Loading SDXL depth and edge ControlNets & FP16 VAE...")
        depth_controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-depth-sdxl-1.0-small",
            torch_dtype=self.dtype,
            use_safetensors=True,
        )
        edge_controlnet = ControlNetModel.from_pretrained(
            EDGE_CONTROLNET,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )
        controlnet = MultiControlNetModel([depth_controlnet, edge_controlnet])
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
            variant="fp16" if self.is_gpu else None,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config, use_karras_sigmas=True
        )

        if self.is_gpu:
            # Pipeline-level enable_vae_tiling() was removed in newer diffusers.
            self.pipe.vae.enable_tiling()
        self._place_pipeline()

    @staticmethod
    def _fit_dimensions(img: Image.Image, side: int) -> Tuple[int, int]:
        """Scales to about side x side pixels in total, in multiples of 64."""
        w, h = img.size
        scale = math.sqrt((side * side) / (w * h))
        floor = side // 2
        new_w = max(floor, int(round((w * scale) / 64.0)) * 64)
        new_h = max(floor, int(round((h * scale) / 64.0)) * 64)
        return new_w, new_h

    def _extract_subject_mask(self, image: Image.Image, session=None) -> Image.Image:
        mask = remove(
            image,
            session=session or self.rembg_session,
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
    def _guard_alpha(
        morphed_alpha: Image.Image, subject_mask: Image.Image, morphed: Image.Image
    ) -> Image.Image:
        """rembg on the finished toy sometimes misses pale vinyl against the grey
        backdrop (a corgi draft kept only its head; a bride's skirt came out in
        ragged pieces). The morph keeps the subject's shape, so the subject's own
        outline, shrunk slightly, is added back wherever the toy was painted.
        Where the render left plain backdrop inside the outline (a grey patch by a
        cat's shoulder), it stays out."""
        size = morphed_alpha.size
        k = max(3, min(size) // 80) | 1  # an odd filter size, ~1% of the image
        core_region = np.asarray(
            subject_mask.convert("L").resize(size).filter(ImageFilter.MinFilter(k))) > 128
        rgb = np.asarray(morphed.convert("RGB").resize(size), dtype=np.int16)
        painted = np.abs(rgb - np.array(STUDIO_BG, dtype=np.int16)).sum(axis=2) > 36
        add = Image.fromarray((core_region & painted).astype(np.uint8) * 255)
        return ImageChops.lighter(morphed_alpha.convert("L"), add)

    @staticmethod
    def _thickest_point(arr: np.ndarray, dist: np.ndarray, lo: float, hi: float) -> Tuple[int, int]:
        """The point deepest inside the outline between lo and hi of its height."""
        ys = np.where(arr.any(axis=1))[0]
        y0, h = ys.min(), ys.max() - ys.min()
        band = np.zeros_like(arr)
        band[y0 + int(h * lo): y0 + int(h * hi) + 1] = True
        d = np.where(band & arr, dist, 0)
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        return int(x), int(y)

    @staticmethod
    def _detect_face(image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        """The box (x0, y0, x1, y1) of the largest frontal face in the photo, or
        None. scikit-image's LBP face cascade: about 0.2 s, found the face in
        each test portrait and none in the pet photos."""
        try:
            from skimage import data
            from skimage.feature import Cascade

            scale = min(1.0, 512 / max(image.size))
            small = image.convert("L").resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))))
            faces = Cascade(data.lbp_frontal_face_cascade_filename()).detect_multi_scale(
                img=np.asarray(small, dtype=np.float64) / 255.0, scale_factor=1.2, step_ratio=1,
                min_size=(24, 24), max_size=small.size, min_neighbor_number=4)
        except Exception:  # face finding only refines valve placement
            return None
        if not faces:
            return None
        big = max(faces, key=lambda f: f["width"])
        # The cascade finds a face at several sizes; the union of those around
        # the largest covers the whole face.
        boxes = [(f["c"], f["r"], f["c"] + f["width"], f["r"] + f["height"]) for f in faces
                 if big["c"] <= f["c"] + f["width"] / 2 <= big["c"] + big["width"]
                 and big["r"] <= f["r"] + f["height"] / 2 <= big["r"] + big["height"]]
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        return tuple(int(round(v / scale)) for v in (x0, y0, x1, y1))

    @staticmethod
    def _person_chest(arr: np.ndarray, dist: np.ndarray,
                      face: Optional[Tuple[int, int, int, int]]) -> Tuple[int, int]:
        """The middle of a person's chest: the thickest part between a third and
        half of the way down; in a head-and-shoulders photo that is the face, so
        then below it, on the shoulders if the chest is out of the picture."""
        cx, cy = InflatoEngine._thickest_point(arr, dist, 0.33, 0.50)
        if face is not None:
            _x0, y0, _x1, y1 = face
            height = y1 - y0
            if cy < y1 + 0.25 * height:
                ys = np.where(arr.any(axis=1))[0]
                lowest = int(ys.max() - 0.04 * (ys.max() - ys.min()))
                cy = int(min(y1 + 0.5 * height, lowest))
                cx = int(np.argmax(np.where(arr[cy], dist[cy], 0)))
        return cx, cy

    @staticmethod
    def _find_auto_valve_point(mask: Image.Image, person: bool = False,
                               face: Optional[Tuple[int, int, int, int]] = None) -> Tuple[int, int]:
        """Where the valve goes by default.

        People: the side of the chest. Their outline includes whatever they
        hold, usually in front of the lap or belly (a guitar got the valve);
        the chest is the thickest part between a third and half of the way
        down, which a guitar neck or hands are not.
        With the box of their face, never on the face: in a close-up portrait
        the "chest" band was the face, and the valve sat over an eye.
        Animals: low on the flank, unless that is a thin part (a bird's legs),
        then the thickest part of the lower body.
        """
        from scipy.ndimage import distance_transform_edt  # a scikit-image dependency

        arr = np.array(mask) > 128
        ys, xs = np.where(arr)
        if len(xs) == 0:
            return int(mask.width * 0.72), int(mask.height * 0.74)
        dist = distance_transform_edt(arr)
        if person:
            cx, cy = InflatoEngine._person_chest(arr, dist, face)
            row = np.where(dist[cy] >= 0.6 * dist[cy, cx])[0]
            right = row[row >= cx]
            x = int(cx + (right.max() - cx) * 0.6) if len(right) else cx
            return x, cy

        y_min, y_max = ys.min(), ys.max()
        target_y = int(y_min + (y_max - y_min) * 0.70)
        row_xs = np.where(arr[target_y])[0]
        if len(row_xs) > 0:
            point = (int(row_xs.min() + (row_xs.max() - row_xs.min()) * 0.68), target_y)
        else:
            point = (int(xs.mean()), int(ys.mean()))
        if dist[point[1], point[0]] < 0.35 * dist.max():
            return InflatoEngine._thickest_point(arr, dist, 0.55, 0.85)
        return point

    @staticmethod
    def _find_auto_second_valve_point(mask: Image.Image, person: bool = False,
                                      face: Optional[Tuple[int, int, int, int]] = None) -> Tuple[int, int]:
        """Where a second valve goes by default: for people the other side of
        the chest; for animals mid-body on the other side from the first."""
        arr = np.array(mask) > 128
        ys, xs = np.where(arr)
        if len(xs) == 0:
            return int(mask.width * 0.32), int(mask.height * 0.36)
        if person:
            from scipy.ndimage import distance_transform_edt

            dist = distance_transform_edt(arr)
            cx, cy = InflatoEngine._person_chest(arr, dist, face)
            row = np.where(dist[cy] >= 0.6 * dist[cy, cx])[0]
            left = row[row <= cx]
            x = int(cx - (cx - left.min()) * 0.6) if len(left) else cx
            return x, cy
        y_min, y_max = ys.min(), ys.max()
        # Mid-body: at 0.40 a corgi's second valve (its ears make the outline
        # tall) sat on its chin, where a stem melted into the face.
        target_y = int(y_min + (y_max - y_min) * 0.52)
        row_xs = np.where(arr[target_y])[0]
        if len(row_xs) > 0:
            return int(row_xs.min() + (row_xs.max() - row_xs.min()) * 0.30), target_y
        return int(xs.mean()), int(ys.mean())

    def _valve_points(
        self, params: MorphParams, subject_mask: Optional[Image.Image], size: Tuple[int, int],
        image: Optional[Image.Image] = None,
    ) -> List[Tuple[int, int]]:
        """Pixel positions of the valves to draw (none for the no-valve design).
        `image` is the photo at `size`, for finding a person's face."""
        if params.valve_style == "none":
            return []
        w, h = size
        person = is_person(params)
        face = None
        if person and not params.manual_valve and subject_mask is not None and image is not None:
            face = self._detect_face(image)
        if params.manual_valve:
            first = (int(params.valve_xy[0] * w), int(params.valve_xy[1] * h))
        elif subject_mask is not None:
            first = self._find_auto_valve_point(subject_mask, person=person, face=face)
        else:
            first = (int(0.73 * w), int(0.74 * h))
        points = [first]
        if params.extra_valve:
            if params.manual_valve:
                points.append((int(params.valve2_xy[0] * w), int(params.valve2_xy[1] * h)))
            elif subject_mask is not None:
                points.append(self._find_auto_second_valve_point(subject_mask, person=person, face=face))
            else:
                points.append((int(0.32 * w), int(0.36 * h)))
        return points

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
        valve_points: List[Tuple[int, int]],
        valve_style: str = "classic",
    ) -> Image.Image:
        depth = self._raw_depth(subject_on_studio)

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

        depth_img = depth_img.filter(ImageFilter.GaussianBlur(radius=depth_blur_radius(inflation)))

        r = int(min(subject_on_studio.width, subject_on_studio.height) * 0.048)
        draw = ImageDraw.Draw(depth_img)
        for vx, vy in valve_points:
            # A raised bump for the valve: a tall one for a stem, a low ring for a
            # flat screw cap, a round plug otherwise.
            if valve_style == "stem":
                draw.ellipse((vx - r // 2, vy - int(r * 1.3), vx + r // 2, vy + r // 2), fill=240)
                draw.ellipse((vx - r // 3, vy - int(r * 1.2), vx + r // 3, vy - r // 2), fill=255)
            elif valve_style == "boston":
                draw.ellipse((vx - int(r * 1.2), vy - int(r * 1.2), vx + int(r * 1.2), vy + int(r * 1.2)), fill=222)
                draw.ellipse((vx - r // 2, vy - r // 2, vx + r // 2, vy + r // 2), fill=232)
            else:
                draw.ellipse((vx - r, vy - r, vx + r, vy + r), fill=228)
                draw.ellipse((vx - r // 3, vy - r // 3, vx + r // 3, vy + r // 3), fill=252)

        return Image.merge("RGB", (depth_img, depth_img, depth_img))

    @staticmethod
    def _edge_map(image: Image.Image, mask: Optional[Image.Image], sigma: float = 1.0) -> Image.Image:
        """Canny edges of the subject (its outline, face and hair) for the edge ControlNet."""
        from skimage.feature import canny  # a rembg dependency

        gray = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
        # sigma 1 matches OpenCV's Canny(60, 140) after a 5x5 blur, which the
        # tuning used: on people, sparser maps (sigma 2) lost curly hair, and
        # the hat came back. Furry pets use FUR_EDGE_SIGMA.
        edges = canny(gray, sigma=sigma, low_threshold=0.18, high_threshold=0.42)
        if mask is not None:  # the subject only, not the studio background
            near = np.asarray(mask.convert("L").filter(ImageFilter.MaxFilter(9))) > 64
            edges &= near
        return Image.fromarray(edges.astype(np.uint8) * 255).convert("RGB")

    @staticmethod
    def _valve_shapes(valve_px: Tuple[int, int], style: str, size: Tuple[int, int]):
        """The valve's parts as (kind, box) pairs, shared by the painted guide
        and its outline in the edge map. kind is "ellipse" or "rect"."""
        vx, vy = valve_px
        r = int(min(size) * 0.05)
        if style == "stem":
            # A clear tube standing up from a round base, with its cap on top.
            return [
                ("ellipse", (vx - int(r * 0.9), vy - int(r * 0.45), vx + int(r * 0.9), vy + int(r * 0.65))),
                ("rect", (vx - int(r * 0.4), vy - int(r * 1.9), vx + int(r * 0.4), vy)),
                ("ellipse", (vx - int(r * 0.55), vy - int(r * 2.3), vx + int(r * 0.55), vy - int(r * 1.65))),
            ]
        if style == "boston":
            # A wide flat ring with a screw cap in the middle.
            R = int(r * 1.3)
            c = int(R * 0.6)
            return [("ellipse", (vx - R, vy - R, vx + R, vy + R)),
                    ("ellipse", (vx - c, vy - c, vx + c, vy + c))]
        rs = max(6, int(r * 0.38))
        return [("ellipse", (vx - r, vy - r, vx + r, vy + r)),
                ("ellipse", (vx - rs, vy - rs, vx + rs, vy + rs))]

    @classmethod
    def _draw_valve_edges(cls, edge_img: Image.Image, valve_px: Tuple[int, int], style: str) -> Image.Image:
        out = edge_img.copy()
        draw = ImageDraw.Draw(out)
        for kind, box in cls._valve_shapes(valve_px, style, out.size):
            # Clear the photo's own edges inside the part, then outline it.
            if kind == "rect":
                draw.rounded_rectangle(box, radius=max(2, (box[2] - box[0]) // 2), fill=(0, 0, 0))
                draw.rounded_rectangle(box, radius=max(2, (box[2] - box[0]) // 2), outline=(255, 255, 255), width=2)
            else:
                draw.ellipse(box, fill=(0, 0, 0))
                draw.ellipse(box, outline=(255, 255, 255), width=2)
        if style == "classic":  # the plug's highlight arc
            (x0, y0, x1, y1) = cls._valve_shapes(valve_px, style, out.size)[0][1]
            r = (x1 - x0) // 2
            vx, vy = valve_px
            draw.arc((vx - int(r * 0.5), vy - int(r * 0.6), vx + int(r * 1.4), vy + int(r * 0.9)),
                     start=15, end=195, fill=(255, 255, 255), width=2)
        return out

    @staticmethod
    def _stamp_valve_guide(
        image: Image.Image, valve_px: Tuple[int, int], style: str = "classic"
    ) -> Image.Image:
        """Paints a faint valve of the chosen design where it should go, so the
        model renders one there."""
        base = image.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        vx, vy = valve_px
        r = int(min(base.width, base.height) * 0.05)
        clear = (235, 242, 248, 125)
        rim = (255, 255, 255, 195)
        shine = (255, 255, 255, 230)

        if style == "stem":
            # Bolder than the plug: a thin tube vanished at 8 Turbo steps.
            base_box, tube_box, cap_box = [b for _k, b in InflatoEngine._valve_shapes(valve_px, style, base.size)]
            draw.ellipse(base_box, fill=(225, 235, 245, 170), outline=rim, width=3)
            draw.rounded_rectangle(tube_box, radius=max(2, (tube_box[2] - tube_box[0]) // 2),
                                   fill=(230, 238, 246, 205), outline=shine, width=3)
            draw.ellipse(cap_box, fill=(205, 218, 232, 225), outline=shine, width=3)
        elif style == "boston":
            ring_box, cap_box = [b for _k, b in InflatoEngine._valve_shapes(valve_px, style, base.size)]
            draw.ellipse(ring_box, fill=(225, 235, 245, 165), outline=(150, 160, 172, 220), width=4)
            draw.ellipse(cap_box, fill=(205, 218, 232, 215), outline=shine, width=3)
            R = (cap_box[2] - cap_box[0]) // 2
            for k in range(6):  # grip ridges on the cap
                a = k * math.pi / 3
                draw.line((vx + math.cos(a) * R * 0.45, vy + math.sin(a) * R * 0.45,
                           vx + math.cos(a) * R * 0.9, vy + math.sin(a) * R * 0.9),
                          fill=(150, 160, 172, 220), width=2)
        else:
            draw.ellipse((vx - r, vy - r, vx + r, vy + r), fill=clear, outline=rim, width=3)
            draw.arc(
                (vx - int(r * 0.5), vy - int(r * 0.6), vx + int(r * 1.4), vy + int(r * 0.9)),
                start=15, end=195, fill=(240, 245, 250, 175), width=4,
            )
            r_stem = max(6, int(r * 0.38))
            draw.ellipse(
                (vx - r_stem, vy - r_stem, vx + r_stem, vy + r_stem),
                fill=(215, 225, 235, 185), outline=shine, width=2,
            )
            draw.ellipse((vx - r_stem // 2, vy - r_stem // 2, vx - 1, vy - 1), fill=shine)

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

    @staticmethod
    def _soft_alpha(c: CachedMorphLayers) -> Optional[Image.Image]:
        """The cut-out with its edge softened by the chosen edge softness."""
        if c.final_alpha is None:
            return None
        if c.edge_softness <= 0:
            return c.final_alpha
        return c.final_alpha.filter(ImageFilter.GaussianBlur(radius=c.edge_softness))

    def recomposite_cached(
        self,
        bg_mode: str,
        output_size: Optional[str] = None,
        edge_softness: Optional[float] = None,
    ) -> Optional[Image.Image]:
        """Instantly re-composites the last morphed pooltoy onto a new background
        (or at a new output size or edge softness) without re-running SDXL.
        A given output_size or edge_softness is remembered for later calls."""
        if self._cache is None:
            return None

        c = self._cache
        if output_size is not None:
            c.output_size = output_size
        if edge_softness is not None:
            c.edge_softness = max(0.0, float(edge_softness))
        out_size = c.morphed_studio.size if c.output_size == OUTPUT_SIZE_GENERATION else c.orig_size

        def finish(img: Image.Image) -> Image.Image:
            if img.size == out_size:
                return img
            return img.resize(out_size, Image.Resampling.LANCZOS)

        solid_alpha = self._soft_alpha(c)
        if solid_alpha is None:
            return finish(c.morphed_studio)

        effective_alpha = (
            self._build_translucent_alpha(c.morphed_studio, solid_alpha)
            if c.vinyl_style == "translucent" and bg_mode in ("original", "transparent")
            else solid_alpha
        )

        if bg_mode == "original":
            bg_clean = c.work_img.filter(ImageFilter.GaussianBlur(radius=2.5))
            return finish(Image.composite(c.morphed_studio, bg_clean, effective_alpha))

        if bg_mode == "studio":
            clean_studio = Image.new("RGB", c.morphed_studio.size, (34, 36, 40))
            return finish(Image.composite(c.morphed_studio, clean_studio, solid_alpha))

        rgba_out = c.morphed_studio.convert("RGBA")
        rgba_out.putalpha(effective_alpha)
        return finish(rgba_out)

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

        self.load_models(status_cb=status_cb, family=family, sd15_base=params.sd15_base,
                         cancel_event=cancel_event)
        check_cancel()

        # Quick Preview drafts always render with Turbo.
        turbo = params.turbo or params.preview

        # LoRAs are named adapters so the pooltoy LoRA and Turbo's LCM LoRA can
        # be used together, each at its own strength.
        if params.lora_path != self._loaded_lora:
            if self._loaded_lora is not None:
                self.pipe.delete_adapters("user")
                self._loaded_lora = None
            if params.lora_path:
                if status_cb:
                    status_cb("Loading custom LoRA weights...")
                self.pipe.load_lora_weights(params.lora_path, adapter_name="user")
                self._loaded_lora = params.lora_path
        if turbo and not self._turbo_loaded:
            if status_cb:
                status_cb("Loading Turbo (LCM) weights...")
            self.pipe.load_lora_weights(TURBO_LORAS[family], adapter_name="turbo")
            self._turbo_loaded = True
        self._use_adapters(turbo, params.lora_scale)

        # SD 1.5 (and LoRAs for it) are trained around 512-768 px; SDXL at 1024.
        # Previews run smaller so several seeds can be compared quickly.
        if params.preview and not is_person(params):
            # People get full-size drafts: at the 640 px preview size a curly-haired
            # man's head is tiny and 8 of 8 drafts turned the hair into a cap; at
            # full size Turbo kept it on 3 of 4. Drafts take ~11 s instead of ~5 s.
            side = PREVIEW_SIDE[family]
        else:
            side = 768 if family == FAMILY_SD15 else 1024
        target_w, target_h = self._fit_dimensions(source_img, side)
        work_img = source_img.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)

        subject_mask: Optional[Image.Image] = None
        studio_bg = Image.new("RGB", (target_w, target_h), STUDIO_BG)

        if params.isolate_subject and params.subject_mask is not None:
            # A mask the user painted replaces rembg's.
            subject_mask = params.subject_mask.convert("L").resize(
                (target_w, target_h), Image.Resampling.BILINEAR
            )
        elif params.isolate_subject:
            subject_mask = self.photo_subject_mask(work_img, status_cb or (lambda _msg: None))
        if subject_mask is not None:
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

        valve_points = self._valve_points(params, subject_mask, (target_w, target_h), work_img)
        for point in valve_points:
            init_img = self._stamp_valve_guide(init_img, point, params.valve_style)
        check_cancel()

        if status_cb:
            status_cb("Computing puffed 3D depth map...")
        depth_img = self._estimate_puffed_depth(
            isolated_subject, subject_mask, params.inflation, valve_points, params.valve_style
        )
        edge_img = self._edge_map(isolated_subject, subject_mask,
                                  FUR_EDGE_SIGMA if is_furry_pet(params) else 1.0)
        # Without its outline in the edge map, the edge guide reads the valve's
        # spot as plain body and erases it (seen at Shape Guide 1.0 and for the
        # thinner designs).
        for point in valve_points:
            edge_img = self._draw_valve_edges(edge_img, point, params.valve_style)

        if lora_info is None:
            prompt, prompt_2, neg_prompt = build_prompts(params, family, None)
        else:
            # Trigger words the file declares, plus any typed for it (many LoRAs
            # don't store theirs, and without it the LoRA barely shows).
            typed = [w for w in parse_trigger_words(params.lora_trigger)
                     if w.lower() not in (t.lower() for t in lora_info.trigger)]
            triggers = lora_info.trigger + typed
            chosen = lora_info.tags[len(lora_info.trigger):] if params.lora_tags is None \
                else [t for t in params.lora_tags if t not in triggers]
            tokenizer = getattr(self.pipe, "tokenizer", None)
            prompt, prompt_2, neg_prompt = fit_prompts(
                params, family, triggers + chosen, keep=len(triggers),
                count_tokens=(lambda text: len(tokenizer(text).input_ids)) if tokenizer else None,
            )

        strength = morph_strength(
            params.vinyl_strength, params.vinyl_style, bool(self._loaded_lora), is_person(params)
        )
        cn_scale = controlnet_scale(params.inflation)
        total_steps = TURBO_STEPS if turbo else max(1, int(params.steps))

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


        shared_kwargs = dict(
            prompt=prompt,
            negative_prompt=neg_prompt,
            controlnet_conditioning_scale=cn_scale,
            guidance_scale=TURBO_GUIDANCE if turbo else 8.0,
            num_inference_steps=total_steps,
            callback_on_step_end=on_step_end,
        )
        if prompt_2 is not None:
            shared_kwargs["prompt_2"] = prompt_2
        if edge_img is not None:
            shared_kwargs.update(
                controlnet_conditioning_scale=[cn_scale, edge_scale(params.shape_guide)],
                control_guidance_start=[0.0, 0.0],
                control_guidance_end=[1.0, EDGE_GUIDANCE_END],
            )
        morphed_studio = self.pipe(
            image=init_img,
            control_image=self._control_images(depth_img, edge_img),
            strength=strength,
            generator=generator,
            **shared_kwargs,
        ).images[0]
        check_cancel()

        if params.detail_pass and not params.preview and subject_mask is not None:
            morphed_studio = self._detail_pass(
                morphed_studio, depth_img, edge_img, subject_mask, params, family,
                shared_kwargs, status_cb,
            )
            check_cancel()

        final_alpha: Optional[Image.Image] = None
        if params.isolate_subject and subject_mask is not None:
            if status_cb:
                status_cb("Extracting morphed pooltoy alpha & caching layers...")
            morphed_alpha = self._guard_alpha(
                self._extract_subject_mask(morphed_studio), subject_mask, morphed_studio
            )
            allowed_region = self._dilate_mask(subject_mask, params.inflation)
            # The edge is softened when compositing (edge_softness), so it can
            # change afterwards without another morph.
            final_alpha = ImageChops.darker(morphed_alpha, allowed_region)

        self._cache = CachedMorphLayers(
            orig_size=source_img.size,
            work_img=work_img,
            morphed_studio=morphed_studio,
            final_alpha=final_alpha,
            vinyl_style=params.vinyl_style,
            source_img=source_img.convert("RGB"),
            output_size=params.output_size,
            edge_softness=max(0.0, float(params.edge_softness)),
            person=is_person(params),
        )

        return_memory()  # the cut-outs' and VAE's working memory
        return self.recomposite_cached(params.bg_mode)

    @staticmethod
    def _control_images(depth_img: Image.Image, edge_img: Optional[Image.Image]):
        """Both pipelines take [depth, edges]; None for edges passes the depth map alone."""
        return depth_img if edge_img is None else [depth_img, edge_img]

    def _detail_pass(
        self,
        morphed: Image.Image,
        depth_img: Image.Image,
        edge_img: Optional[Image.Image],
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
        crop_edges = None
        if edge_img is not None:
            crop_edges = edge_img.crop(box).resize((tw, th), Image.Resampling.NEAREST)
        generator = None
        if params.seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(params.seed + 1)
        try:
            refined = self.pipe(
                image=crop_img,
                control_image=self._control_images(crop_depth, crop_edges),
                strength=0.35,  # keep the composition; add detail
                generator=generator,
                **shared_kwargs,
            ).images[0]
        except torch.OutOfMemoryError:
            # Not enough GPU memory for the larger render (e.g. another app is
            # holding models): keep the normal result instead of failing.
            gc.collect()
            if self.is_gpu:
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
        solid_alpha = self._soft_alpha(c)
        if solid_alpha is None:
            return morphed
        alpha_src = (
            self._build_translucent_alpha(c.morphed_studio, solid_alpha)
            if c.vinyl_style == "translucent" and bg_mode in ("original", "transparent")
            else solid_alpha
        )
        alpha = alpha_src.resize(size, Image.Resampling.LANCZOS)
        if bg_mode == "original":
            blur = 2.5 * size[0] / c.morphed_studio.width
            bg = c.source_img.filter(ImageFilter.GaussianBlur(radius=blur))
            return Image.composite(morphed, bg, alpha)
        if bg_mode == "studio":
            studio_alpha = solid_alpha.resize(size, Image.Resampling.LANCZOS)
            return Image.composite(morphed, Image.new("RGB", size, (34, 36, 40)), studio_alpha)
        rgba = morphed.convert("RGBA")
        rgba.putalpha(alpha)
        return rgba
