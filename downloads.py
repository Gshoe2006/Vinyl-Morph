"""The AI models a morph needs, which of them are not downloaded yet, and
downloading them with progress (for the first-time setup window, and for the
status line and terminal when a morph has to download first).

The file lists mirror what diffusers and transformers fetch for each model;
anything they need beyond these is still fetched by them on first use, just
without a progress bar.
"""
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from core import (
    EDGE_CONTROLNET,
    FAMILY_SD15,
    FAMILY_SDXL,
    SD15_DEFAULT_BASE,
    SD15_DEPTH_CONTROLNET,
    SD15_EDGE_CONTROLNET,
    TOY_SCORER,
    TURBO_LORAS,
)

SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_DEPTH_CONTROLNET = "diffusers/controlnet-depth-sdxl-1.0-small"
SDXL_VAE = "madebyollin/sdxl-vae-fp16-fix"
DEPTH_MODEL = "Intel/dpt-hybrid-midas"

# rembg's cut-out models come from GitHub, not Hugging Face; their sizes in bytes.
REMBG_SIZES = {
    "isnet-general-use": 178_648_008,
    "birefnet-general": 972_666_916,
    "birefnet-general-lite": 224_005_088,
}

POLL_SECONDS = 0.5

_TOKENIZER = ["merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]


@dataclass
class ModelFile:
    repo: str            # a Hugging Face repo, or "rembg" for a cut-out model
    filename: str        # the file in the repo, or the rembg model's name
    size: int = 0        # bytes, once known


def needed_files(family: str = FAMILY_SDXL, gpu: bool = True, sd15_base: Optional[str] = None,
                 rembg_models: Sequence[str] = (), scorer: bool = False) -> List[ModelFile]:
    """Every file a morph with this model family loads, including Turbo's LoRA,
    the depth model and the cut-out models; with scorer, also the automatic
    pick's CLIP (1.7 GB, needed only for more than one variation). On a GPU
    the half-precision ("fp16") copies are used where a repo has them."""
    v = ".fp16" if gpu else ""
    files: List[ModelFile] = []

    def add(repo: str, *names: str):
        files.extend(ModelFile(repo, n) for n in names)

    if family == FAMILY_SD15:
        if not sd15_base:  # a checkpoint file needs nothing from the hub
            add(SD15_DEFAULT_BASE, "model_index.json", "scheduler/scheduler_config.json",
                "feature_extractor/preprocessor_config.json",
                "text_encoder/config.json", f"text_encoder/model{v}.safetensors",
                *[f"tokenizer/{n}" for n in _TOKENIZER],
                "unet/config.json", f"unet/diffusion_pytorch_model{v}.safetensors",
                "vae/config.json", f"vae/diffusion_pytorch_model{v}.safetensors")
        for repo in (SD15_DEPTH_CONTROLNET, SD15_EDGE_CONTROLNET):
            add(repo, "config.json", f"diffusion_pytorch_model{v}.safetensors")
    else:
        add(SDXL_BASE, "model_index.json", "scheduler/scheduler_config.json",
            "text_encoder/config.json", f"text_encoder/model{v}.safetensors",
            "text_encoder_2/config.json", f"text_encoder_2/model{v}.safetensors",
            *[f"tokenizer/{n}" for n in _TOKENIZER], *[f"tokenizer_2/{n}" for n in _TOKENIZER],
            "unet/config.json", f"unet/diffusion_pytorch_model{v}.safetensors")
        for repo in (SDXL_DEPTH_CONTROLNET, EDGE_CONTROLNET, SDXL_VAE):
            add(repo, "config.json", "diffusion_pytorch_model.safetensors")
    add(TURBO_LORAS[family], "pytorch_lora_weights.safetensors")
    files.extend(depth_files())
    if scorer:
        files.extend(scorer_files())
    for name in dict.fromkeys(rembg_models):
        files.append(ModelFile("rembg", name, REMBG_SIZES.get(name, 0)))
    return files


def depth_files() -> List[ModelFile]:
    """The depth model, which the 3D model also uses."""
    return [ModelFile(DEPTH_MODEL, n) for n in ("config.json", "preprocessor_config.json",
                                                "pytorch_model.bin")]  # no safetensors on main


def scorer_files() -> List[ModelFile]:
    """The automatic pick's CLIP, which compares variations."""
    return [ModelFile(TOY_SCORER, n) for n in ("config.json", "preprocessor_config.json", "model.safetensors",
                                               "tokenizer.json", *_TOKENIZER)]


def offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")


def _hub_cached(repo: str, filename: str) -> bool:
    from huggingface_hub import try_to_load_from_cache
    found = try_to_load_from_cache(repo, filename)
    return isinstance(found, str)


def _rembg_class(name: str):
    from rembg.sessions import sessions_class
    for cls in sessions_class:
        if cls.name() == name:
            return cls
    return None


def _rembg_cached(name: str) -> bool:
    cls = _rembg_class(name)
    if cls is None:
        return True  # an old rembg without it: nothing we can fetch
    for folder in _rembg_folders(cls):
        if os.path.isdir(folder) and any(f.endswith(".onnx") for f in os.listdir(folder)):
            return True
    return False


def _rembg_folders(cls) -> List[str]:
    folders = []
    for attr in ("model_dir", "u2net_home"):
        fn = getattr(cls, attr, None)
        if fn is not None:
            try:
                folders.append(os.path.expanduser(fn()))
            except Exception:
                pass
    # Older rembg keeps every model as <U2NET_HOME>/<name>.onnx.
    home = os.path.expanduser(os.environ.get("U2NET_HOME", os.path.join("~", ".u2net")))
    if os.path.isfile(os.path.join(home, f"{cls.name()}.onnx")):
        folders.append(home)
    return folders


def missing_files(files: Sequence[ModelFile]) -> List[ModelFile]:
    """The files not downloaded yet. Looks only at this computer's caches."""
    out = []
    for f in files:
        try:
            cached = _rembg_cached(f.filename) if f.repo == "rembg" else _hub_cached(f.repo, f.filename)
        except Exception:
            cached = True  # can't tell (an old library): leave it to the loaders
        if not cached:
            out.append(f)
    return out


def fill_sizes(files: Sequence[ModelFile]) -> List[ModelFile]:
    """Looks up each hub file's size (one request per repo) and drops files the
    repo doesn't have (a variant it lacks: the loaders fall back on their own)."""
    from huggingface_hub import HfApi
    api = HfApi()
    sizes = {}
    for repo in dict.fromkeys(f.repo for f in files if f.repo != "rembg"):
        info = api.model_info(repo, files_metadata=True)
        for s in info.siblings or []:
            sizes[(repo, s.rfilename)] = s.size or 0
    out = []
    for f in files:
        if f.repo == "rembg":
            out.append(f)
        elif (f.repo, f.filename) in sizes:
            out.append(ModelFile(f.repo, f.filename, sizes[(f.repo, f.filename)]))
    return out


def hub_cache_dir() -> str:
    try:
        from huggingface_hub import constants
        return constants.HF_HUB_CACHE
    except Exception:
        return os.path.expanduser(os.path.join("~", ".cache", "huggingface", "hub"))


def _partial_bytes(folders: Sequence[str], since: float) -> int:
    """Bytes in files being downloaded into these folders: the hub's
    *.incomplete files, and rembg's temporary files, started after `since`."""
    total = 0
    for top in folders:
        for root, _dirs, names in os.walk(top):
            for n in names:
                if n.endswith(".incomplete") or n.startswith("tmp"):
                    try:
                        st = os.stat(os.path.join(root, n))
                    except OSError:
                        continue
                    if st.st_mtime >= since - 1:
                        total += st.st_size
    return total


def _counting_bar(state: dict):
    """A silent tqdm class that keeps the bytes it has counted in
    state["partial"]; None without tqdm."""
    try:
        from tqdm import tqdm
    except ImportError:
        return None

    class CountingBar(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = False
            kwargs["file"] = open(os.devnull, "w")
            super().__init__(*args, **kwargs)
            if self.unit == "B" or kwargs.get("unit") == "B":
                state["partial"] = 0

        def update(self, n=1):
            super().update(n)
            if self.unit == "B":
                state["partial"] = int(self.n)

        def close(self):
            try:
                super().close()
            finally:
                self.fp.close()

    return CountingBar


class DownloadCancelled(Exception):
    pass


def download(files: Sequence[ModelFile],
             progress: Callable[[int, int, str], None],
             cancel: Optional[threading.Event] = None) -> None:
    """Downloads `files` (with sizes from fill_sizes) one after another, calling
    progress(done_bytes, total_bytes, label) about twice a second. On cancel it
    returns at once with DownloadCancelled; the file under way finishes in the
    background, and the rest are left for next time."""
    total = sum(f.size for f in files) or 1
    # "partial": bytes of the file under way, as the hub's progress bar counts
    # them (None: not known, so the download folders are watched instead).
    state = {"done": 0, "partial": None, "label": "", "error": None, "finished": False}
    stop = threading.Event()
    bar = _counting_bar(state)

    def hub_download(repo: str, filename: str):
        from huggingface_hub import hf_hub_download
        if bar is not None:
            try:
                hf_hub_download(repo, filename, tqdm_class=bar)
                return
            except TypeError:  # an older huggingface_hub without tqdm_class
                pass
        hf_hub_download(repo, filename)

    def work():
        try:
            for f in files:
                if stop.is_set():
                    return
                state["partial"] = None
                if f.repo == "rembg":
                    state["label"] = f"Photo cut-out model ({f.filename})"
                    cls = _rembg_class(f.filename)
                    if cls is not None:
                        cls.download_models()
                else:
                    state["label"] = f"{f.repo.split('/')[-1]}: {os.path.basename(f.filename)}"
                    hub_download(f.repo, f.filename)
                state["done"] += f.size
                state["partial"] = None
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            state["error"] = exc
        finally:
            state["finished"] = True

    folders = [hub_cache_dir()]
    for f in files:
        cls = _rembg_class(f.filename) if f.repo == "rembg" else None
        if cls is not None:
            folders.extend(d for d in _rembg_folders(cls) if d not in folders)
    started = time.time()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    while True:
        worker.join(POLL_SECONDS)
        if cancel is not None and cancel.is_set():
            stop.set()
            raise DownloadCancelled()
        done = state["done"]
        if not state["finished"]:
            partial = state["partial"]
            done += partial if partial is not None else _partial_bytes(folders, started)
        progress(min(done, total), total, state["label"])
        if state["finished"]:
            break
    if state["error"] is not None:
        raise state["error"]


class Rate:
    """Download speed and time left, smoothed over the last half minute."""

    def __init__(self, window: float = 30.0):
        self.window = window
        self.samples: List[tuple] = []

    def add(self, done: int, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        self.samples.append((now, done))
        while len(self.samples) > 2 and now - self.samples[0][0] > self.window:
            self.samples.pop(0)

    def per_second(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        (t0, d0), (t1, d1) = self.samples[0], self.samples[-1]
        return max(0.0, (d1 - d0) / (t1 - t0)) if t1 > t0 else 0.0


def gigabytes(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 95e6 else f"{n / 1e6:.0f} MB"


def describe(done: int, total: int, per_second: float) -> str:
    """"2.1 of 7.4 GB · 12 MB/s · about 8 minutes left"."""
    shown = f"{done / 1e9:.1f}" if total >= 95e6 else f"{done / 1e6:.0f}"
    text = f"{shown} of {gigabytes(total)}"
    if per_second > 0:
        text += f" · {per_second / 1e6:.0f} MB/s"
        left = (total - done) / per_second
        if left >= 90 * 60:
            text += f" · about {left / 3600:.0f} hours left"
        elif left >= 90:
            text += f" · about {left / 60:.0f} minutes left"
        elif left > 0:
            text += " · less than a minute left"
    return text
