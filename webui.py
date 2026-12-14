"""Phone access: a small web page on the local network, so a phone (or any
browser) can send a photo to this computer and get the vinyl toy back.

The computer does the morphing, at its usual speed and quality; the phone only
uploads the photo and shows the result. A 6-digit PIN, shown on the computer,
keeps other devices on the network out. Standard library only, apart from PIL,
so the page and the job queue are testable without GTK or torch.
"""
import dataclasses
import hmac
import http.server
import io
import json
import os
import random
import re
import secrets
import socket
import subprocess
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageOps

from core import (
    __version__,
    APP_ID,
    OUTPUT_SIZE_GENERATION,
    QUALITY_STEPS,
    QUALITY_TURBO,
    SUBJECT_TYPE_LABELS,
    SUBJECT_TYPES,
    TURBO_STEPS,
    MorphCancelled,
    MorphParams,
    best_index,
    studio_images,
    checks_colours,
    is_person,
)

DEFAULT_PORT = 8765
DISCOVERY_PORT = 8766            # UDP: the Android app asks who serves the page (DISCOVERY_QUESTION)
DISCOVERY_QUESTION = b"VINYL-MORPH?"
MAX_UPLOAD = 40 * 1024 * 1024    # bytes; a phone's full-size photo is 3-15 MB
MAX_PHOTO_SIDE = 2048            # larger photos are scaled down first: results are generation-sized
KEEP_JOBS = 12                   # finished results kept in memory for the page's list
KEEP_3D = 4                      # latest results that can still be made 3D (their layers are big)
PHONE_MESH_SIDE = 256            # a lighter 3D model for phones: about 2 MB as GLB, 5 MB as USDZ
PHONE_VIDEO_SIZE = 480
MODEL_TYPES = {".mp4": "video/mp4", ".webp": "image/webp", ".glb": "model/gltf-binary",
               ".usdz": "model/vnd.usdz+zip"}
PIN_TRIES = 5                    # wrong PINs from one address before it is locked out
LOCKOUT_SECONDS = 300
SUBJECT_MAX = 80                 # characters of "what is it?"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
# The page's icon: next to the code in a checkout, AppImage and .deb/.rpm; in the
# icon theme for the Arch packages and the Flatpak.
ICON_PATHS = [os.path.join(APP_DIR, "vinyl-morph.svg")] + [
    os.path.join(prefix, "share/icons/hicolor/scalable/apps", f"{APP_ID}.svg")
    for prefix in ("/usr", "/app")]

FINISHES = [("natural", "Natural colours"), ("tinted", "Tinted"), ("translucent", "Translucent"),
            ("glitter", "Glitter"), ("metallic", "Metallic"), ("beachball", "Beach-ball stripes")]
TINTED_FINISHES = ("tinted", "translucent", "glitter", "metallic")
QUALITIES = [(QUALITY_TURBO, "Turbo"), ("fast", "Fast"), ("balanced", "Balanced"), ("best", "Best")]
BACKGROUNDS = [("original", "Photo background"), ("studio", "Studio backdrop"),
               ("transparent", "Transparent")]
VARIATIONS = (1, 2, 4)

# Job states, as the page sees them.
QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"


class OptionError(ValueError):
    """A morph request with a value the page never sends."""


def options(base: Optional[MorphParams] = None) -> dict:
    """The choices the page offers, with labels, and what the computer's own
    settings (`base`) add: the pooltoy LoRA's name, if one is loaded."""
    lora = os.path.basename(base.lora_path) if base is not None and base.lora_path else None
    base = base or MorphParams()
    valves = 0 if base.valve_style == "none" else 2 if base.extra_valve else 1
    return {
        "lora": lora,
        "valves": valves,  # how many the computer's valve settings draw: the page can place them
        "subject_types": [["custom", "Other"]] + [[k, SUBJECT_TYPE_LABELS[k]] for k in SUBJECT_TYPES],
        "finishes": [list(f) for f in FINISHES],
        "tinted_finishes": list(TINTED_FINISHES),
        "qualities": [list(q) for q in QUALITIES],
        "backgrounds": [list(b) for b in BACKGROUNDS],
        "variations": list(VARIATIONS),
    }


def params_from_options(opts: Dict[str, str], base: Optional[MorphParams] = None) -> Tuple[MorphParams, int]:
    """MorphParams and a variation count from the page's request, on top of
    `base`: the computer's own look settings (gloss, seams, shape guide,
    valve design, LoRA, Puffiness and Vinyl Strength for "Other"). What
    belongs to the computer's photo (painted mask, valves placed by hand) is
    dropped; the page can place the valves itself ("valve" and "valve2", as
    "x,y" between 0 and 1 on the photo). Raises OptionError for anything the
    page wouldn't send."""
    params = base or MorphParams()
    changes = {"output_size": OUTPUT_SIZE_GENERATION, "manual_valve": False, "subject_mask": None,
               "preview": False}

    def pick(key, allowed, default):
        value = opts.get(key, default)
        if value not in allowed:
            raise OptionError(f"bad {key}: {value!r}")
        return value

    subject_type = pick("subject_type", ["custom"] + list(SUBJECT_TYPES), "custom")
    changes["subject_type"] = subject_type
    if subject_type in SUBJECT_TYPES:
        changes["inflation"], changes["vinyl_strength"] = SUBJECT_TYPES[subject_type]
    subject = " ".join(str(opts.get("subject", "")).split())
    if len(subject) > SUBJECT_MAX:
        raise OptionError("the subject is too long")
    changes["subject"] = subject
    changes["vinyl_style"] = pick("finish", [k for k, _ in FINISHES], "natural")
    tint = str(opts.get("tint", "")).lstrip("#")
    if tint:
        try:
            if len(tint) != 6:
                raise ValueError
            changes["tint_rgb"] = tuple(int(tint[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            raise OptionError(f"bad tint: {tint!r}") from None
    quality = pick("quality", [k for k, _ in QUALITIES], "balanced")
    if quality == QUALITY_TURBO:
        changes["turbo"], changes["steps"] = True, TURBO_STEPS
    else:
        changes["turbo"], changes["steps"] = False, QUALITY_STEPS[quality]
    changes["bg_mode"] = pick("background", [k for k, _ in BACKGROUNDS], "original")
    count = int(pick("variations", [str(v) for v in VARIATIONS], "1"))
    if opts.get("valve"):
        changes["manual_valve"] = True
        changes["valve_xy"] = _point(opts["valve"], "valve")
        if opts.get("valve2"):
            changes["valve2_xy"] = _point(opts["valve2"], "valve2")
    elif opts.get("valve2"):
        raise OptionError("valve2 without valve")
    return dataclasses.replace(params, **changes), count


def _point(text: str, key: str) -> Tuple[float, float]:
    """"x,y" on the photo, each between 0 and 1."""
    try:
        x, y = (float(v) for v in str(text).split(","))
    except ValueError:
        raise OptionError(f"bad {key}: {text!r}") from None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise OptionError(f"bad {key}: {text!r}")
    return round(x, 4), round(y, 4)


def prepare_photo(data: bytes) -> Image.Image:
    """The uploaded photo, upright (phones store rotation in EXIF) and at most
    MAX_PHOTO_SIDE on its longer side. Raises OptionError if it isn't an image."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:  # PIL raises several kinds for bad data
        raise OptionError("that file isn't a photo Vinyl-Morph can read") from exc
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_PHOTO_SIDE:
        img.thumbnail((MAX_PHOTO_SIDE, MAX_PHOTO_SIDE), Image.Resampling.LANCZOS)
    return img


@dataclasses.dataclass
class Job:
    id: str
    photo: Image.Image
    params: MorphParams
    count: int
    created: float = dataclasses.field(default_factory=time.time)
    state: str = QUEUED
    message: str = "Waiting for the computer..."
    step: int = 0
    steps: int = 0
    result_index: int = 0          # which of `count` results is rendering, from 1
    seed: Optional[int] = None     # the kept result's seed
    png: Optional[bytes] = None
    thumb: Optional[bytes] = None
    cancel_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    cache: Optional[Any] = None    # the kept result's engine layers, for a 3D model
    model_state: str = ""          # "" (not asked for), or queued/running/done/failed
    model_message: str = ""
    model_progress: float = 0.0
    download: float = 0.0          # how far a first-time model download has got (0-1), while one runs
    model_files: Dict[str, bytes] = dataclasses.field(default_factory=dict)
    # The 3D model's link for AR viewers (Android's Scene Viewer): it fetches
    # the file itself, without the page's login, so the link is the secret.
    ar_token: str = dataclasses.field(default_factory=lambda: secrets.token_urlsafe(18))

    def to_json(self, position: int = 0) -> dict:
        return {
            "id": self.id, "state": self.state, "message": self.message,
            "step": self.step, "steps": self.steps, "result": self.result_index,
            "download": round(self.download, 3),
            "count": self.count, "position": position, "seed": self.seed,
            "subject": self.params.subject, "created": self.created,
            "model": {"state": self.model_state, "message": self.model_message,
                      "progress": round(self.model_progress, 3),
                      "files": sorted(self.model_files),
                      "ar": f"/ar/{self.ar_token}.glb" if ".glb" in self.model_files else None,
                      "possible": self.cache is not None or bool(self.model_files)},
        }


class MorphService:
    """Runs phone morph jobs one at a time on one engine.

    `can_start` is asked before each job: the app returns False while it is
    working itself, and the job waits. `engine_lock`, shared with the app, is
    held for each job, so the app and the phone never use the engine at once
    even if both start in the same instant. `on_change` is called (from the
    worker thread) when a job starts or ends, so the app can show it.
    """

    def __init__(self, engine, can_start: Callable[[], bool] = lambda: True,
                 on_change: Callable[[Optional["Job"]], None] = lambda job: None,
                 engine_lock: Optional[threading.Lock] = None, store=None):
        self.engine = engine
        # Where finished results are kept (results_store.ResultStore), so
        # Earlier results survive a restart; None keeps them in memory only.
        self.store = store
        self.can_start = can_start
        self.on_change = on_change
        self.engine_lock = engine_lock or threading.Lock()
        self.jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._restore()
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.running: Optional[Job] = None
        self.stopped = False
        self.worker = threading.Thread(target=self._work, name="phone-morphs", daemon=True)
        self.worker.start()

    def _restore(self):
        """Earlier results kept from before a restart: shown and saved like
        any other, but too old to make 3D (their layers aren't kept)."""
        if self.store is None:
            return
        for entry in self.store.entries()[-KEEP_JOBS:]:
            meta = entry["meta"]
            try:
                with open(entry["png"], "rb") as f:
                    png = f.read()
                with open(entry["files"]["-thumb.jpg"], "rb") as f:
                    thumb = f.read()
            except (OSError, KeyError):
                continue
            job = Job("k" + entry["stem"].replace("-", ""), None,
                      MorphParams(subject=str(meta.get("subject") or "")), 1,
                      created=float(meta.get("created") or time.time()), state=DONE, message="Done.",
                      seed=meta.get("seed"), png=png, thumb=thumb)
            self.jobs[job.id] = job

    @property
    def working(self) -> bool:
        """A phone job is rendering right now."""
        return self.running is not None

    def submit(self, photo: Image.Image, params: MorphParams, count: int) -> Job:
        job = Job(secrets.token_hex(8), photo, params, count)
        with self.lock:
            self.jobs[job.id] = job
            self._forget_old()
            self.wake.notify_all()
        return job

    def status(self, job_id: str) -> Optional[dict]:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            waiting = [j for j in self.jobs.values() if j.state == QUEUED]
            position = waiting.index(job) + 1 if job in waiting else 0
            return job.to_json(position)

    def recent(self) -> List[dict]:
        with self.lock:
            return [j.to_json() for j in reversed(self.jobs.values()) if j.state == DONE]

    def find_ar(self, token: str) -> Optional[bytes]:
        """The 3D model (.glb) whose AR link has this token."""
        with self.lock:
            for job in self.jobs.values():
                if ".glb" in job.model_files and hmac.compare_digest(job.ar_token, token):
                    return job.model_files[".glb"]
        return None

    def get(self, job_id: str) -> Optional[Job]:
        with self.lock:
            return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job.state not in (QUEUED, RUNNING):
                return False
            job.cancel_event.set()
            if job.state == QUEUED:
                job.state, job.message = CANCELLED, "Cancelled."
            return True

    def request_model(self, job_id: str) -> Optional[str]:
        """Queues a 3D model of a finished result. None if queued (or already
        made), else why not."""
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job.state != DONE:
                return "That result is gone."
            if job.model_state in (QUEUED, RUNNING, DONE):
                return None
            if job.cache is None:
                return "This result is too old to make 3D. Morph the photo again."
            job.model_state, job.model_message, job.model_progress = QUEUED, "Waiting...", 0.0
            self.wake.notify_all()
            return None

    def stop(self):
        with self.lock:
            self.stopped = True
            for job in self.jobs.values():
                job.cancel_event.set()
            self.wake.notify_all()

    def _forget_old(self):
        finished = [j for j in self.jobs.values() if j.state in (DONE, FAILED, CANCELLED)]
        for job in finished[:max(0, len(finished) - KEEP_JOBS)]:
            del self.jobs[job.id]
        done = [j for j in self.jobs.values() if j.state == DONE]
        for job in done[:max(0, len(done) - KEEP_3D)]:
            if job.model_state not in (QUEUED, RUNNING):
                job.cache = None
                job.model_files = {}
                if job.model_state == DONE:
                    job.model_state = ""

    def _next(self) -> Optional[Tuple[Job, bool]]:
        """The next morph or 3D model to make, oldest first, with the engine
        lock held; (job, True) for a 3D model."""
        busy = "Waiting: the computer is busy with a morph of its own..."
        with self.lock:
            while not self.stopped:
                job = next((j for j in self.jobs.values()
                            if j.state == QUEUED or j.model_state == QUEUED), None)
                if job is not None and self.can_start() and self.engine_lock.acquire(blocking=False):
                    self.running = job
                    if job.state == QUEUED:
                        job.state, job.message = RUNNING, "Starting..."
                        return job, False
                    job.model_state, job.model_message = RUNNING, "Starting..."
                    return job, True
                if job is not None and job.state == QUEUED:
                    job.message = busy
                elif job is not None:
                    job.model_message = busy
                self.wake.wait(timeout=0.5)
        return None

    def _work(self):
        while True:
            item = self._next()
            if item is None:
                return
            job, model = item
            if model:
                self._make_model(job)
                continue
            self.on_change(job)
            # The app's result on screen is recomposited from the engine's cache
            # (background switches, export): keep it as it was.
            saved_cache = self.engine.get_cache()
            try:
                self._render(job)
            except MorphCancelled:
                job.state, job.message = CANCELLED, "Cancelled."
            except Exception as exc:  # reported on the page
                job.state, job.message = FAILED, f"The morph failed: {exc}"
            finally:
                self.engine.set_cache(saved_cache)
                self.engine_lock.release()
                with self.lock:
                    job.photo = None  # not needed any more
                    self.running = None
                    self._forget_old()
                    self.wake.notify_all()
                self.on_change(None)

    def _render(self, job: Job):
        seeds = [random.randint(0, 2**32 - 1) for _ in range(job.count)]
        results, caches = [], []

        def status(msg: str):
            job.message = msg if job.count == 1 else f"Result {job.result_index} of {job.count}: {msg}"
            job.download = self._download_fraction()

        def step(s: int, n: int):
            job.step, job.steps = s, n
            if job.count > 1:  # the models are in place: fetch the picking model meanwhile
                self.engine.prefetch_scorer()

        for k, seed in enumerate(seeds):
            job.result_index, job.step, job.steps = k + 1, 0, 0
            params = dataclasses.replace(job.params, seed=seed)
            results.append((self.engine.morph(job.photo, params, status_cb=status, step_cb=step,
                                              cancel_event=job.cancel_event), seed))
            caches.append(self.engine.get_cache())
        best = 0
        if len(results) > 1:
            job.message = "Picking the most toy-like result..."
            try:
                scores = self.engine.toy_scores(
                    [r for r, _ in results], source=job.photo, keep_hair=is_person(job.params),
                    check_colours=checks_colours(job.params),
                    studio=studio_images(caches), cancel_event=job.cancel_event,
                    status_cb=lambda msg: (setattr(job, "message", msg),
                                           setattr(job, "download", self._download_fraction())))
                best = best_index(scores)
            except Exception:  # picking is a convenience; keep the first
                best = 0
        image, job.seed = results[best]
        job.cache = caches[best]
        out = io.BytesIO()
        image.save(out, format="PNG")
        thumb = image.convert("RGB")
        thumb.thumbnail((320, 320))
        small = io.BytesIO()
        thumb.save(small, format="JPEG", quality=85)
        job.png, job.thumb = out.getvalue(), small.getvalue()
        if self.store is not None:
            self.store.add(job.png, {"seed": job.seed, "subject": job.params.subject, "created": job.created},
                           {"-thumb.jpg": job.thumb})
        job.state, job.message = DONE, "Done."


    def _download_fraction(self) -> float:
        return getattr(self.engine, "download_fraction", None) or 0.0

    def _make_model(self, job: Job):
        """Builds a 3D model of a finished result, then its turntable video, GLB
        and USDZ. The engine is needed (and locked) only to measure depth."""
        self.on_change(job)

        def status(msg: str):
            job.model_message = msg
            job.model_progress = self._download_fraction()

        saved_cache = self.engine.get_cache()
        mesh, error = None, None
        try:
            self.engine.set_cache(job.cache)
            mesh = self.engine.toy_model(status_cb=status, max_side=PHONE_MESH_SIDE)
            if mesh is None:
                error = "The result's layers are gone."
        except Exception as exc:
            error = f"Couldn't build the 3D model: {exc}"
        finally:
            self.engine.set_cache(saved_cache)
            self.engine_lock.release()
            self.on_change(None)  # the computer can morph again while the video renders
        if error is None:
            try:
                job.model_files = self._model_files(job, mesh)
            except Exception as exc:
                error = f"Couldn't make the 3D files: {exc}"
        with self.lock:
            if error is None:
                job.model_state, job.model_message = DONE, "Done."
            else:
                job.model_state, job.model_message = FAILED, error
            self.running = None
            self.wake.notify_all()

    def _model_files(self, job: Job, mesh) -> Dict[str, bytes]:
        import tempfile

        import model3d

        files = {".glb": model3d.glb_bytes(mesh), ".usdz": model3d.usdz_bytes(mesh)}
        exe = model3d.ffmpeg_path()
        ext = ".mp4" if exe and model3d.video_codec_args(
            ".mp4", model3d.ffmpeg_encoders(exe)) else ".webp"

        def progress(k: int, n: int):
            job.model_progress = k / float(n)
            job.model_message = f"Making the turntable video: frame {k} of {n}"

        with tempfile.TemporaryDirectory(prefix="vinyl-morph-") as tmp:
            path = os.path.join(tmp, "turntable" + ext)
            if not model3d.write_turntable(model3d.TurntableRenderer(mesh), path,
                                           size=PHONE_VIDEO_SIZE, progress=progress,
                                           cancelled=lambda: self.stopped):
                raise RuntimeError("stopped")
            with open(path, "rb") as f:
                files[ext] = f.read()
        return files


# ----------------------------------------------------------------- QR code
# A QR code of the address, so a phone's camera opens the page without typing.
# Byte mode, error correction level M, versions 1-6 (up to 106 bytes): enough
# for any address. No version information is needed below version 7.

# version -> (EC codewords per block, data codewords of each block)
_QR_BLOCKS = {1: (10, [16]), 2: (16, [28]), 3: (26, [44]), 4: (18, [32, 32]),
              5: (24, [43, 43]), 6: (16, [27, 27, 27, 27])}
_QR_ALIGN = {1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34]}
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _rs_remainder(data: List[int], n: int) -> List[int]:
    """Reed-Solomon error correction codewords: data(x) * x^n mod g(x)."""
    gen = [1]
    for i in range(n):  # g(x) = (x - a^0)(x - a^1)...(x - a^(n-1))
        nxt = [0] * (len(gen) + 1)
        for j, c in enumerate(gen):
            nxt[j] ^= c
            if c:
                nxt[j + 1] ^= _GF_EXP[_GF_LOG[c] + i]
        gen = nxt
    rem = list(data) + [0] * n
    for i in range(len(data)):
        coef = rem[i]
        if coef:
            for j in range(1, len(gen)):
                if gen[j]:
                    rem[i + j] ^= _GF_EXP[_GF_LOG[gen[j]] + _GF_LOG[coef]]
    return rem[len(data):]


def qr_matrix(text: str) -> List[List[bool]]:
    """The QR code for `text` as rows of dark (True) and light modules, without
    the quiet zone. Raises ValueError if it is longer than 106 bytes."""
    data = text.encode("utf-8")
    version = next((v for v, (_, blocks) in _QR_BLOCKS.items() if len(data) + 2 <= sum(blocks)), None)
    if version is None:
        raise ValueError("too long for a QR code here")
    ec_len, blocks = _QR_BLOCKS[version]
    capacity = sum(blocks)

    # Data bits: byte mode, length, the bytes, terminator, padding.
    bits = [0, 1, 0, 0] + [(len(data) >> i) & 1 for i in range(7, -1, -1)]
    for byte in data:
        bits += [(byte >> i) & 1 for i in range(7, -1, -1)]
    bits += [0] * min(4, capacity * 8 - len(bits))
    bits += [0] * (-len(bits) % 8)
    codewords = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = [0xEC, 0x11]
    while len(codewords) < capacity:
        codewords.append(pad[(len(codewords) - len(bits) // 8) % 2])

    # Split into blocks, add error correction, interleave.
    split, start = [], 0
    for size in blocks:
        split.append(codewords[start:start + size])
        start += size
    ecs = [_rs_remainder(b, ec_len) for b in split]
    final = [b[i] for i in range(max(blocks)) for b in split if i < len(b)]
    final += [e[i] for i in range(ec_len) for e in ecs]

    size = version * 4 + 17
    grid = [[False] * size for _ in range(size)]
    fixed = [[False] * size for _ in range(size)]  # function modules: not data, not masked

    def put(x, y, dark):
        grid[y][x] = dark
        fixed[y][x] = True

    for cx, cy in ((3, 3), (size - 4, 3), (3, size - 4)):  # finder patterns and separators
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                x, y = cx + dx, cy + dy
                if 0 <= x < size and 0 <= y < size:
                    ring = max(abs(dx), abs(dy))
                    put(x, y, ring not in (2, 4))
    for i in range(size):  # timing patterns
        if not fixed[6][i]:
            put(i, 6, i % 2 == 0)
        if not fixed[i][6]:
            put(6, i, i % 2 == 0)
    centers = _QR_ALIGN[version]
    for cy in centers:
        for cx in centers:
            if fixed[cy][cx]:
                continue  # overlaps a finder pattern
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    put(cx + dx, cy + dy, max(abs(dx), abs(dy)) != 1)
    for i in range(9):  # reserve the format areas (written below)
        for x, y in ((8, i), (i, 8)):
            if not fixed[y][x]:
                put(x, y, False)
    for i in range(8):
        put(size - 1 - i, 8, False)
        put(8, size - 1 - i, False)
    put(8, size - 8, True)  # the dark module

    # Data, in two-column zigzags from the bottom right, skipping the timing column.
    data_bits = [(cw >> (7 - i)) & 1 for cw in final for i in range(8)]
    k = 0
    right = size - 1
    while right >= 1:
        if right == 6:
            right = 5
        for vert in range(size):
            for j in range(2):
                x = right - j
                upward = ((right + 1) & 2) == 0
                y = size - 1 - vert if upward else vert
                if not fixed[y][x] and k < len(data_bits):
                    grid[y][x] = data_bits[k] == 1
                    k += 1
        right -= 2

    masks = [lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0,
             lambda x, y: (x + y) % 3 == 0, lambda x, y: (x // 3 + y // 2) % 2 == 0,
             lambda x, y: x * y % 2 + x * y % 3 == 0, lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
             lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0]

    def with_mask(m):
        out = [row[:] for row in grid]
        for y in range(size):
            for x in range(size):
                if not fixed[y][x] and masks[m](x, y):
                    out[y][x] = not out[y][x]
        fmt = (0 << 3) | m  # level M is 00
        rem = fmt
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        fbits = ((fmt << 10) | rem) ^ 0x5412
        bit = [(fbits >> i) & 1 == 1 for i in range(15)]
        for i in range(6):
            out[i][8] = bit[i]
        out[7][8], out[8][8], out[8][7] = bit[6], bit[7], bit[8]
        for i in range(9, 15):
            out[8][14 - i] = bit[i]
        for i in range(8):
            out[8][size - 1 - i] = bit[i]
        for i in range(8, 15):
            out[size - 15 + i][8] = bit[i]
        return out

    def penalty(m):
        score = 0
        lines = m + [list(col) for col in zip(*m)]
        for line in lines:  # runs of 5 or more of one colour
            run = 1
            for a, b in zip(line, line[1:]):
                run = run + 1 if a == b else 1
                if run == 5:
                    score += 3
                elif run > 5:
                    score += 1
        for y in range(size - 1):  # 2x2 blocks of one colour
            for x in range(size - 1):
                if m[y][x] == m[y][x + 1] == m[y + 1][x] == m[y + 1][x + 1]:
                    score += 3
        finder = [True, False, True, True, True, False, True]
        for line in lines:  # finder-like patterns
            for i in range(size - 6):
                if line[i:i + 7] == finder:
                    before = line[max(0, i - 4):i]
                    after = line[i + 7:i + 11]
                    if (len(before) == 4 and not any(before)) or (len(after) == 4 and not any(after)):
                        score += 40
        dark = sum(map(sum, m))
        score += abs(dark * 20 - size * size * 10) // (size * size) * 10
        return score

    return min((with_mask(m) for m in range(8)), key=penalty)


def qr_text(text: str) -> str:
    """The QR code drawn with block characters, two rows per line, for a
    terminal with a dark background (light modules are drawn)."""
    m = qr_matrix(text)
    size = len(m) + 4
    light = [[True] * size for _ in range(size)]  # with a 2-module quiet zone
    for y, row in enumerate(m):
        for x, dark in enumerate(row):
            light[y + 2][x + 2] = not dark
    light.append([False] * size)
    chars = {(True, True): "█", (True, False): "▀", (False, True): "▄", (False, False): " "}
    return "\n".join("".join(chars[light[y][x], light[y + 1][x]] for x in range(size))
                     for y in range(0, size, 2))


class _QuietServer(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass  # a dropped connection or a plain-HTTP visit to the HTTPS port: no traceback


def local_address() -> str:
    """This computer's address on the local network, as a phone would reach it."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 9))  # no packet is sent; it only picks the outgoing interface
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


# Tailscale (and other private networks built on it) give each computer an
# address in 100.64.0.0/10. A phone on the same private network can reach the
# page there from anywhere, not only on the home Wi-Fi.
_TAILNET = (100 << 24 | 64 << 16, 0xFFC00000)  # 100.64.0.0/10


def _in_tailnet(address: str) -> bool:
    try:
        a, b, c, d = (int(part) for part in address.split("."))
    except ValueError:
        return False
    if not all(0 <= n <= 255 for n in (a, b, c, d)):
        return False
    return (a << 24 | b << 16 | c << 8 | d) & _TAILNET[1] == _TAILNET[0]


def tailnet_address(ip_output: Optional[str] = None) -> Optional[str]:
    """This computer's Tailscale address (100.64.0.0/10), or None without one.
    `ip_output` is what `ip -4 -o addr show` prints (read here when not given)."""
    if ip_output is None:
        try:
            ip_output = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True,
                                       text=True, timeout=3).stdout
        except (OSError, subprocess.SubprocessError):
            return None
    for line in ip_output.splitlines():
        parts = line.split()
        if "inet" in parts[:-1]:
            address = parts[parts.index("inet") + 1].split("/")[0]
            if _in_tailnet(address):
                return address
    return None


# ------------------------------------------------------------------- HTTPS
# Optional: phones only offer Share (and some other features) on encrypted
# pages. The certificate is self-signed, so the phone warns once; it is kept
# in the config folder, so the phone's exception lasts, and made again only
# when the computer's address changes.

def certificate_fingerprint(cert_file: str) -> Optional[str]:
    """SHA-256 of the certificate, as the Android app pins it (hex)."""
    import hashlib
    import ssl
    try:
        with open(cert_file) as f:
            return hashlib.sha256(ssl.PEM_cert_to_DER_cert(f.read())).hexdigest()
    except (OSError, ValueError):
        return None


class CertificateError(RuntimeError):
    """No way to make a certificate on this computer."""


def ensure_certificate(directory: str, address: str) -> Tuple[str, str]:
    """(certificate, key) files for HTTPS at `address`, made if needed with the
    cryptography package or the openssl command."""
    os.makedirs(directory, exist_ok=True)
    cert, key, stamp = (os.path.join(directory, n) for n in ("phone-cert.pem", "phone-key.pem", "phone-cert.ip"))
    try:
        with open(stamp) as f:
            if f.read().strip() == address and os.path.exists(cert) and os.path.exists(key):
                return cert, key
    except OSError:
        pass
    try:
        _certificate_with_cryptography(cert, key, address)
    except ImportError:
        _certificate_with_openssl(cert, key, address)
    os.chmod(key, 0o600)
    with open(stamp, "w") as f:
        f.write(address)
    return cert, key


def _certificate_with_cryptography(cert: str, key: str, address: str):
    import datetime
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Vinyl-Morph")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(private.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(address))]),
                       critical=False)
        .sign(private, hashes.SHA256())
    )
    with open(key, "wb") as f:
        f.write(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
    with open(cert, "wb") as f:
        f.write(certificate.public_bytes(serialization.Encoding.PEM))


def _certificate_with_openssl(cert: str, key: str, address: str):
    import subprocess

    command = ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
               "-nodes", "-days", "3650", "-subj", "/CN=Vinyl-Morph", "-addext",
               f"subjectAltName=IP:{address}", "-keyout", key, "-out", cert]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CertificateError("HTTPS needs the openssl command (package openssl) "
                               "or the Python cryptography package") from exc


class PhoneServer:
    """The web server: the page, a PIN login and the job API. With `tls`
    (certificate and key files), it serves HTTPS."""

    def __init__(self, service: MorphService, host: str = "0.0.0.0", port: int = DEFAULT_PORT,
                 pin: Optional[str] = None,
                 base_params: Callable[[], MorphParams] = MorphParams,
                 tls: Optional[Tuple[str, str]] = None,
                 discovery_port: Optional[int] = None):
        self.service = service
        self.discovery_port = discovery_port  # answer the Android app there (UDP), if given
        self.discovery: Optional[socket.socket] = None
        self.fingerprint = certificate_fingerprint(tls[0]) if tls else None
        self.base_params = base_params  # the computer's look settings, asked per request
        self.pin = pin or f"{secrets.randbelow(10**6):06d}"
        self.sessions = set()
        self.failures: Dict[str, Tuple[int, float]] = {}  # address -> (wrong PINs, when locked)
        self.httpd = _QuietServer((host, port), self._handler())
        self.httpd.daemon_threads = True
        self.https = tls is not None
        # A separate name per scheme: a browser won't let a plain-HTTP page
        # replace a Secure cookie left by an encrypted session on this address.
        self.cookie_name = "vm_session" if self.https else "vm_session_http"
        if tls is not None:
            import ssl

            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(*tls)
            # The handshake runs in each request's thread, so a slow client
            # can't hold up the others.
            self.httpd.socket = context.wrap_socket(self.httpd.socket, server_side=True,
                                                    do_handshake_on_connect=False)
        self.thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def url(self) -> str:
        return f"{'https' if self.https else 'http'}://{local_address()}:{self.port}"

    def away_url(self) -> Optional[str]:
        """The address on Tailscale, for phones away from home, or None."""
        address = tailnet_address()
        return f"{'https' if self.https else 'http'}://{address}:{self.port}" if address else None

    def start(self):
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="phone-web", daemon=True)
        self.thread.start()
        self.start_discovery()

    def stop(self):
        self.stop_discovery()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.service.stop()

    def discovery_answer(self) -> bytes:
        """What the Android app gets back: where the page is, and the HTTPS
        certificate's fingerprint so the app can trust this computer's own."""
        return json.dumps({"app": "vinyl-morph", "name": socket.gethostname(), "url": self.url(),
                           "fingerprint": self.fingerprint}).encode()

    def start_discovery(self):
        """Answers the app's broadcast question. Quietly does nothing if the
        port is taken (another copy of Vinyl-Morph): the app can still be
        given the address or scan the QR code."""
        if self.discovery_port is None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("", self.discovery_port))
        except OSError:
            sock.close()
            return
        sock.settimeout(0.5)  # to notice stop_discovery: closing doesn't wake a blocked read
        self.discovery = sock

        def answer():
            while self.discovery is sock:
                try:
                    data, sender = sock.recvfrom(256)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if data.strip() == DISCOVERY_QUESTION:
                    try:
                        sock.sendto(self.discovery_answer(), sender)
                    except OSError:
                        pass

        threading.Thread(target=answer, name="phone-discovery", daemon=True).start()

    def stop_discovery(self):
        if self.discovery is not None:
            sock, self.discovery = self.discovery, None
            sock.close()

    def new_pin(self) -> str:
        """Makes a new PIN and logs every phone out, so they need the new one."""
        old = self.pin
        while self.pin == old:
            self.pin = f"{secrets.randbelow(10**6):06d}"
        self.sessions.clear()
        self.failures.clear()
        return self.pin

    def check_pin(self, address: str, pin: str) -> Optional[str]:
        """A new session id for a right PIN; None for a wrong one. Raises
        PermissionError while the address is locked out."""
        tries, since = self.failures.get(address, (0, 0.0))
        if tries >= PIN_TRIES:
            if time.time() - since < LOCKOUT_SECONDS:
                raise PermissionError
            tries = 0
        if hmac.compare_digest(str(pin).strip(), self.pin):
            self.failures.pop(address, None)
            session = secrets.token_urlsafe(24)
            self.sessions.add(session)
            return session
        self.failures[address] = (tries + 1, time.time())
        return None

    def _handler(self):
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "Vinyl-Morph"

            def log_message(self, *_args):
                pass  # no request log on the terminal

            # ---------------------------------------------------- helpers
            def _send(self, code: int, body: bytes, ctype: str, headers: Optional[dict] = None):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                if ctype.startswith("text/html"):
                    self.send_header("Content-Security-Policy",
                                     "default-src 'self'; img-src 'self' blob: data:; "
                                     "style-src 'unsafe-inline'; script-src 'unsafe-inline'")
                self.send_header("Cache-Control", "no-store")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _send_file(self, body: bytes, ctype: str, headers: dict):
                """Sends `body`, or the byte range asked for: Safari on iPhones
                only plays videos from servers that answer range requests."""
                headers = dict(headers, **{"Accept-Ranges": "bytes"})
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
                if not match or not (match.group(1) or match.group(2)):
                    return self._send(200, body, ctype, headers)
                size = len(body)
                if match.group(1):
                    start = int(match.group(1))
                    end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
                else:  # the last N bytes
                    start, end = max(0, size - int(match.group(2))), size - 1
                if start >= size or start > end:
                    return self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                return self._send(206, body[start:end + 1], ctype, headers)

            def _json(self, code: int, data, headers: Optional[dict] = None):
                self._send(code, json.dumps(data).encode(), "application/json", headers)

            def _session(self) -> Optional[str]:
                for part in self.headers.get("Cookie", "").split(";"):
                    name, _, value = part.strip().partition("=")
                    if name == server.cookie_name and value in server.sessions:
                        return value
                return None

            def _body(self, limit: int) -> Optional[bytes]:
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    self._json(411, {"error": "length required"})
                    return None
                if length > limit:
                    self._json(413, {"error": f"the photo is larger than {limit // 2**20} MB"})
                    self.close_connection = True
                    return None
                return self.rfile.read(length)

            # ---------------------------------------------------- routes
            def do_HEAD(self):
                self.do_GET()

            def do_GET(self):
                url = urlparse(self.path)
                path = url.path
                if path == "/":
                    return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                if path == "/manifest.webmanifest":
                    return self._send(200, json.dumps(MANIFEST).encode(), "application/manifest+json")
                if path == "/icon.svg":
                    for icon in ICON_PATHS:
                        try:
                            with open(icon, "rb") as f:
                                return self._send(200, f.read(), "image/svg+xml")
                        except OSError:
                            continue
                    return self._json(404, {"error": "not found"})
                if path == "/api/session":
                    return self._json(200, {"authorized": self._session() is not None})
                if path.startswith("/ar/") and path.endswith(".glb"):
                    data = server.service.find_ar(path[len("/ar/"):-len(".glb")])
                    if data is None:
                        return self._json(404, {"error": "that 3D model is gone"})
                    return self._send_file(data, MODEL_TYPES[".glb"], {})
                if not self._session():
                    return self._json(401, {"error": "enter the PIN shown on the computer"})
                if path == "/api/options":
                    return self._json(200, options(server.base_params()))
                if path == "/api/jobs":
                    return self._json(200, server.service.recent())
                parts = path.strip("/").split("/")
                if len(parts) >= 3 and parts[:2] == ["api", "jobs"]:
                    job = server.service.get(parts[2])
                    if job is None:
                        return self._json(404, {"error": "that result is gone"})
                    if len(parts) == 3:
                        return self._json(200, server.service.status(job.id))
                    if parts[3] in ("result", "thumb") and job.state == DONE:
                        if parts[3] == "thumb":
                            return self._send(200, job.thumb, "image/jpeg")
                        name = f"vinyl-morph-{job.seed}.png"
                        disposition = "attachment" if "download" in parse_qs(url.query) else "inline"
                        return self._send(200, job.png, "image/png",
                                          {"Content-Disposition": f'{disposition}; filename="{name}"'})
                    if len(parts) == 4 and parts[3].startswith("model."):
                        ext = "." + parts[3].split(".", 1)[1]
                        data = job.model_files.get(ext)
                        if data is None or ext not in MODEL_TYPES:
                            return self._json(404, {"error": "make the 3D model first"})
                        name = f"vinyl-morph-{job.seed}{ext}"
                        disposition = "attachment" if "download" in parse_qs(url.query) else "inline"
                        return self._send_file(data, MODEL_TYPES[ext], {
                            "Content-Disposition": f'{disposition}; filename="{name}"'})
                return self._json(404, {"error": "not found"})

            def do_POST(self):
                url = urlparse(self.path)
                path = url.path
                if path == "/api/login":
                    body = self._body(1024)
                    if body is None:
                        return
                    try:
                        pin = json.loads(body or b"{}").get("pin", "")
                    except (ValueError, AttributeError):
                        pin = ""
                    try:
                        session = server.check_pin(self.client_address[0], str(pin))
                    except PermissionError:
                        return self._json(429, {"error": "Too many wrong PINs. Try again in 5 minutes."})
                    if session is None:
                        return self._json(403, {"error": "That PIN is wrong."})
                    return self._json(200, {"ok": True}, {
                        "Set-Cookie": f"{server.cookie_name}={session}; Path=/; HttpOnly; SameSite=Strict"
                                      + ("; Secure" if server.https else "")})
                if path == "/api/logout":
                    server.sessions.discard(self._session())
                    return self._json(200, {"ok": True}, {
                        "Set-Cookie": f"{server.cookie_name}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"
                                      + ("; Secure" if server.https else "")})
                if not self._session():
                    return self._json(401, {"error": "enter the PIN shown on the computer"})
                if path == "/api/morph":
                    query = {k: v[-1] for k, v in parse_qs(url.query).items()}
                    try:
                        params, count = params_from_options(query, server.base_params())
                    except OptionError as exc:
                        return self._json(400, {"error": str(exc)})
                    body = self._body(MAX_UPLOAD)
                    if body is None:
                        return
                    try:
                        photo = prepare_photo(body)
                    except OptionError as exc:
                        return self._json(400, {"error": str(exc)})
                    job = server.service.submit(photo, params, count)
                    return self._json(200, server.service.status(job.id))
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "model":
                    self._body(1024)
                    problem = server.service.request_model(parts[2])
                    if problem:
                        return self._json(409, {"error": problem})
                    return self._json(200, server.service.status(parts[2]))
                if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel":
                    self._body(1024)  # an empty body, if any
                    if server.service.cancel(parts[2]):
                        return self._json(200, {"ok": True})
                    return self._json(409, {"error": "that morph has already finished"})
                return self._json(404, {"error": "not found"})

        return Handler


MANIFEST = {
    "name": "Vinyl-Morph",
    "short_name": "Vinyl-Morph",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#1d1b20",
    "theme_color": "#1d1b20",
    "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
}

def android_apk_url(version: str = __version__) -> str:
    """The Android app matching this version, on its GitHub release."""
    return f"https://github.com/Gshoe2006/Vinyl-Morph/releases/download/v{version}/Vinyl-Morph-{version}.apk"


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#1d1b20">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" href="/icon.svg">
<title>Vinyl-Morph</title>
<style>
:root {
  --bg: #f6f5f8; --card: #ffffff; --text: #1d1b20; --muted: #615d68; --line: #dcd8e0;
  --accent: #3d63dd; --accent-text: #ffffff; --danger: #c4314b; --radius: 14px;
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #1d1b20; --card: #2a2730; --text: #f1eef5; --muted: #b3aebb; --line: #3e3a45;
          --accent: #8aa4ff; --accent-text: #10131f; --danger: #ff8a9c; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
       font: 16px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 560px; margin: 0 auto; padding: 16px 16px calc(24px + env(safe-area-inset-bottom)); }
h1 { font-size: 22px; margin: 4px 0 16px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
        padding: 16px; margin-bottom: 16px; }
label { display: block; font-weight: 600; margin: 14px 0 6px; }
label:first-child { margin-top: 0; }
input[type=text], input[type=tel], select { width: 100%; font: inherit; color: inherit;
  background: var(--bg); border: 1px solid var(--line); border-radius: 10px; padding: 11px 12px; }
input[type=color] { width: 56px; height: 44px; border: 1px solid var(--line); border-radius: 10px;
  background: var(--bg); padding: 4px; }
button, a.button { font: inherit; font-weight: 600; border: 0; border-radius: 12px; padding: 13px 16px;
         min-height: 48px; cursor: pointer; }
a.button { display: flex; align-items: center; justify-content: center; text-decoration: none; }
button.primary { background: var(--accent); color: var(--accent-text); width: 100%; }
button.secondary, a.secondary { background: transparent; color: var(--text); border: 1px solid var(--line); }
button:disabled { opacity: .5; cursor: default; }
.row { display: flex; gap: 10px; }
.row > * { flex: 1; }
.segments { display: flex; flex-wrap: wrap; gap: 8px; }
.segments button { flex: 1 1 auto; background: var(--bg); color: var(--text);
                   border: 1px solid var(--line); padding: 10px 12px; min-height: 44px; }
.segments button[aria-pressed=true] { background: var(--accent); color: var(--accent-text);
                                      border-color: var(--accent); }
.picker { display: flex; align-items: center; justify-content: center; text-align: center;
          min-height: 180px; border: 2px dashed var(--line); border-radius: var(--radius);
          color: var(--muted); cursor: pointer; overflow: hidden; }
.picker { position: relative; }
.picker img { width: 100%; max-height: 60vh; object-fit: contain; display: block; }
.picker.placing { cursor: crosshair; }
.marker { position: absolute; width: 34px; height: 34px; margin: -17px 0 0 -17px; border-radius: 50%;
          border: 3px solid #fff; background: rgba(61, 99, 221, .55); pointer-events: none;
          box-shadow: 0 0 0 2px rgba(0, 0, 0, .45); color: #fff; font: 700 14px/28px system-ui, sans-serif;
          text-align: center; }
.hint { color: var(--muted); font-size: 14px; margin: 6px 0 0; }
.error { color: var(--danger); margin: 10px 0 0; white-space: pre-line; }
progress { width: 100%; height: 10px; accent-color: var(--accent); }
.result img { width: 100%; border-radius: 10px; display: block; touch-action: manipulation;
              background: repeating-conic-gradient(#8882 0 25%, transparent 0 50%) 0 0 / 20px 20px; }
.strip { display: grid; grid-template-columns: repeat(auto-fill, minmax(84px, 1fr)); gap: 8px; }
.strip img { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 8px; cursor: pointer;
             border: 1px solid var(--line); }
.model { margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--line); }
.model video, .model .turntable { width: 100%; border-radius: 10px; display: block; background: #222428; }
.ar { display: flex; align-items: center; gap: 12px; margin-top: 10px; color: var(--accent);
      text-decoration: none; font-weight: 600; }
.ar img { width: 56px; height: 56px; object-fit: cover; border-radius: 8px; border: 1px solid var(--line); }
.app-banner { display: flex; align-items: flex-start; gap: 10px; font-size: 15px; padding: 12px 14px; }
.app-banner a { color: var(--accent); font-weight: 600; }
.app-banner button { flex: 0 0 auto; background: transparent; color: var(--muted); padding: 0 4px;
                     font-size: 22px; line-height: 1; border: 0; }
.more { position: absolute; right: 8px; bottom: 8px; background: rgba(0,0,0,.65); color: #fff;
        border-radius: 999px; padding: 4px 10px; font-size: 14px; font-weight: 600; }
.strip-row { display: flex; gap: 8px; overflow-x: auto; padding: 10px 0 2px; }
.strip-row button { flex: 0 0 64px; height: 64px; padding: 0; border: 2px solid var(--line);
                    border-radius: 10px; overflow: hidden; background: var(--bg); position: relative; }
.strip-row button[aria-pressed=true] { border-color: var(--accent); }
.strip-row img { width: 100%; height: 100%; object-fit: cover; display: block; }
.strip-row .mark { position: absolute; right: 3px; bottom: 3px; width: 18px; height: 18px; border-radius: 50%;
                   font: 700 12px/18px system-ui, sans-serif; color: #fff; text-align: center; }
.strip-row .mark.ok { background: #2e8b57; }
.strip-row .mark.bad { background: var(--danger); }
.overall { margin: 10px 0 0; }
[hidden] { display: none !important; }
</style>
</head>
<body>
<main>
  <h1>Vinyl-Morph</h1>

  <div id="get-app" class="card app-banner" hidden>
    <span style="flex:1">On Android, the <a href="__APK_URL__">Vinyl-Morph app</a> finds this computer by
      itself and saves results to your gallery.</span>
    <button id="get-app-close" type="button" aria-label="Hide this">&times;</button>
  </div>

  <section id="login" class="card" hidden>
    <form id="login-form">
      <label for="pin">PIN</label>
      <input id="pin" type="tel" inputmode="numeric" autocomplete="one-time-code" maxlength="6"
             placeholder="6 digits">
      <p class="hint">Shown on the computer, in Vinyl-Morph's Phone Access window (or the
        terminal you started it from).</p>
      <p id="login-error" class="error" hidden></p>
      <p><button class="primary" type="submit">Connect</button></p>
    </form>
  </section>

  <div id="app" hidden>
    <section class="card">
      <div id="picker" class="picker" role="button" tabindex="0">
        <span id="picker-text">Tap to take or choose photos</span>
        <img id="preview" alt="Your photo" hidden>
        <span id="marker1" class="marker" hidden>1</span>
        <span id="marker2" class="marker" hidden>2</span>
        <span id="more-photos" class="more" hidden></span>
      </div>
      <input id="file" type="file" accept="image/*" multiple hidden>
      <div id="photo-strip" class="strip-row" role="group" aria-label="Your photos" hidden></div>
      <p id="photos-hint" class="hint" hidden></p>

      <div id="valve-section" hidden>
        <label>Valve</label>
        <div id="valve-modes" class="segments" role="group" aria-label="Valve placement">
          <button type="button" data-mode="auto">Automatic</button>
          <button type="button" data-mode="hand">Place by hand</button>
        </div>
        <p id="valve-hint" class="hint" hidden></p>
        <p id="change-photo-row" hidden><button id="change-photo" type="button" class="secondary"
           style="width:100%">Change photo</button></p>
      </div>

      <label>What's in the photo?</label>
      <div id="subject-types" class="segments" role="group" aria-label="Subject type"></div>
      <input id="subject" type="text" maxlength="80" placeholder="Optional, e.g. white puppy"
             aria-label="Describe it" style="margin-top:10px">

      <label for="finish">Finish</label>
      <div class="row">
        <select id="finish"></select>
        <input id="tint" type="color" value="#00afff" aria-label="Tint colour" hidden style="flex:0 0 56px">
      </div>

      <div class="row">
        <div><label for="quality">Quality</label><select id="quality"></select></div>
        <div><label for="variations">Results</label><select id="variations"></select></div>
      </div>
      <p class="hint">With 2 or 4 results, the most toy-like one is kept.</p>

      <label for="background">Background</label>
      <select id="background"></select>

      <p id="look-hint" class="hint">Gloss, seams and the other look settings come from Vinyl-Morph on the computer.</p>
      <p id="form-error" class="error" hidden></p>
      <p id="retry-row" hidden><button id="retry" type="button" class="secondary" style="width:100%"></button></p>
      <p><button id="morph" class="primary" disabled>Morph!</button></p>
    </section>

    <section id="progress-card" class="card" hidden>
      <p id="progress-text" style="margin-top:0">Uploading...</p>
      <progress id="progress-bar" max="1" value="0"></progress>
      <div id="overall" class="overall" hidden>
        <p id="overall-text" class="hint" style="margin:0 0 4px"></p>
        <progress id="overall-bar" max="1" value="0"></progress>
      </div>
      <p><button id="cancel" class="secondary" style="width:100%">Cancel</button></p>
    </section>

    <section id="result-card" class="card result" hidden>
      <img id="result" alt="The vinyl toy">
      <p class="hint">Touch and hold the picture to see your photo.</p>
      <div class="row" style="margin-top:12px">
        <a id="save" class="button secondary" download>Save</a>
        <button id="share" class="secondary" hidden>Share</button>
        <button id="again" class="secondary">Morph again</button>
      </div>
      <div id="model-box" class="model">
        <button id="make3d" class="secondary" style="width:100%">Make 3D model</button>
        <p class="hint" id="model-hint">A model you can turn around, save, or 3D-print. The back is a guess.</p>
        <p id="model-text" class="hint" hidden></p>
        <progress id="model-bar" max="1" value="0" hidden></progress>
        <p id="model-error" class="error" hidden></p>
        <div id="model-ready" hidden>
          <video id="turntable" autoplay loop muted playsinline hidden></video>
          <img id="turntable-img" class="turntable" alt="The toy turning around" hidden>
          <div id="ar-row" hidden>
            <a id="ar" class="ar" rel="ar"><img id="ar-img" alt="View in your room"></a>
            <p class="hint" style="margin-top:4px">Tap the picture to see the toy in your room (AR).</p>
          </div>
          <div class="row" style="margin-top:12px">
            <a id="save-video" class="button secondary" download>Save video</a>
            <a id="save-glb" class="button secondary" download>Save 3D model</a>
          </div>
        </div>
      </div>
    </section>

    <section id="recent-card" class="card" hidden>
      <label style="margin-top:0">Earlier results</label>
      <div id="recent" class="strip"></div>
    </section>
    <p><button id="logout" type="button" class="secondary" style="width:100%">Log out</button></p>
  </div>
</main>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem("vm." + k); return v === null ? d : v; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("vm." + k, v); } catch (e) {} },
};
// photo: the first (or only) photo chosen; photos/photoUrls: all of them, morphed in order
let photo = null, photoUrl = null, photos = [], photoUrls = [], job = null, opts = null,
    subjectType = store.get("subject_type", "custom"), stopBatch = false;
// With several photos, each keeps its own subject type, description and
// valve positions; `current` is the one shown and edited. `outcome` is
// "done" or "failed" once a batch has morphed it.
let items = [], current = 0;
// Valves placed by hand: positions on the photo, 0..1 (the desktop's defaults to start)
const VALVE_START = [[0.72, 0.75], [0.32, 0.36]];
let valveMode = store.get("valve_mode", "auto"), valves = VALVE_START.map((p) => p.slice());

async function api(path, init) {
  const r = await fetch(path, Object.assign({ credentials: "same-origin" }, init || {}));
  let data = null;
  try { data = await r.json(); } catch (e) {}
  if (r.status === 401) { showLogin(); throw new Error("Enter the PIN"); }
  if (!r.ok) throw new Error((data && data.error) || ("Error " + r.status));
  return data;
}

function showLogin() { $("login").hidden = false; $("app").hidden = true; $("pin").focus(); }

// An Android browser (not the app itself): mention the app, until it's hidden.
const ANDROID = /Android/i.test(navigator.userAgent);
$("get-app").hidden = !ANDROID || !!window.VinylMorphApp || store.get("hide_app", "") === "1";
$("get-app-close").onclick = () => { $("get-app").hidden = true; store.set("hide_app", "1"); };

async function start() {
  const s = await (await fetch("/api/session")).json();
  if (!s.authorized) return showLogin();
  opts = await api("/api/options");
  $("login").hidden = true; $("app").hidden = false;
  fillSelect("finish", opts.finishes, store.get("finish", "natural"));
  fillSelect("quality", opts.qualities, store.get("quality", "balanced"));
  fillSelect("variations", opts.variations.map((v) => [String(v), v === 1 ? "1" : v + ", keep the best"]),
             store.get("variations", "1"));
  fillSelect("background", opts.backgrounds, store.get("background", "original"));
  $("tint").value = store.get("tint", "#00afff");
  $("subject").value = store.get("subject", "");
  const seg = $("subject-types"); seg.textContent = "";
  for (const [key, label] of opts.subject_types) {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = label; b.dataset.key = key;
    b.onclick = () => { subjectType = key; if (photos.length <= 1) store.set("subject_type", key); markSegments(); };
    seg.appendChild(b);
  }
  if (opts.lora) $("look-hint").textContent = "Gloss, seams and the other look settings come from " +
    "Vinyl-Morph on the computer, with its pooltoy LoRA " + opts.lora + ".";
  for (const b of $("valve-modes").children)
    b.onclick = () => { valveMode = b.dataset.mode; store.set("valve_mode", valveMode); syncValves(); };
  markSegments(); syncTint(); syncValves(); loadRecent();
  takeShared();
}

// Photos shared into the Android app (Share → Vinyl-Morph) arrive through it.
function takeShared() {
  if (!APP || !APP.sharedCount) return;
  const files = [];
  for (let i = 0, n = APP.sharedCount(); i < n; i++) {
    const data = APP.sharedPhoto(i);  // a data: URL
    if (!data) continue;
    const comma = data.indexOf(","), type = data.slice(5, data.indexOf(";")) || "image/jpeg";
    const bytes = Uint8Array.from(atob(data.slice(comma + 1)), (c) => c.charCodeAt(0));
    files.push(new File([bytes], "shared-" + (i + 1), { type: type }));
  }
  APP.sharedTaken();
  if (files.length) setPhotos(files);
}
window.vinylMorphShared = takeShared;  // the app calls it when more photos are shared

function valveCount() { return opts ? opts.valves : 0; }
function placing() { return valveMode === "hand" && valveCount() > 0 && !!photo; }

// Where the photo is drawn inside the picker (object-fit: contain leaves bars).
function photoBox() {
  const img = $("preview");
  const w = img.clientWidth, h = img.clientHeight, nw = img.naturalWidth, nh = img.naturalHeight;
  if (!nw || !nh || !w || !h) return null;
  const scale = Math.min(w / nw, h / nh);
  return { left: img.offsetLeft + (w - nw * scale) / 2, top: img.offsetTop + (h - nh * scale) / 2,
           width: nw * scale, height: nh * scale };
}

function syncValves() {
  const n = valveCount();
  $("valve-section").hidden = n === 0;
  for (const b of $("valve-modes").children) b.setAttribute("aria-pressed", String(b.dataset.mode === valveMode));
  const hand = placing();
  $("picker").classList.toggle("placing", hand);
  $("change-photo-row").hidden = !hand;
  const hint = $("valve-hint");
  hint.hidden = valveMode !== "hand" || n === 0;
  hint.textContent = !photo ? "Choose a photo, then tap it where the valve should go."
    : photos.length > 1 ? "Tap the photo where the valve should go. Each photo keeps its own; choose one below to place its valve."
    : n === 2 ? "Tap the photo to move the nearer valve. The computer's settings use two."
    : "Tap the photo where the valve should go.";
  const box = hand ? photoBox() : null;
  [$("marker1"), $("marker2")].forEach((m, i) => {
    m.hidden = !box || i >= n;
    if (box) { m.style.left = (box.left + valves[i][0] * box.width) + "px";
               m.style.top = (box.top + valves[i][1] * box.height) + "px"; }
  });
  $("marker1").textContent = n === 2 ? "1" : "";
}

function placeValve(ev) {
  const box = photoBox();
  if (!box) return;
  const r = $("picker").getBoundingClientRect();
  const x = (ev.clientX - r.left - box.left) / box.width, y = (ev.clientY - r.top - box.top) / box.height;
  if (x < 0 || x > 1 || y < 0 || y > 1) return;  // on the bars beside the photo
  let i = 0;
  if (valveCount() === 2) {
    const d = (p) => (p[0] - x) ** 2 + (p[1] - y) ** 2;
    i = d(valves[1]) < d(valves[0]) ? 1 : 0;
  }
  valves[i] = [x, y];
  syncValves();
}

function fillSelect(id, items, chosen) {
  const sel = $(id); sel.textContent = "";
  for (const [value, label] of items) {
    const o = document.createElement("option"); o.value = value; o.textContent = label; sel.appendChild(o);
  }
  if ([...sel.options].some((o) => o.value === chosen)) sel.value = chosen;
  sel.onchange = () => { store.set(id, sel.value); syncTint(); };
}
function markSegments() {
  for (const b of $("subject-types").children) b.setAttribute("aria-pressed", String(b.dataset.key === subjectType));
}
function syncTint() { $("tint").hidden = !(opts && opts.tinted_finishes.includes($("finish").value)); }
function showError(id, msg) { const e = $(id); e.textContent = msg; e.hidden = !msg; }

$("login-form").onsubmit = async (ev) => {
  ev.preventDefault();
  showError("login-error", "");
  const r = await fetch("/api/login", { method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pin: $("pin").value }) });
  if (r.ok) {
    // Logged in, but the browser may not have kept the cookie (for one, an
    // old encrypted session on this address can block it).
    if (!(await (await fetch("/api/session")).json()).authorized)
      return showError("login-error", "The PIN was right, but this browser didn't keep the login. " +
                       "Clear this site's cookies, or turn Encrypt the connection back on, then try again.");
    return start();
  }
  let msg = "That didn't work.";
  try { msg = (await r.json()).error || msg; } catch (e) {}
  showError("login-error", msg);
};

$("picker").onclick = (ev) => { if (placing()) placeValve(ev); else $("file").click(); };
$("change-photo").onclick = () => $("file").click();
// Forgets this phone's login, so a new PIN can be entered.
$("logout").onclick = async () => {
  try { await fetch("/api/logout", { method: "POST", credentials: "same-origin" }); } catch (e) {}
  $("pin").value = ""; showLogin();
};
$("preview").onload = () => syncValves();
window.addEventListener("resize", () => syncValves());
$("picker").onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); $("file").click(); } };
$("file").onchange = () => { if ($("file").files.length) setPhotos([...$("file").files]); };

function setPhotos(files) {
  photoUrls.forEach((u) => URL.revokeObjectURL(u));
  photos = files; photoUrls = files.map((f) => URL.createObjectURL(f));
  const subject = $("subject").value;
  items = photos.map((f, i) => ({ file: f, url: photoUrls[i], type: subjectType, subject: subject,
                                  valves: VALVE_START.map((p) => p.slice()), outcome: "" }));
  current = 0;
  const more = photos.length - 1;
  $("photos-hint").hidden = more === 0;
  $("photos-hint").textContent = photos.length + " photos, morphed in turn. Each keeps its own subject " +
    "and valve: tap a photo below to change its own. The other settings are shared.";
  $("more-photos").hidden = true;
  $("morph").textContent = more ? "Morph " + photos.length + " photos" : "Morph!";
  $("morph").disabled = false; showError("form-error", ""); $("retry-row").hidden = true;
  showPhoto(0);
}

// Keeps the shown photo's own choices, then shows photo i with its own.
function saveCurrent() {
  const it = items[current];
  if (!it) return;
  it.type = subjectType; it.subject = $("subject").value; it.valves = valves.map((p) => p.slice());
}
function showPhoto(i) {
  if (items.length) saveCurrent();
  current = i;
  const it = items[i];
  photo = it.file; photoUrl = it.url;
  subjectType = it.type; $("subject").value = it.subject; valves = it.valves.map((p) => p.slice());
  $("preview").src = photoUrl; $("preview").hidden = false; $("picker-text").hidden = true;
  markSegments(); drawStrip(); syncValves();
}
function drawStrip() {
  const strip = $("photo-strip");
  strip.hidden = items.length < 2;
  strip.textContent = "";
  if (items.length < 2) return;
  items.forEach((it, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.setAttribute("aria-pressed", String(i === current));
    b.setAttribute("aria-label", "Photo " + (i + 1) + (it.outcome === "failed" ? ", failed" : it.outcome === "done" ? ", done" : ""));
    const img = document.createElement("img"); img.src = it.url; img.alt = "";
    b.appendChild(img);
    if (it.outcome) {
      const m = document.createElement("span");
      m.className = "mark " + (it.outcome === "done" ? "ok" : "bad");
      m.textContent = it.outcome === "done" ? "\u2713" : "!";
      b.appendChild(m);
    }
    b.onclick = () => showPhoto(i);
    strip.appendChild(b);
  });
}
$("subject").onchange = () => store.set("subject", $("subject").value);
$("tint").onchange = () => store.set("tint", $("tint").value);

$("morph").onclick = () => morph();
$("again").onclick = () => morph();

$("retry").onclick = () => morph(items.filter((it) => it.outcome === "failed"));

// Morphs the given photos in turn (all of them by default), each with its own
// subject and valve and the shared settings.
async function morph(list) {
  if (!photo) return;
  saveCurrent();
  if (!list || !list.length) list = items.slice();
  showError("form-error", ""); $("retry-row").hidden = true;
  const shared = { finish: $("finish").value, quality: $("quality").value,
                   variations: $("variations").value, background: $("background").value };
  if (!$("tint").hidden) shared.tint = $("tint").value;
  const fmt = (p) => p[0].toFixed(4) + "," + p[1].toFixed(4);
  stopBatch = false;
  batch = list.length > 1 ? { total: list.length, done: 0, started: Date.now(), current: 0 } : null;
  const total = list.length;
  let last = null, lastUrl = "", failures = [];
  for (let i = 0; i < list.length && !stopBatch; i++) {
    const it = list[i];
    const q = new URLSearchParams(Object.assign({ subject_type: it.type, subject: it.subject.trim() }, shared));
    if (valveMode === "hand" && valveCount() > 0) {
      q.set("valve", fmt(it.valves[0]));
      if (valveCount() === 2) q.set("valve2", fmt(it.valves[1]));
    }
    batchPrefix = batch ? "Photo " + (items.indexOf(it) + 1) + " of " + items.length + ": " : "";
    if (batch) { batch.current = Date.now(); syncOverall(0); }
    appBusy(total > 1 ? "Morphing photo " + (i + 1) + " of " + total : "Morphing your photo");
    setBusy(true, batchPrefix + "Uploading the photo...");
    let s;
    try {
      job = await api("/api/morph?" + q, { method: "POST", body: it.file,
        headers: { "Content-Type": it.file.type || "application/octet-stream" } });
      s = await waitForJob();
    } catch (e) {
      it.outcome = "failed"; failures.push(batchPrefix + e.message);
      if (!batch) break;  // a single photo: show the error
      batch.done++;
      continue;
    }
    if (batch) batch.done++;
    if (s.state === "done") {
      it.outcome = "done"; last = s; lastUrl = it.url;
      appKeep(s);
      if (batch) loadRecent();  // finished ones show up below as they come
    } else if (s.state === "failed") {
      it.outcome = "failed"; failures.push(batchPrefix + s.message);
    } else break;  // cancelled: the rest are skipped too
    drawStrip();
  }
  batchPrefix = ""; batch = null;
  setBusy(false); drawStrip();
  appFinished(list, failures, total);
  showError("form-error", failures.join("\n"));
  const failed = items.filter((it) => it.outcome === "failed").length;
  $("retry-row").hidden = items.length < 2 || failed === 0;
  $("retry").textContent = failed === 1 ? "Retry the failed photo" : "Retry the " + failed + " failed photos";
  if (last) showResult(last, lastUrl);
}

// The Android app keeps itself awake while photos are morphed (or Android
// would pause the page, and a batch with it) and says when they're done.
function appBusy(text) {
  const app = window.VinylMorphApp;
  if (app && typeof app.busy === "function") app.busy(text);
}

// The app keeps its own copy of each toy, for when this computer has forgotten it
function appKeep(s) {
  const app = window.VinylMorphApp;
  if (app && typeof app.keep === "function")
    app.keep(location.origin + "/api/jobs/" + s.id + "/result", "vinyl-morph-" + s.seed + ".png");
}

// ...and its 3D model, once made, for AR with this computer off
const modelsKept = new Set();
function appKeepModel(s, path) {
  const app = window.VinylMorphApp;
  if (!app || typeof app.keepModel !== "function" || modelsKept.has(s.id)) return;
  modelsKept.add(s.id);
  app.keepModel(location.origin + path, "vinyl-morph-" + s.seed + ".png");
}

function appFinished(list, failures, total) {
  const app = window.VinylMorphApp;
  if (!app || typeof app.finished !== "function") return;
  const done = list.filter((it) => it.outcome === "done").length;
  const failed = list.filter((it) => it.outcome === "failed").length;
  let title = "", text = "";
  if (done === 0 && failed === 0) {
    // cancelled: nothing to say
  } else if (total === 1) {
    title = done ? "Your toy is ready" : "The morph didn't work";
    text = done ? "Tap to see it." : (failures[0] || "Tap to try again.");
  } else {
    title = done === 1 ? "1 of " + total + " toys is ready" : done + " of " + total + " toys are ready";
    text = failed ? failed + " didn't work. Tap to see them." : "Tap to see them.";
  }
  app.finished(title, text);
}

// Overall progress through a batch: photos done plus the current one's share,
// and the time left, from how long the finished ones took.
let batch = null;
function syncOverall(fraction) {
  $("overall").hidden = !batch;
  if (!batch) return;
  const doneish = batch.done + Math.min(Math.max(fraction, 0), 1);
  $("overall-bar").max = batch.total; $("overall-bar").value = doneish;
  let text = batch.done + " of " + batch.total + " done";
  if (batch.done > 0) {
    const per = (batch.current - batch.started) / batch.done;  // the finished ones' average
    const left = Math.max(0, per * (batch.total - batch.done) - (Date.now() - batch.current));
    const min = Math.round(left / 60000);
    text += left < 45000 ? ", almost finished" : min <= 1 ? ", about a minute left" : ", about " + min + " minutes left";
  }
  $("overall-text").textContent = text;
}

let batchPrefix = "";
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

// Follows the job until it's done, failed or cancelled, showing its progress.
async function waitForJob() {
  for (;;) {
    const s = await api("/api/jobs/" + job.id);
    job = s;
    if (s.state === "queued") {
      $("progress-text").textContent = batchPrefix +
        (s.position > 1 ? "Waiting: " + (s.position - 1) + " ahead of you..." : s.message);
      $("progress-bar").removeAttribute("value");
    } else if (s.state === "running") {
      $("progress-text").textContent = batchPrefix + s.message;
      if (s.download > 0) { $("progress-bar").max = 1; $("progress-bar").value = s.download; }
      else if (s.steps) { $("progress-bar").max = s.steps * s.count; $("progress-bar").value = (s.result - 1) * s.steps + s.step; }
      if (batch && s.steps) syncOverall(((s.result - 1) * s.steps + s.step) / (s.steps * s.count));
    } else {
      job = null;
      return s;
    }
    await sleep(700);
  }
}

function setBusy(busy, text) {
  $("morph").disabled = busy || !photo; $("again").disabled = busy;
  $("progress-card").hidden = !busy;
  if (!busy) $("overall").hidden = true;
  if (text) $("progress-text").textContent = text;
  $("progress-bar").removeAttribute("value");
  $("cancel").disabled = false;
}

$("cancel").onclick = async () => {
  if (!job) return;
  stopBatch = true;
  $("cancel").disabled = true; $("progress-text").textContent = "Cancelling...";
  try { await api("/api/jobs/" + job.id + "/cancel", { method: "POST" }); } catch (e) {}
};

function showResult(s, beforeUrl) {
  const url = "/api/jobs/" + s.id + "/result";
  $("result").src = url; $("result").dataset.after = url;
  $("result").dataset.before = beforeUrl === undefined ? (photoUrl || "") : beforeUrl;
  $("save").href = url + "?download=1";
  $("save").setAttribute("download", "vinyl-morph-" + s.seed + ".png");
  $("result-card").hidden = false;
  $("share").hidden = !(APP || (navigator.canShare && window.File));
  $("result-card").scrollIntoView({ behavior: "smooth", block: "start" });
  shown = s;
  showModel(s);
  loadRecent();
}

// ---- 3D model of the result shown
let shown = null, modelTimer = null;
const APP = window.VinylMorphApp;  // inside the Android app: it shares and opens AR itself
const absolute = (path) => new URL(path, location.href).href;
const canAR = (() => { const a = document.createElement("a"); return a.relList && a.relList.supports && a.relList.supports("ar"); })();

function showModel(s) {
  clearTimeout(modelTimer);
  const m = s.model || { state: "", files: [], possible: false };
  const base = "/api/jobs/" + s.id + "/model";
  const working = m.state === "queued" || m.state === "running";
  $("make3d").hidden = m.state === "done" || working;
  $("make3d").disabled = !m.possible;
  $("model-hint").textContent = m.possible ? "A model you can turn around, save, or 3D-print. The back is a guess."
                                           : "Only the latest results can be made 3D. Morph the photo again.";
  $("model-hint").hidden = m.state === "done" || working;
  $("model-text").hidden = !working; $("model-bar").hidden = !working;
  $("model-error").hidden = m.state !== "failed";
  if (m.state === "failed") $("model-error").textContent = m.message;
  if (working) {
    $("model-text").textContent = m.message;
    if (m.progress > 0) $("model-bar").value = m.progress; else $("model-bar").removeAttribute("value");
    modelTimer = setTimeout(pollModel, 1000);
  }
  $("model-ready").hidden = m.state !== "done";
  if (m.state === "done") {
    const video = m.files.includes(".mp4") ? ".mp4" : ".webp";
    const v = $("turntable"), im = $("turntable-img");
    v.hidden = video !== ".mp4"; im.hidden = video === ".mp4";
    if (video === ".mp4") { if (v.dataset.src !== base + ".mp4") { v.dataset.src = base + ".mp4"; v.src = base + ".mp4"; } }
    else im.src = base + ".webp";
    $("save-video").href = base + video + "?download=1";
    $("save-video").setAttribute("download", "vinyl-morph-" + s.seed + "-turntable" + video);
    $("save-glb").href = base + ".glb?download=1";
    appKeepModel(s, base + ".glb");
    $("save-glb").setAttribute("download", "vinyl-morph-" + s.seed + ".glb");
    const quickLook = canAR && m.files.includes(".usdz");  // iPhone and iPad
    // Android browsers open Google's AR viewer, which fetches the model itself:
    // plain HTTP only, as it won't accept this computer's own certificate.
    const sceneViewer = !APP && !quickLook && ANDROID && location.protocol === "http:" && !!m.ar;
    $("ar-row").hidden = APP ? !m.ar : !(quickLook || sceneViewer);
    $("ar").href = APP ? "#" : sceneViewer ? sceneViewerLink(absolute(m.ar)) : base + ".usdz";
    $("ar-img").src = "/api/jobs/" + s.id + "/thumb";
    $("ar").onclick = APP ? (ev) => { ev.preventDefault(); APP.viewInRoom(absolute(m.ar)); } : null;
    // The turning model opens AR too: it's the picture people tap.
    const toRoom = $("ar-row").hidden ? null : () => $("ar").click();
    $("turntable").onclick = toRoom; $("turntable-img").onclick = toRoom;
    $("turntable").style.cursor = $("turntable-img").style.cursor = toRoom ? "pointer" : "";
  }
}

function sceneViewerLink(model) {
  return "intent://arvr.google.com/scene-viewer/1.0?file=" + encodeURIComponent(model) +
    "&mode=ar_preferred&title=Vinyl-Morph#Intent;scheme=https;" +
    "package=com.google.android.googlequicksearchbox;action=android.intent.action.VIEW;" +
    "S.browser_fallback_url=" + encodeURIComponent(location.href) + ";end;";
}

async function pollModel() {
  if (!shown) return;
  try { shown = await api("/api/jobs/" + shown.id); } catch (e) { return; }
  showModel(shown);
}

$("make3d").onclick = async () => {
  if (!shown) return;
  $("make3d").disabled = true; $("model-error").hidden = true;
  try { shown = await api("/api/jobs/" + shown.id + "/model", { method: "POST" }); }
  catch (e) { $("make3d").disabled = false; showError("model-error", e.message); return; }
  showModel(shown);
};

const img = $("result");
const showBefore = () => { if (img.dataset.before) img.src = img.dataset.before; };
const showAfter = () => { if (img.dataset.after) img.src = img.dataset.after; };
img.addEventListener("pointerdown", showBefore);
for (const ev of ["pointerup", "pointerleave", "pointercancel"]) img.addEventListener(ev, showAfter);
img.addEventListener("contextmenu", (ev) => ev.preventDefault());

$("share").onclick = async () => {
  if (APP) { APP.share(absolute(img.dataset.after), $("save").getAttribute("download")); return; }
  try {
    const blob = await (await fetch(img.dataset.after, { credentials: "same-origin" })).blob();
    const file = new File([blob], $("save").getAttribute("download"), { type: "image/png" });
    if (navigator.canShare({ files: [file] })) await navigator.share({ files: [file], title: "Vinyl-Morph" });
  } catch (e) {}
};

async function loadRecent() {
  let items = [];
  try { items = await api("/api/jobs"); } catch (e) { return; }
  const strip = $("recent"); strip.textContent = "";
  for (const s of items) {
    const t = document.createElement("img");
    t.src = "/api/jobs/" + s.id + "/thumb"; t.alt = s.subject || "Earlier result"; t.loading = "lazy";
    t.onclick = () => showResult(s, "");
    strip.appendChild(t);
  }
  $("recent-card").hidden = items.length < 2;
}

start().catch((e) => showError("login-error", e.message));
</script>
</body>
</html>
""".replace("__APK_URL__", android_apk_url())


def serve(engine, port: int = DEFAULT_PORT, host: str = "0.0.0.0",
          print_fn: Callable[[str], None] = lambda text: print(text, flush=True),
          base: Optional[MorphParams] = None, cert_dir: Optional[str] = None) -> None:
    """Runs phone access from the command line until Ctrl+C. `base`: the look
    options given on the command line (gloss, LoRA...). `cert_dir`: serve
    HTTPS with a certificate kept there."""
    base = base or MorphParams()
    tls = ensure_certificate(cert_dir, local_address()) if cert_dir else None
    import results_store
    store = results_store.ResultStore(os.path.join(results_store.data_dir(), "phone"), KEEP_JOBS)
    server = PhoneServer(MorphService(engine, store=store), host=host, port=port, base_params=lambda: base, tls=tls,
                         discovery_port=DISCOVERY_PORT)
    note = ("\nThe phone warns about the certificate the first time: it is this computer's own. "
            "Choose to continue (Advanced → Proceed, or Show Details → visit this website)."
            if tls else "")
    away = server.away_url()
    away_note = f"\nAway from home, a phone on your Tailscale network can open {away}" if away else ""
    print_fn(f"Phone access is on. On a phone on the same network, scan this code or open\n\n"
             f"    {server.url()}\n\n{qr_text(server.url())}\n\n"
             f"and enter the PIN {server.pin}. Press Ctrl+C to stop.{away_note}{note}")
    server.start_discovery()
    try:
        server.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
