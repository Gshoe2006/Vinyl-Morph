"""Device choice, low memory mode, output size and edge softness. Needs
PyTorch and Pillow, so it is skipped without them (as in CI); no models load."""
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")
backend = pytest.importorskip("backend")

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402


def test_edge_map_traces_the_subject_only():
    img = Image.new("RGB", (64, 64), (38, 40, 44))
    img.paste((240, 120, 30), (8, 8, 28, 28))    # the subject
    img.paste((240, 240, 240), (40, 40, 60, 60))  # something outside the mask
    mask = Image.new("L", (64, 64), 0)
    mask.paste(255, (4, 4, 32, 32))
    edges = np.asarray(backend.InflatoEngine._edge_map(img, mask).convert("L")) > 0
    assert edges[:34, :34].any() and not edges[38:, 38:].any()
    assert backend.InflatoEngine._control_images("depth", "edges") == ["depth", "edges"]
    assert backend.InflatoEngine._control_images("depth", None) == "depth"  # SD 1.5


def test_the_fur_edge_map_keeps_the_outline_not_the_strands():
    rng = np.random.default_rng(0)
    img = Image.new("RGB", (128, 128), (38, 40, 44))
    img.paste((200, 170, 120), (16, 16, 112, 112))           # a tan body
    fur = np.asarray(img).copy()
    for x in range(20, 108, 4):                              # thin dark strands across it
        fur[20:108, x:x + 2] = (40, 30, 20) + rng.integers(0, 10, 3)
    img = Image.fromarray(fur)
    sharp = np.asarray(backend.InflatoEngine._edge_map(img, None).convert("L")) > 0
    soft = np.asarray(backend.InflatoEngine._edge_map(
        img, None, backend.FUR_EDGE_SIGMA).convert("L")) > 0
    inside = (slice(28, 100), slice(28, 100))
    assert sharp[inside].sum() > 4 * soft[inside].sum()      # the strands fade out
    assert soft[60, 10:22].any()                            # the outline stays


def test_valve_points_follow_design_count_and_placement():
    engine = backend.InflatoEngine.__new__(backend.InflatoEngine)  # no models needed
    mask = Image.new("L", (100, 200), 0)
    mask.paste(255, (20, 20, 80, 180))
    P = backend.MorphParams
    assert engine._valve_points(P(valve_style="none", extra_valve=True), mask, (100, 200)) == []
    one = engine._valve_points(P(), mask, (100, 200))
    two = engine._valve_points(P(extra_valve=True), mask, (100, 200))
    assert len(one) == 1 and two[0] == one[0] and len(two) == 2
    (x1, y1), (x2, y2) = two
    assert y2 < y1 and x2 < x1  # the second sits higher, on the other side
    placed = engine._valve_points(
        P(manual_valve=True, valve_xy=(0.5, 0.5), extra_valve=True, valve2_xy=(0.25, 0.1)),
        mask, (100, 200))
    assert placed == [(50, 100), (25, 20)]


def test_every_valve_design_paints_a_guide():
    plain = Image.new("RGB", (200, 200), (38, 40, 44))
    stamps = {style: backend.InflatoEngine._stamp_valve_guide(plain, (100, 100), style)
              for style in ("classic", "stem", "boston")}
    for style, img in stamps.items():
        assert img.getpixel((100, 100)) != plain.getpixel((100, 100)), style
    as_bytes = {style: img.tobytes() for style, img in stamps.items()}
    assert len(set(as_bytes.values())) == 3  # each design looks different


def test_valve_outlines_go_into_the_edge_map():
    # Otherwise the edge guide reads the valve's spot as plain body and erases it.
    blank = Image.new("RGB", (200, 200), (0, 0, 0))
    for style in ("classic", "stem", "boston"):
        drawn = np.asarray(backend.InflatoEngine._draw_valve_edges(blank, (100, 120), style).convert("L"))
        assert (drawn > 0).sum() > 50, style
        assert drawn[:20].max() == 0  # only around the valve


class FakeLoraPipe:
    """Records what the engine asks of the pipeline's LoRA adapters."""

    def __init__(self):
        self.calls = []
        self.scheduler = types.SimpleNamespace(config={"num_train_timesteps": 1000})

    def enable_lora(self):
        self.calls.append("enable")

    def disable_lora(self):
        self.calls.append("disable")

    def set_adapters(self, names, adapter_weights):
        self.calls.append(("set", list(names), list(adapter_weights)))


def test_turbo_stacks_with_the_pooltoy_lora_and_restores_the_scheduler():
    engine = backend.InflatoEngine.__new__(backend.InflatoEngine)
    engine.pipe = FakeLoraPipe()
    engine._loaded_lora, engine._turbo_loaded, engine._default_scheduler = "/x.safetensors", True, None
    own = engine.pipe.scheduler

    engine._use_adapters(True, 0.7)
    assert engine.pipe.calls[-1] == ("set", ["user", "turbo"], [0.7, 1.0])
    assert type(engine.pipe.scheduler).__name__ == "LCMScheduler"

    engine._use_adapters(False, 0.7)  # back to Balanced: the LoRA alone, own scheduler
    assert engine.pipe.calls[-1] == ("set", ["user"], [0.7])
    assert engine.pipe.scheduler is own

    engine._loaded_lora = None  # LoRA removed, Turbo still loaded but not wanted
    engine._use_adapters(False, 0.7)
    assert engine.pipe.calls[-1] == "disable"


def test_the_cut_out_keeps_the_painted_toy_but_not_empty_backdrop():
    subject = Image.new("L", (100, 100), 0)
    subject.paste(255, (20, 10, 80, 90))
    render = Image.new("RGB", (100, 100), backend.STUDIO_BG)
    render.paste((230, 220, 200), (20, 10, 80, 70))        # pale vinyl body
    head_only = Image.new("L", (100, 100), 0)
    head_only.paste(255, (20, 10, 80, 30))                 # rembg found the head only
    fixed = backend.InflatoEngine._guard_alpha(head_only, subject, render)
    assert fixed.getpixel((50, 50)) == 255   # the pale body is back
    assert fixed.getpixel((50, 82)) == 0     # plain backdrop inside the outline stays out
    good = Image.new("L", (100, 100), 0)
    good.paste(255, (15, 5, 85, 95))
    assert backend.InflatoEngine._guard_alpha(good, subject, render).tobytes() == good.tobytes()


def test_picking_prefers_kept_hair_only_when_the_photo_shows_hair():
    engine = backend.InflatoEngine.__new__(backend.InflatoEngine)
    imgs = [Image.new("RGB", (10, 10)) for _ in range(2)]
    toy = torch.tensor([[0.30, 0.30, 0.20, 0.20, 0.20],     # result 0 a bit more toy-like
                        [0.28, 0.28, 0.20, 0.20, 0.20]])

    def fake_sims(images, texts, photo_hair=0.03):
        if texts == backend.HAIR_TEXTS:  # [photo, result 0, result 1]: hair minus hat
            diffs = [photo_hair, -0.04, 0.02]               # result 0 lost the hair
            return torch.tensor([[d, 0.0] for d in diffs])
        return toy

    engine._clip_sims = fake_sims
    plain = engine.toy_scores(imgs)
    assert plain[0] > plain[1]                              # toy look alone picks result 0
    hair = engine.toy_scores(imgs, source=imgs[0], keep_hair=True)
    assert hair[1] > hair[0]                                # kept hair wins for a person
    engine._clip_sims = lambda images, texts: fake_sims(images, texts, photo_hair=-0.03)
    hat = engine.toy_scores(imgs, source=imgs[0], keep_hair=True)
    assert hat == pytest.approx(plain)                      # a hat in the photo: no change


def test_picking_keeps_a_persons_skin_tone(monkeypatch):
    engine = backend.InflatoEngine.__new__(backend.InflatoEngine)
    imgs = [Image.new("RGB", (100, 100)) for _ in range(2)]

    def fake_sims(images, texts):
        if texts == backend.SKIN_TEXTS:  # [photo, result 0, result 1]: darker minus lighter
            return torch.tensor([[d, 0.0] for d in (0.05, -0.01, 0.045)])  # result 0 lighter
        if texts == backend.HAIR_TEXTS:
            return torch.zeros(len(images), 2)
        return torch.tensor([[0.30] * 5, [0.28] * 5])      # result 0 a bit more toy-like

    engine._clip_sims = fake_sims
    monkeypatch.setattr(backend.InflatoEngine, "_detect_face",
                        staticmethod(lambda image: (30, 20, 70, 60)))  # 40% of the width
    assert engine.skin_tone_changes(imgs, imgs[0]) == pytest.approx([0.06, 0.005])
    scores = engine.toy_scores(imgs, source=imgs[0], keep_hair=True)
    assert scores[1] > scores[0]
    monkeypatch.setattr(backend.InflatoEngine, "_detect_face",
                        staticmethod(lambda image: (45, 20, 55, 30)))  # a small face: not judged
    assert engine.skin_tone_changes(imgs, imgs[0]) == [0.0, 0.0]


def test_a_persons_valve_avoids_what_they_hold():
    mask = Image.new("L", (300, 400), 0)
    d = ImageDraw.Draw(mask)
    d.ellipse((120, 10, 180, 70), fill=255)            # head
    d.rectangle((100, 70, 200, 260), fill=255)         # torso
    d.rectangle((110, 260, 190, 395), fill=255)        # legs
    d.ellipse((60, 200, 170, 300), fill=255)           # a guitar body at the lap
    d.rectangle((170, 215, 295, 230), fill=255)        # its neck, out to the right
    x, y = backend.InflatoEngine._find_auto_valve_point(mask, person=True)
    assert 130 <= y <= 205 and 100 <= x <= 200          # on the chest, inside the torso
    x2, y2 = backend.InflatoEngine._find_auto_second_valve_point(mask, person=True)
    assert y2 == y and x2 < x                          # the other side of the chest


def test_a_close_up_portraits_valve_stays_off_the_face():
    mask = Image.new("L", (300, 400), 0)
    d = ImageDraw.Draw(mask)
    d.ellipse((40, 0, 260, 330), fill=255)             # head and hair, filling the frame
    d.rectangle((0, 300, 299, 399), fill=255)          # shoulders, cut off by the frame
    face = (80, 60, 220, 290)
    x, y = backend.InflatoEngine._find_auto_valve_point(mask, person=True)
    assert 60 <= y <= 290                              # without the face: on the face
    x, y = backend.InflatoEngine._find_auto_valve_point(mask, person=True, face=face)
    assert 290 < y < 400 and mask.getpixel((x, y)) == 255
    x2, y2 = backend.InflatoEngine._find_auto_second_valve_point(mask, person=True, face=face)
    assert y2 == y and x2 < x


def test_a_face_well_above_the_chest_changes_nothing():
    mask = Image.new("L", (300, 400), 0)
    d = ImageDraw.Draw(mask)
    d.ellipse((120, 10, 180, 70), fill=255)            # head
    d.rectangle((100, 70, 200, 395), fill=255)         # body
    plain = backend.InflatoEngine._find_auto_valve_point(mask, person=True)
    assert backend.InflatoEngine._find_auto_valve_point(
        mask, person=True, face=(125, 15, 175, 65)) == plain


def test_no_face_is_found_in_a_plain_picture():
    assert backend.InflatoEngine._detect_face(Image.new("RGB", (200, 200), (90, 120, 160))) is None


def test_an_animals_valve_avoids_thin_legs():
    mask = Image.new("L", (200, 300), 0)
    d = ImageDraw.Draw(mask)
    d.ellipse((30, 20, 170, 190), fill=255)            # a round bird body
    d.rectangle((80, 190, 86, 290), fill=255)          # thin legs
    d.rectangle((114, 190, 120, 290), fill=255)
    x, y = backend.InflatoEngine._find_auto_valve_point(mask)
    assert y < 190 and 40 < x < 160                    # on the body, not a leg


def test_device_list_starts_with_auto_and_cpu():
    keys = [k for k, _ in backend.list_devices()]
    assert keys[:2] == [backend.DEVICE_AUTO, backend.DEVICE_CPU]


def test_missing_gpu_falls_back_to_cpu():
    assert backend.resolve_device("cuda:99") == backend.DEVICE_CPU
    assert backend.resolve_device(backend.DEVICE_CPU) == backend.DEVICE_CPU


@pytest.mark.skipif(torch.cuda.is_available(), reason="CPU dtype checks")
def test_low_memory_uses_bfloat16_on_cpu():
    engine = backend.InflatoEngine(device=backend.DEVICE_CPU, low_memory=True)
    assert engine.dtype == torch.bfloat16 and "low memory" in engine.device_label()
    assert engine.configure(backend.DEVICE_CPU, False) is True
    assert engine.dtype == torch.float32
    assert engine.configure(backend.DEVICE_CPU, False) is False  # nothing changed


def _engine_with_cache():
    engine = backend.InflatoEngine(device=backend.DEVICE_CPU)
    alpha = Image.new("L", (64, 96), 0)
    alpha.paste(255, (16, 16, 48, 80))
    engine.set_cache(backend.CachedMorphLayers(
        orig_size=(32, 48), work_img=Image.new("RGB", (64, 96), "blue"),
        morphed_studio=Image.new("RGB", (64, 96), "red"), final_alpha=alpha,
        vinyl_style="natural",
    ))
    return engine


def test_a_persons_3d_model_hides_the_face_found_in_the_photo(monkeypatch):
    import model3d
    engine = _engine_with_cache()
    c = engine.get_cache()
    c.depth = np.zeros((96, 64), np.float32)
    c.work_img = Image.new("RGB", (32, 48), "blue")  # the photo, at half the result's size
    looked_at, built = [], []
    monkeypatch.setattr(backend.InflatoEngine, "_detect_face",
                        staticmethod(lambda im: looked_at.append(im) or (8, 6, 16, 14)))
    real = model3d.build_relief
    monkeypatch.setattr(model3d, "build_relief",
                        lambda *a, **kw: built.append(kw) or real(*a, **kw))
    engine.toy_model(max_side=24)
    assert built[-1]["person"] is False and built[-1]["face"] is None and not looked_at
    c.person = True
    engine.toy_model(max_side=32)
    assert looked_at == [c.work_img]  # the photo: on the toy a valve can look like a face
    assert built[-1]["person"] is True and built[-1]["face"] == (16, 12, 32, 28)


def test_output_size_choice_is_remembered():
    engine = _engine_with_cache()
    assert engine.recomposite_cached("studio").size == (32, 48)
    assert engine.recomposite_cached(
        "studio", output_size=backend.OUTPUT_SIZE_GENERATION).size == (64, 96)
    assert engine.recomposite_cached("transparent").size == (64, 96)


def test_edge_softness_changes_the_edge_only():
    engine = _engine_with_cache()
    sharp = np.asarray(engine.recomposite_cached(
        "transparent", output_size=backend.OUTPUT_SIZE_GENERATION, edge_softness=0
    ).getchannel("A"))
    soft = np.asarray(engine.recomposite_cached("transparent", edge_softness=3).getchannel("A"))
    assert set(np.unique(sharp)) <= {0, 255}
    assert ((soft > 0) & (soft < 255)).any()
    assert soft[48, 32] == 255  # the middle stays solid


def test_export_without_upscale_follows_the_output_choices():
    engine = _engine_with_cache()
    engine.recomposite_cached("studio", output_size=backend.OUTPUT_SIZE_GENERATION)
    assert engine.export_image("studio", upscale=False).size == (64, 96)


def test_check_device_skips_the_cpu_and_caches(monkeypatch):
    assert backend.check_device("cpu") is None
    monkeypatch.setitem(backend._device_problems, "cuda:7", "invalid kernel file")
    assert backend.check_device("cuda:7") == "invalid kernel file"


def test_a_gpu_is_probed_in_a_separate_process(monkeypatch):
    import subprocess

    def answer(returncode=0, stdout="24.0\n", stderr=""):
        return lambda cmd, **kw: subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    monkeypatch.setattr(backend.subprocess, "run", answer())
    assert backend._probe_device("cuda:0") is None
    # The ROCm driver segfaulted on a Radeon 610M instead of raising an error.
    monkeypatch.setattr(backend.subprocess, "run", answer(-11, ""))
    assert "crashed" in backend._probe_device("cuda:1") and "SIGSEGV" in backend._probe_device("cuda:1")
    monkeypatch.setattr(backend.subprocess, "run", answer(
        1, "", "Traceback ...\nRuntimeError: HIP error: invalid device function\n"))
    assert backend._probe_device("cuda:1") == "RuntimeError: HIP error: invalid device function"

    def hang(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
    monkeypatch.setattr(backend.subprocess, "run", hang)
    assert "in time" in backend._probe_device("cuda:1")

    def no_python(cmd, **kw):
        raise OSError("no such file")
    monkeypatch.setattr(backend.subprocess, "run", no_python)
    monkeypatch.setattr(backend, "_probe_in_process", lambda d: "probed here")
    assert backend._probe_device("cuda:1") == "probed here"


def test_the_probe_code_runs_as_a_script():
    compile(backend._PROBE_CODE, "<probe>", "exec")


def test_automatic_skips_a_gpu_pytorch_cannot_run(monkeypatch):
    devices = [("auto", "Automatic"), ("cpu", "CPU"), ("cuda:0", "GPU 0: iGPU"), ("cuda:1", "GPU 1: dGPU")]
    monkeypatch.setattr(backend, "list_devices", lambda: devices)
    monkeypatch.setattr(backend, "check_device",
                        lambda d: "invalid kernel file" if d == "cuda:0" else None)
    assert backend.resolve_device("auto") == "cuda:1"
    monkeypatch.setattr(backend, "check_device", lambda d: "invalid kernel file")
    assert backend.resolve_device("auto") == "cpu"


def test_device_checked_knows_when_a_probe_is_needed(monkeypatch):
    devices = [("auto", "Automatic"), ("cpu", "CPU"), ("cuda:0", "GPU 0"), ("cuda:1", "GPU 1")]
    monkeypatch.setattr(backend, "list_devices", lambda: devices)
    monkeypatch.setattr(backend, "_device_problems", {"cuda:0": None})
    assert backend.device_checked("cpu")
    assert backend.device_checked("cuda:0")
    assert not backend.device_checked("cuda:1")
    assert not backend.device_checked("auto")  # cuda:1 is still unchecked
    backend._device_problems["cuda:1"] = "invalid kernel file"
    assert backend.device_checked("auto")


def _fake_rembg(monkeypatch, fail=()):
    """new_session and remove stand-ins that record which model cut what."""
    made, cuts = [], []

    def new_session(name):
        if name in fail:
            raise RuntimeError("no such model")
        made.append(name)
        return name

    def remove(image, session, **_kw):
        cuts.append(session)
        return Image.new("L", image.size, 255)

    monkeypatch.setattr(backend, "new_session", new_session)
    monkeypatch.setattr(backend, "remove", remove)
    engine = backend.InflatoEngine.__new__(backend.InflatoEngine)
    engine.rembg_session = None
    engine.cutout = backend.CUTOUT_BEST
    engine.photo_rembg_sessions = {}
    engine._photo_masks = backend.OrderedDict()
    return engine, made, cuts


def test_the_photo_cut_out_uses_birefnet_once_per_photo(monkeypatch):
    engine, made, cuts = _fake_rembg(monkeypatch)
    a = Image.new("RGB", (32, 32), (200, 10, 10))
    b = Image.new("RGB", (32, 32), (10, 200, 10))
    for photo in (a, a, b, a):
        assert engine.photo_subject_mask(photo).size == (32, 32)
    assert made == [backend.PHOTO_CUTOUT_MODEL]
    assert cuts == [backend.PHOTO_CUTOUT_MODEL] * 2  # a and b, each once
    for i in range(backend.MASK_CACHE_SIZE + 1):  # older photos drop out
        engine.photo_subject_mask(Image.new("RGB", (8, 8), (i, 0, 0)))
    assert len(engine._photo_masks) == backend.MASK_CACHE_SIZE


def test_the_photo_cut_out_falls_back_without_birefnet(monkeypatch):
    engine, made, cuts = _fake_rembg(monkeypatch, fail=(backend.PHOTO_CUTOUT_MODEL,))
    engine.photo_subject_mask(Image.new("RGB", (16, 16)))
    assert made == [backend.RESULT_CUTOUT_MODEL] and cuts == [backend.RESULT_CUTOUT_MODEL]


def test_the_fast_cut_out_uses_birefnet_lite(monkeypatch):
    engine, made, cuts = _fake_rembg(monkeypatch)
    photo = Image.new("RGB", (16, 16), (90, 60, 30))
    engine.photo_subject_mask(photo)
    engine.cutout = backend.CUTOUT_FAST
    engine.photo_subject_mask(photo)  # cut again, with the other model
    engine.photo_subject_mask(photo)
    assert made == [backend.PHOTO_CUTOUT_MODEL, backend.FAST_PHOTO_CUTOUT_MODEL]
    assert cuts == made


@pytest.mark.parametrize("cpus, model", [(4, "fast"), (8, "fast"), (12, "best"), (None, "fast")])
def test_the_automatic_cut_out_suits_the_cpu(monkeypatch, cpus, model):
    engine, _made, _cuts = _fake_rembg(monkeypatch)
    engine.cutout = backend.CUTOUT_AUTO
    monkeypatch.setattr(backend.os, "cpu_count", lambda: cpus)
    expected = backend.FAST_PHOTO_CUTOUT_MODEL if model == "fast" else backend.PHOTO_CUTOUT_MODEL
    assert engine.photo_cutout_model() == expected


def test_the_colour_check_uses_the_painted_mask(monkeypatch):
    engine, _made, cuts = _fake_rembg(monkeypatch)  # the cut-out would keep everything
    photo = Image.new("RGB", (64, 64), (200, 140, 90))
    photo.paste((235, 20, 30), (32, 0, 64, 64))           # a red ball beside the dog
    toy = Image.new("RGB", (64, 64), (210, 150, 95))
    toy.paste((235, 20, 30), (0, 48, 64, 64))             # the toy took the ball's red
    painted = Image.new("L", (128, 128), 0)               # the photo's size, not the result's
    painted.paste(255, (0, 0, 64, 128))                   # the user kept only the dog
    assert engine.new_colour_fractions([toy], photo, painted) == [pytest.approx(0.25)]
    engine._clip_sims = lambda images, texts: torch.zeros(len(images), len(texts))
    assert engine.toy_scores([toy], source=photo, check_colours=True,
                             subject_mask=painted)[0] < 0
    assert cuts == []  # the painted mask is used; no cut-out is made
    assert engine.new_colour_fractions([toy], photo) == [0.0]


def test_picking_marks_down_a_new_vivid_colour(monkeypatch):
    engine, _made, _cuts = _fake_rembg(monkeypatch)
    photo = Image.new("RGB", (64, 64), (200, 140, 90))   # a tan dog, all subject
    plain = Image.new("RGB", (64, 64), (210, 150, 95))   # the toy keeps its colour
    patched = plain.copy()
    patched.paste((235, 20, 30), (0, 40, 64, 64))        # a bright red belly
    tint = Image.new("RGB", (64, 64), (215, 135, 75))    # a somewhat richer tan
    assert engine.new_colour_fractions([plain, patched, tint], photo) == pytest.approx(
        [0.0, 0.375, 0.0])
    engine._clip_sims = lambda images, texts: torch.zeros(len(images), len(texts))
    scores = engine.toy_scores([plain, patched], source=photo, check_colours=True)
    assert scores[0] > scores[1]
    assert engine.toy_scores([plain, patched], source=photo) == [0.0, 0.0]


def test_the_colour_check_uses_the_toy_on_the_studio_grey(monkeypatch):
    # Results come on the chosen background; on the photo, the grass would be
    # counted as toy and dilute a red belly to nothing.
    engine, _made, _cuts = _fake_rembg(monkeypatch)
    photo = Image.new("RGB", (128, 128), (60, 120, 50))     # grass
    photo.paste((200, 140, 90), (32, 32, 96, 96))           # a tan dog in the middle
    dog = Image.new("L", (128, 128), 0)
    dog.paste(255, (32, 32, 96, 96))
    engine.photo_subject_mask = lambda _photo: dog

    def toy(belly, background):
        im = background.copy()
        im.paste((210, 150, 95), (32, 32, 96, 96))
        if belly:
            im.paste((235, 20, 30), (32, 80, 96, 96))
        return im

    grey = Image.new("RGB", (128, 128), backend.STUDIO_BG)
    on_photo = [toy(False, photo), toy(True, photo)]
    on_grey = [toy(False, grey), toy(True, grey)]
    assert engine.new_colour_fractions(on_grey, photo) == pytest.approx([0.0, 0.25])
    engine._clip_sims = lambda images, texts: torch.zeros(len(images), len(texts))
    scores = engine.toy_scores(on_photo, source=photo, check_colours=True, studio=on_grey)
    assert scores[1] < scores[0] - 0.5 * backend.NEW_COLOUR_WEIGHT * 0.25


def test_picking_marks_down_a_changed_hue(monkeypatch):
    # The corgi turned yellow: no colour more vivid than its orange fur, only different.
    engine, _made, _cuts = _fake_rembg(monkeypatch)
    photo = Image.new("RGB", (128, 128), (200, 110, 50))   # an orange dog, all subject
    photo.paste((240, 240, 235), (0, 64, 128, 128))        # with a white chest
    same = Image.new("RGB", (128, 128), (215, 120, 55))    # glossier, same orange
    same.paste((250, 245, 230), (0, 64, 128, 128))         # the white chest goes cream: no change
    yellow = Image.new("RGB", (128, 128), (205, 175, 40))  # a yellow toy
    yellow.paste((250, 245, 230), (0, 64, 128, 128))
    turned = engine.hue_change_fractions([same, yellow], photo)
    assert turned[0] == 0.0 and turned[1] == pytest.approx(0.5, abs=0.05)
    engine._clip_sims = lambda images, texts: torch.zeros(len(images), len(texts))
    scores = engine.toy_scores([same, yellow], source=photo, check_colours=True)
    assert scores[0] > scores[1]
    # Edges that moved a little as the toy puffed up don't count.
    shifted = Image.new("RGB", (128, 128), (215, 120, 55))
    shifted.paste((250, 245, 230), (0, 56, 128, 128))
    blue = Image.new("RGB", (128, 128), (30, 90, 200))     # a macaw: blue above, orange below
    blue.paste((230, 140, 30), (0, 64, 128, 128))
    moved = Image.new("RGB", (128, 128), (35, 95, 210))
    moved.paste((235, 140, 35), (0, 72, 128, 128))
    assert engine.hue_change_fractions([moved], blue) == [0.0]
    # A white chest turned vivid red counts, though the orange fur has a near hue;
    # turned pale pink it doesn't (a glint, or cream shading).
    red_chest = Image.new("RGB", (128, 128), (215, 120, 55))
    red_chest.paste((220, 40, 40), (0, 64, 128, 128))
    pink_chest = Image.new("RGB", (128, 128), (215, 120, 55))
    pink_chest.paste((245, 205, 205), (0, 64, 128, 128))
    reds = engine.hue_change_fractions([red_chest, pink_chest], photo)
    assert reds[0] == pytest.approx(0.5, abs=0.05) and reds[1] == 0.0
    # People are left to the skin tone check.
    engine.new_colour_fractions = lambda images, *_a: [0.0] * len(images)
    assert engine.toy_scores([same, yellow], source=photo, check_colours=True, keep_hair=True)[1] == \
        pytest.approx(engine.toy_scores([same, same], source=photo, check_colours=True, keep_hair=True)[1])


def test_only_the_natural_finish_without_a_lora_checks_colours():
    import core
    P = backend.MorphParams
    assert core.checks_colours(P())
    assert not core.checks_colours(P(vinyl_style="beachball"))
    assert not core.checks_colours(P(lora_path="/x/pooltoy.safetensors"))


def test_loading_downloads_missing_models_first_with_progress(monkeypatch):
    import downloads
    engine = backend.InflatoEngine(device=backend.DEVICE_CPU)
    wanted = []
    monkeypatch.setattr(downloads, "missing_files", lambda files: wanted.extend(files) or
                        [downloads.ModelFile("a/b", "unet.safetensors")])
    monkeypatch.setattr(downloads, "fill_sizes", lambda files: [
        downloads.ModelFile(f.repo, f.filename, 2_000_000_000) for f in files])

    def download(files, progress, cancel=None):
        progress(1_000_000_000, 2_000_000_000, "unet")
        if cancel is not None and cancel.is_set():
            raise downloads.DownloadCancelled()

    monkeypatch.setattr(downloads, "download", download)
    seen = []
    engine.download_models(notify=seen.append)
    assert any(f.filename == "unet/diffusion_pytorch_model.safetensors" for f in wanted)  # CPU copy
    assert any(f.repo == "rembg" for f in wanted)
    assert seen[-1].startswith("Downloading the AI models (first time only): 1.0 of 2.0 GB")
    cancel = backend.threading.Event()
    cancel.set()
    with pytest.raises(backend.MorphCancelled):
        engine.download_models(notify=seen.append, cancel_event=cancel)


def test_cut_out_sessions_run_without_the_memory_pool(monkeypatch):
    # The pool kept 7.6 GB after one BiRefNet cut-out, and grew with each photo.
    ort = pytest.importorskip("onnxruntime")
    seen = []
    monkeypatch.setattr(backend, "new_session",
                        lambda name, sess_opts=None: seen.append((name, sess_opts)) or name)
    assert backend._cutout_session("birefnet-general") == "birefnet-general"
    assert isinstance(seen[0][1], ort.SessionOptions) and seen[0][1].enable_cpu_mem_arena is False
    # An older rembg without sess_opts still gets a session.
    monkeypatch.setattr(backend, "new_session", lambda name: name)
    assert backend._cutout_session("isnet-general-use") == "isnet-general-use"


def test_a_big_gpu_keeps_the_whole_pipeline(monkeypatch):
    calls = []

    class Pipe:
        def to(self, device):
            calls.append(("to", device))

        def enable_model_cpu_offload(self, gpu_id):
            calls.append(("offload", gpu_id))

        def enable_sequential_cpu_offload(self, gpu_id):
            calls.append(("sequential", gpu_id))

    engine = backend.InflatoEngine.__new__(backend.InflatoEngine)
    engine.device, engine.pipe = "cuda:0", Pipe()
    for memory, low in ((16 * 1024 ** 3, False), (8 * 1024 ** 3, False), (16 * 1024 ** 3, True)):
        engine.low_memory = low
        monkeypatch.setattr(backend.InflatoEngine, "gpu_memory", lambda self, m=memory: m)
        engine._place_pipeline()
    assert calls == [("to", "cuda:0"), ("offload", 0), ("sequential", 0)]
    monkeypatch.undo()  # the real gpu_memory: nothing on the CPU
    engine.device = "cpu"
    assert engine.gpu_memory() == 0


def test_free_memory_unloads_every_model(monkeypatch):
    engine = backend.InflatoEngine(device=backend.DEVICE_CPU)
    assert engine.free_memory() is False  # nothing loaded yet
    hooks = []

    class Pipe:
        def remove_all_hooks(self):
            hooks.append(True)

    engine.pipe, engine.depth_model = Pipe(), object()
    engine.rembg_session, engine.photo_rembg_sessions = "isnet", {"birefnet-general": "birefnet"}
    engine._toy_scorer = (object(), object())
    engine._cache = "the result"
    assert engine.free_memory() is True
    assert hooks == [True]  # offloading's hooks would keep the weights alive
    assert (engine.pipe, engine.depth_model, engine.rembg_session, engine._toy_scorer) == (None,) * 4
    assert engine.photo_rembg_sessions == {} and engine._cache == "the result"  # kept for export and 3D


def test_picking_unloads_its_model_afterwards(monkeypatch):
    engine, _made, _cuts = _fake_rembg(monkeypatch)
    loads = []

    def clip_sims(images, texts):
        if engine._toy_scorer is None:
            loads.append(True)
            engine._toy_scorer = ("clip", "processor")
        return torch.zeros(len(images), len(texts))

    engine._toy_scorer = None
    engine._clip_sims = clip_sims
    engine.toy_scores([Image.new("RGB", (8, 8))] * 2)
    assert engine._toy_scorer is None  # 1.6 GB given back
    engine._clip_sims = lambda *_a: (_ for _ in ()).throw(RuntimeError("bad image"))
    engine._toy_scorer = ("clip", "processor")
    with pytest.raises(RuntimeError):
        engine.toy_scores([Image.new("RGB", (8, 8))] * 2)
    assert engine._toy_scorer is None  # also when picking fails


def test_picking_downloads_its_model_the_first_time(monkeypatch):
    import downloads
    from core import TOY_SCORER
    engine, _made, _cuts = _fake_rembg(monkeypatch)
    monkeypatch.setattr(backend.InflatoEngine, "download_scorer", backend.InflatoEngine.real_download_scorer)
    asked = []
    monkeypatch.setattr(downloads, "missing_files", lambda files: asked.extend(files) or list(files))
    monkeypatch.setattr(downloads, "fill_sizes", lambda files: [
        downloads.ModelFile(f.repo, f.filename, 100_000_000) for f in files])
    monkeypatch.setattr(downloads, "download", lambda files, progress, cancel=None:
                        progress(sum(f.size for f in files), sum(f.size for f in files), ""))
    engine._clip_sims = lambda images, texts: torch.zeros(len(images), len(texts))
    seen = []
    engine.toy_scores([Image.new("RGB", (8, 8))] * 2, status_cb=seen.append)
    assert {f.repo for f in asked} == {TOY_SCORER}
    assert any(m.startswith("Downloading the model that picks the best result") for m in seen)
    assert seen[-1] == "Picking the most toy-like result..."
    # Cancelling stops the download.
    monkeypatch.setattr(downloads, "download", lambda files, progress, cancel=None:
                        (_ for _ in ()).throw(downloads.DownloadCancelled()))
    with pytest.raises(backend.MorphCancelled):
        engine.toy_scores([Image.new("RGB", (8, 8))] * 2, cancel_event=backend.threading.Event())


def test_the_picking_model_downloads_in_the_background_while_variations_run(monkeypatch):
    import downloads
    engine, _made, _cuts = _fake_rembg(monkeypatch)
    monkeypatch.setattr(backend.InflatoEngine, "download_scorer", backend.InflatoEngine.real_download_scorer)
    monkeypatch.setattr(backend.InflatoEngine, "prefetch_scorer", backend.InflatoEngine.real_prefetch_scorer)
    monkeypatch.setattr(downloads, "offline", lambda: False)
    present = []
    monkeypatch.setattr(downloads, "missing_files", lambda files: [] if present else list(files))
    monkeypatch.setattr(downloads, "fill_sizes", lambda files: [
        downloads.ModelFile(f.repo, f.filename, 100) for f in files])
    halfway, release, calls = backend.threading.Event(), backend.threading.Event(), []

    def download(files, progress, cancel=None):
        calls.append(cancel)
        progress(50, 100, "")
        halfway.set()
        release.wait(5)
        progress(100, 100, "")
        present.append(True)

    monkeypatch.setattr(downloads, "download", download)
    engine.download_fraction = None
    engine.prefetch_scorer()
    engine.prefetch_scorer()  # called on every step: starts it once
    assert halfway.wait(5)
    # Its progress is kept apart, so it doesn't take over a morph's progress bar.
    assert engine.download_fraction is None and engine._scorer_fraction == 0.5

    # Picking before it's finished waits for it, passing its progress on.
    engine._clip_sims = lambda images, texts: torch.zeros(len(images), len(texts))
    seen, fractions = [], []

    def status(msg):
        seen.append(msg)
        fractions.append(engine.download_fraction)
        release.set()

    engine.toy_scores([Image.new("RGB", (8, 8))] * 2, status_cb=status)
    assert len(calls) == 1  # downloaded once, in the background
    assert seen[0].startswith("Downloading the model that picks the best result")
    assert fractions[0] == 0.5
    assert seen[-1] == "Picking the most toy-like result..."
    assert engine.download_fraction is None


def test_cancelling_stops_waiting_for_the_background_download(monkeypatch):
    import downloads
    engine, _made, _cuts = _fake_rembg(monkeypatch)
    monkeypatch.setattr(backend.InflatoEngine, "download_scorer", backend.InflatoEngine.real_download_scorer)
    monkeypatch.setattr(downloads, "offline", lambda: False)
    release = backend.threading.Event()
    engine._scorer_thread = backend.threading.Thread(target=lambda: release.wait(5), daemon=True)
    engine._scorer_thread.start()
    cancel = backend.threading.Event()
    cancel.set()
    try:
        with pytest.raises(backend.MorphCancelled):
            engine.download_scorer(cancel_event=cancel)
    finally:
        release.set()


def test_nothing_to_download_needs_no_connection(monkeypatch):
    import downloads
    engine = backend.InflatoEngine(device=backend.DEVICE_CPU)
    monkeypatch.setattr(downloads, "missing_files", lambda files: [])

    def no_network(_files):
        raise AssertionError("looked up sizes with nothing missing")

    monkeypatch.setattr(downloads, "fill_sizes", no_network)
    engine.download_models()

    def offline(_files):
        raise OSError("offline")

    monkeypatch.setattr(downloads, "missing_files", lambda files: [downloads.ModelFile("a", "b")])
    monkeypatch.setattr(downloads, "fill_sizes", offline)
    engine.download_models()  # no connection: left to the loaders, which report it
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert engine.missing_downloads() == []
