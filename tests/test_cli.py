"""Checks of the command-line options. Pure Python except where marked; no
models are loaded."""
import os

import pytest

import cli
import core


def parse(*argv):
    return cli.build_parser().parse_args(list(argv))


def test_subject_type_then_explicit_slider_wins():
    params = cli.params_from_args(parse("x.jpg", "--subject-type", "small_animal",
                                        "--vinyl-strength", "0.9"))
    assert params.inflation == core.SUBJECT_TYPES["small_animal"][0]
    assert params.vinyl_strength == 0.9


def test_quality_steps_valve_and_tint():
    params = cli.params_from_args(parse(
        "x.jpg", "--quality", "best", "--valve", "0.2,0.99", "--tint", "#ff8000", "--seed", "5",
    ))
    assert params.steps == core.QUALITY_STEPS["best"]
    assert params.manual_valve and params.valve_xy == (0.2, 0.95)  # clamped like the GUI
    assert params.tint_rgb == (255, 128, 0) and params.seed == 5


def test_shape_guide_valve_design_and_second_valve():
    params = cli.params_from_args(parse(
        "x.jpg", "--shape-guide", "0.7", "--valve-style", "stem", "--extra-valve",
    ))
    assert params.shape_guide == 0.7 and params.valve_style == "stem"
    assert params.extra_valve and not params.manual_valve  # both placed automatically
    placed = cli.params_from_args(parse("x.jpg", "--valve", "0.6,0.7", "--valve2", "0.3,0.2"))
    assert placed.extra_valve and placed.manual_valve
    assert placed.valve_xy == (0.6, 0.7) and placed.valve2_xy == (0.3, 0.2)
    # Without the flags, the defaults (or an earlier result's choices) stay.
    assert cli.params_from_args(parse("x.jpg")).extra_valve is False
    earlier = {"extra_valve": True, "valve_style": "boston"}
    assert cli.params_from_args(parse("x.jpg"), earlier).extra_valve is True


def test_turbo_quality():
    params = cli.params_from_args(parse("x.jpg", "--quality", "turbo"))
    assert params.turbo and params.steps == core.TURBO_STEPS
    assert not cli.params_from_args(parse("x.jpg", "--quality", "best")).turbo


def test_lora_trigger_words():
    params = cli.params_from_args(parse("x.jpg", "--lora", "toy.safetensors", "--lora-trigger", "pooltoy"))
    assert params.lora_trigger == "pooltoy"


def test_settings_from_an_earlier_result_are_the_starting_point():
    saved = core.params_to_settings(core.MorphParams(
        seed=99, subject="cat", inflation=0.3, vinyl_style="metallic"))
    params = cli.params_from_args(parse("x.jpg", "--seed", "1"), saved)
    assert params.subject == "cat" and params.inflation == 0.3 and params.vinyl_style == "metallic"
    assert params.seed == 1  # an explicit option still wins


def test_png_settings_round_trip_in_the_apps_format(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    params = core.MorphParams(seed=7, subject="robin", inflation=0.25, vinyl_strength=0.8)
    path = tmp_path / "out.png"
    cli.save_png_with_settings(Image.new("RGB", (4, 4)), str(path), params, "photo.jpg")
    settings = cli.read_png_settings(str(path))
    assert settings["seed"] == 7 and settings["inflation"] == 0.25
    assert settings["vinyl_strength"] == 0.8 and settings["source_path"].endswith("photo.jpg")
    assert cli.read_png_settings(str(tmp_path / "missing.png")) is None
    plain = tmp_path / "plain.png"
    Image.new("RGB", (4, 4)).save(plain)
    assert cli.read_png_settings(str(plain)) is None


@pytest.mark.parametrize("bad", ["1.5", "-0.1"])
def test_out_of_range_sliders_are_refused(bad):
    with pytest.raises(SystemExit):
        parse("x.jpg", "--puffiness", bad)


def test_output_paths(tmp_path):
    photo = str(tmp_path / "dog.jpg")
    assert cli.output_path(photo, None, many=False) == str(tmp_path / "dog_pooltoy.png")
    assert cli.output_path(photo, "out.png", many=False) == "out.png"
    assert cli.output_path(photo, str(tmp_path), many=True) == str(tmp_path / "dog_pooltoy.png")


def test_folder_input_lists_only_photos(tmp_path):
    for name in ("b.png", "a.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    assert [os.path.basename(p) for p in cli.collect_photos(str(tmp_path))] == ["a.jpg", "b.png"]


def test_list_devices_prints_each_device(capsys, monkeypatch):
    # A stand-in backend, so this runs in CI without PyTorch.
    import sys
    import types

    fake = types.ModuleType("backend")
    fake.list_devices = lambda: [("auto", "Automatic"), ("cpu", "CPU"), ("cuda:0", "GPU 0: Test")]
    monkeypatch.setitem(sys.modules, "backend", fake)
    assert cli.main(["--list-devices"]) == 0
    out = capsys.readouterr().out
    assert "cuda:0" in out and "GPU 0: Test" in out and "cpu" in out


def test_list_devices_with_the_real_backend(capsys):
    pytest.importorskip("torch")
    assert cli.main(["--list-devices"]) == 0
    assert "cpu" in capsys.readouterr().out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert core.__version__ in capsys.readouterr().out


def test_a_gpu_pytorch_cannot_run_is_refused(monkeypatch, tmp_path, capsys):
    import sys
    import types

    photo = tmp_path / "x.jpg"
    photo.write_bytes(b"")
    fake = types.ModuleType("backend")
    fake.list_devices = lambda: [("auto", "Automatic"), ("cpu", "CPU"), ("cuda:1", "GPU 1: iGPU")]
    fake.check_device = lambda d: "invalid kernel file" if d == "cuda:1" else None
    fake.InflatoEngine = fake.MorphCancelled = None
    monkeypatch.setitem(sys.modules, "backend", fake)
    pytest.importorskip("PIL")
    with pytest.raises(SystemExit) as exit_info:
        cli.main([str(photo), "--device", "cuda:1"])
    assert exit_info.value.code == 2
    assert "invalid kernel file" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([str(photo), "--device", "cuda:9"])
    assert "unknown device" in capsys.readouterr().err


def test_best_of_seeds_and_limits():
    assert parse("x.jpg").best_of == 1
    assert parse("x.jpg", "--best-of", "4").best_of == 4
    for bad in ("0", "17"):
        with pytest.raises(SystemExit):
            parse("x.jpg", "--best-of", bad)
    assert cli.variation_seeds(5, 3) == [5, 6, 7]
    assert cli.variation_seeds(2**32 - 1, 2) == [2**32 - 1, 0]
    randoms = cli.variation_seeds(-1, 4)
    assert len(randoms) == 4 and all(0 <= s < 2**32 for s in randoms)


def test_best_of_keeps_the_most_toy_like(monkeypatch, tmp_path, capsys):
    import sys
    import types

    Image = pytest.importorskip("PIL.Image")
    photo = tmp_path / "cat.png"
    Image.new("RGB", (8, 8)).save(photo)
    rendered, selected = [], []
    mesh = None

    class FakeEngine:
        def __init__(self, **kw):
            pass

        def device_label(self):
            return "fake"

        def morph(self, img, params, **kw):
            rendered.append(params.seed)
            self.cache = f"cache {params.seed}"
            return Image.new("RGB", (8, 8), (params.seed % 256, 0, 0))

        def get_cache(self):
            return self.cache

        def set_cache(self, cache):
            self.cache = cache

        def toy_scores(self, images, source=None, keep_hair=False, check_colours=False, **_kw):
            return [0.1, 0.9, 0.3]  # the second result is the most toy-like

        def toy_model(self, status_cb=None):
            selected.append(self.cache)
            return mesh

    fake = types.ModuleType("backend")
    fake.list_devices = lambda: [("auto", "Automatic")]
    fake.check_device = lambda d: None
    fake.InflatoEngine, fake.MorphCancelled = FakeEngine, KeyboardInterrupt
    monkeypatch.setitem(sys.modules, "backend", fake)
    out = tmp_path / "toy.png"
    assert cli.main([str(photo), "-o", str(out), "--seed", "10", "--best-of", "3"]) == 0
    assert rendered == [10, 11, 12]
    assert "kept result 2 (seed 11)" in capsys.readouterr().out
    assert Image.open(out).getpixel((0, 0))[0] == 11

    # A 3D model asked for is of the kept result, saved next to its PNG.
    model3d = pytest.importorskip("model3d")
    mesh = _disk_mesh(model3d, Image)
    rendered.clear()
    assert cli.main([str(photo), "-o", str(out), "--seed", "10", "--best-of", "3",
                     "--model", "stl", "--snapshot"]) == 0
    assert selected == ["cache 11"]
    assert (tmp_path / "toy_3d.stl").stat().st_size > 84
    assert Image.open(tmp_path / "toy_3d.png").mode == "RGBA"


def _disk_mesh(model3d, Image):
    from PIL import ImageDraw

    rgb = Image.new("RGB", (64, 64), (200, 80, 40))
    alpha = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(alpha).ellipse((8, 8, 56, 56), fill=255)
    return model3d.relief_mesh(model3d.build_relief(rgb, alpha, None, max_side=32))


def test_3d_options():
    args = parse("x.jpg", "--model", "glb", "--turntable", "webp", "--motion", "sway",
                 "--snapshot", "--angle", "-15")
    assert (args.model, args.turntable, args.motion, args.snapshot, args.angle) == \
        ("glb", "webp", "sway", True, -15.0)
    plain = parse("x.jpg")
    assert not (plain.model or plain.turntable or plain.snapshot)
    assert cli.save_3d(object(), "toy.png", plain) == []  # nothing asked: no model built


def test_cutout_choices_match_the_engine():
    backend = pytest.importorskip("backend")
    action = next(a for a in cli.build_parser()._actions if a.dest == "cutout")
    assert tuple(action.choices) == backend.CUTOUT_CHOICES
    assert parse("x.jpg").cutout == "auto" and parse("x.jpg", "--cutout", "fast").cutout == "fast"


def test_serve_starts_phone_access_without_a_photo(monkeypatch, capsys):
    import sys
    import types

    pytest.importorskip("PIL")
    import webui

    class FakeEngine:
        def __init__(self, **kw):
            self.cutout = None

        def device_label(self):
            return "fake"

    fake = types.ModuleType("backend")
    fake.list_devices = lambda: [("auto", "Automatic")]
    fake.check_device = lambda d: None
    fake.InflatoEngine = FakeEngine
    monkeypatch.setitem(sys.modules, "backend", fake)
    served = []
    monkeypatch.setattr(webui, "serve", lambda engine, port, base, cert_dir: served.append((engine, port, base)))
    assert cli.main(["--serve", "--port", "9000", "--cutout", "fast", "--gloss", "0.3",
                     "--lora", "toy.safetensors"]) == 0
    engine, port, base = served[0]
    assert port == 9000 and engine.cutout == "fast"
    assert base.gloss == 0.3 and base.lora_path == "toy.safetensors"  # look options reach the phone

    def busy(engine, port, base, cert_dir):
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(webui, "serve", busy)
    with pytest.raises(SystemExit):
        cli.main(["--serve"])
    assert "Address already in use" in capsys.readouterr().err
