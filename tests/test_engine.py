"""Device choice, low memory mode, output size and edge softness. Needs
PyTorch and Pillow, so it is skipped without them (as in CI); no models load."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")
backend = pytest.importorskip("backend")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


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
