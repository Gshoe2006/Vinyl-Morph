"""The first-time model downloads: which files, which are missing, sizes,
progress and cancelling. Nothing is fetched: the hub and rembg are faked."""
import io
import os
import sys
import threading
import time
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("huggingface_hub")

import downloads  # noqa: E402
from core import FAMILY_SD15, FAMILY_SDXL, TOY_SCORER  # noqa: E402


def names(files):
    return {(f.repo, f.filename) for f in files}


def test_the_gpu_downloads_half_precision_copies():
    gpu = names(downloads.needed_files(FAMILY_SDXL, gpu=True))
    cpu = names(downloads.needed_files(FAMILY_SDXL, gpu=False))
    assert (downloads.SDXL_BASE, "unet/diffusion_pytorch_model.fp16.safetensors") in gpu
    assert (downloads.SDXL_BASE, "unet/diffusion_pytorch_model.safetensors") in cpu
    assert not any(n.startswith("vae/") for r, n in gpu if r == downloads.SDXL_BASE)  # its own VAE
    for shared in [(downloads.DEPTH_MODEL, "pytorch_model.bin"),
                   (downloads.SDXL_VAE, "diffusion_pytorch_model.safetensors")]:
        assert shared in gpu and shared in cpu


def test_the_picking_model_downloads_only_when_asked_for():
    # 1.7 GB that only picking between variations needs: left out of the first setup.
    assert not any(r == TOY_SCORER for r, _ in names(downloads.needed_files(FAMILY_SDXL)))
    with_scorer = names(downloads.needed_files(FAMILY_SDXL, scorer=True))
    assert (TOY_SCORER, "model.safetensors") in with_scorer
    assert names(downloads.scorer_files()) < with_scorer


def test_sd15_with_a_checkpoint_file_skips_the_base_model():
    hub = names(downloads.needed_files(FAMILY_SD15, gpu=True))
    own = names(downloads.needed_files(FAMILY_SD15, gpu=True, sd15_base="/models/toy.safetensors"))
    assert any(r == downloads.SD15_DEFAULT_BASE for r, _ in hub)
    assert not any(r == downloads.SD15_DEFAULT_BASE for r, _ in own)
    assert own < hub


def test_cut_out_models_are_listed_once_with_their_size():
    files = downloads.needed_files(rembg_models=["isnet-general-use", "birefnet-general",
                                                 "isnet-general-use"])
    cutouts = [f for f in files if f.repo == "rembg"]
    assert [f.filename for f in cutouts] == ["isnet-general-use", "birefnet-general"]
    assert all(f.size == downloads.REMBG_SIZES[f.filename] for f in cutouts)


def test_missing_files_looks_only_at_the_caches(monkeypatch):
    have = {("a/b", "x.json"), ("rembg", "isnet-general-use")}
    monkeypatch.setattr(downloads, "_hub_cached", lambda repo, name: (repo, name) in have)
    monkeypatch.setattr(downloads, "_rembg_cached", lambda name: ("rembg", name) in have)
    files = [downloads.ModelFile("a/b", "x.json"), downloads.ModelFile("a/b", "y.bin"),
             downloads.ModelFile("rembg", "isnet-general-use"),
             downloads.ModelFile("rembg", "birefnet-general")]
    assert names(downloads.missing_files(files)) == {("a/b", "y.bin"), ("rembg", "birefnet-general")}


def test_missing_files_leaves_what_it_cant_check_to_the_loaders(monkeypatch):
    def broken(_repo, _name):
        raise RuntimeError("an old huggingface_hub")
    monkeypatch.setattr(downloads, "_hub_cached", broken)
    assert downloads.missing_files([downloads.ModelFile("a/b", "x.json")]) == []


def fake_hub(monkeypatch, sizes, delay=0.0, fail=None):
    """HfApi.model_info and hf_hub_download stand-ins; downloads report through
    tqdm_class like huggingface_hub's do."""
    fetched = []

    class Api:
        def model_info(self, repo, files_metadata=False):
            assert files_metadata
            return types.SimpleNamespace(siblings=[
                types.SimpleNamespace(rfilename=name, size=size)
                for (r, name), size in sizes.items() if r == repo])

    def hf_hub_download(repo, filename, tqdm_class=None):
        if fail == filename:
            raise OSError("connection reset")
        size = sizes[(repo, filename)]
        if tqdm_class is not None:
            bar = tqdm_class(total=size, unit="B")
            for _ in range(4):
                time.sleep(delay)
                bar.update(size // 4)
            bar.close()
        fetched.append((repo, filename))
        return "/cache/" + filename

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = Api
    hub.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return fetched


def test_fill_sizes_drops_files_the_repo_doesnt_have(monkeypatch):
    fake_hub(monkeypatch, {("a/b", "unet.fp16.safetensors"): 5_000_000_000, ("a/b", "c.json"): 300})
    files = downloads.fill_sizes([
        downloads.ModelFile("a/b", "unet.fp16.safetensors"), downloads.ModelFile("a/b", "c.json"),
        downloads.ModelFile("a/b", "text.fp16.safetensors"),     # no fp16 copy: the loader falls back
        downloads.ModelFile("rembg", "isnet-general-use", 178_648_008)])
    assert [(f.filename, f.size) for f in files] == [
        ("unet.fp16.safetensors", 5_000_000_000), ("c.json", 300), ("isnet-general-use", 178_648_008)]


def test_download_reports_progress_as_bytes_arrive(monkeypatch):
    sizes = {("a/b", "big.safetensors"): 4_000_000_000, ("a/b", "c.json"): 400}
    fetched = fake_hub(monkeypatch, sizes, delay=0.15)
    monkeypatch.setattr(downloads, "POLL_SECONDS", 0.05)
    seen = []
    files = [downloads.ModelFile(r, n, s) for (r, n), s in sizes.items()]
    downloads.download(files, lambda done, total, label: seen.append((done, total, label)))
    assert fetched == [("a/b", "big.safetensors"), ("a/b", "c.json")]
    assert seen[-1][:2] == (4_000_000_400, 4_000_000_400)
    partway = [d for d, _t, _l in seen if 0 < d < 4_000_000_000]
    assert partway, "progress only at the end"
    assert [d for d, _t, _l in seen] == sorted(d for d, _t, _l in seen)  # never goes back
    assert any("big.safetensors" in label for d, _t, label in seen if d < 4_000_000_000)


def test_a_failed_download_raises_after_the_files_before_it(monkeypatch):
    sizes = {("a/b", "one.json"): 10, ("a/b", "two.bin"): 20}
    fetched = fake_hub(monkeypatch, sizes, fail="two.bin")
    monkeypatch.setattr(downloads, "POLL_SECONDS", 0.01)
    with pytest.raises(OSError, match="connection reset"):
        downloads.download([downloads.ModelFile(r, n, s) for (r, n), s in sizes.items()],
                           lambda *_a: None)
    assert fetched == [("a/b", "one.json")]


def test_cancelling_returns_at_once(monkeypatch):
    sizes = {("a/b", "big.bin"): 1000}
    fake_hub(monkeypatch, sizes, delay=0.5)
    monkeypatch.setattr(downloads, "POLL_SECONDS", 0.02)
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(downloads.DownloadCancelled):
        downloads.download([downloads.ModelFile("a/b", "big.bin", 1000)], lambda *_a: None, cancel)
    assert time.monotonic() - started < 1.0


def test_rate_and_description():
    rate = downloads.Rate()
    for t in range(11):
        rate.add(t * 20_000_000, now=float(t))
    assert rate.per_second() == pytest.approx(20e6)
    assert downloads.describe(2_100_000_000, 7_400_000_000, 20e6) == \
        "2.1 of 7.4 GB · 20 MB/s · about 4 minutes left"
    assert downloads.describe(0, 7_400_000_000, 0) == "0.0 of 7.4 GB"
    assert downloads.describe(30_000_000, 60_000_000, 1e6).startswith("30 of 60 MB")
    assert "hours left" in downloads.describe(0, 12_400_000_000, 1e6)
    assert downloads.describe(7_390_000_000, 7_400_000_000, 20e6).endswith("less than a minute left")


def test_offline_mode_downloads_nothing(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert downloads.offline()
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    assert not downloads.offline()


def test_the_terminal_shows_download_progress_on_one_line():
    import cli
    out = io.StringIO()
    status = cli.StatusPrinter(out)
    status("Loading the photo cut-out model...")
    status("Downloading the AI models (first time only): 0.1 of 7.4 GB")
    status("Downloading the AI models (first time only): 0.2 of 7.4 GB")
    status("Loading MiDaS depth estimator...")
    lines = out.getvalue().split("\n")
    assert lines[0] == "  Loading the photo cut-out model..."
    assert lines[1].count("\r") == 2 and lines[1].endswith("0.2 of 7.4 GB\033[K")
    assert lines[2] == "  Loading MiDaS depth estimator..."
