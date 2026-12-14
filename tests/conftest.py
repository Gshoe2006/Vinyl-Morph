import json
import os
import struct
import sys

import pytest

# Make the app's modules importable when pytest runs from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def write_safetensors(path, tensor_names, metadata=None):
    """Writes a minimal valid .safetensors file: one zero float per tensor.

    Built by hand (header length + JSON header + data) so the tests need
    neither torch nor the safetensors package.
    """
    header = {}
    offset = 0
    for name in tensor_names:
        header[name] = {"dtype": "F32", "shape": [1], "data_offsets": [offset, offset + 4]}
        offset += 4
    if metadata is not None:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    raw = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.write(b"\x00" * offset)
    return str(path)


@pytest.fixture
def make_lora(tmp_path):
    counter = {"n": 0}

    def make(tensor_names, metadata=None):
        counter["n"] += 1
        return write_safetensors(tmp_path / f"lora{counter['n']}.safetensors", tensor_names, metadata)

    return make


SDXL_KEYS = ["lora_te1_text_model.lora_down.weight", "lora_te2_text_model.lora_down.weight",
             "lora_unet_input_blocks_4_1.lora_down.weight"]
SD15_KEYS = ["lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
             "lora_unet_down_blocks_0_attentions_0.lora_down.weight"]


@pytest.fixture(scope="session")
def clip_token_count():
    """Counts CLIP ViT-L tokens (start/end included), the 77-token limit SDXL's
    first encoder and SD 1.5 share. Uses a locally cached tokenizer when
    there is one, otherwise downloads it; skips without transformers."""
    try:
        import transformers
    except ImportError as exc:  # missing, or a broken install (mismatched tokenizers)
        pytest.skip(f"transformers unavailable: {exc}")
    tokenizer = None
    loaded_but_wrong = []
    for repo, kwargs in (
        ("stabilityai/stable-diffusion-xl-base-1.0", {"subfolder": "tokenizer", "local_files_only": True}),
        ("stabilityai/stable-diffusion-xl-base-1.0", {"subfolder": "tokenizer"}),
        ("openai/clip-vit-large-patch14", {}),
    ):
        try:
            candidate = transformers.CLIPTokenizer.from_pretrained(repo, **kwargs)
        except Exception:
            continue
        # Sanity check: CLIP BPE gives start + 5 words + end = 7 tokens.
        count = len(candidate("a photo of a cat").input_ids)
        if count == 7:
            tokenizer = candidate
            break
        loaded_but_wrong.append(f"{repo}: {count} tokens for 'a photo of a cat'")
    if tokenizer is None and loaded_but_wrong:
        pytest.fail("CLIP tokenizer loaded but tokenizes wrongly (transformers "
                    f"{transformers.__version__}): " + "; ".join(loaded_but_wrong))
    if tokenizer is None:
        pytest.skip("no CLIP tokenizer available (offline?)")
    return lambda text: len(tokenizer(text).input_ids)


@pytest.fixture(autouse=True)
def no_picking_model_download(monkeypatch):
    """The automatic pick downloads its CLIP the first time; tests stub CLIP
    instead and must not reach the network. A test of the download itself
    puts the real method back with real_download_scorer."""
    try:
        import backend
    except Exception:  # the GUI-free tests may run without torch
        yield
        return
    real = backend.InflatoEngine.download_scorer
    real_prefetch = backend.InflatoEngine.prefetch_scorer
    monkeypatch.setattr(backend.InflatoEngine, "download_scorer", lambda self, *a, **k: False)
    monkeypatch.setattr(backend.InflatoEngine, "prefetch_scorer", lambda self: None)
    backend.InflatoEngine.real_download_scorer = real
    backend.InflatoEngine.real_prefetch_scorer = real_prefetch
    yield
    del backend.InflatoEngine.real_download_scorer
    del backend.InflatoEngine.real_prefetch_scorer


@pytest.fixture(autouse=True)
def _keep_results_out_of_home(tmp_path, monkeypatch):
    """Results the app keeps on disk (results_store) go to a test folder,
    never the real ~/.local/share/vinyl-morph."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
