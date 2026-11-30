# Vinyl-Morph (InflatoMorph)

A native **Linux GTK4 + Libadwaita** desktop application that morphs human or animal photos into glossy inflatable PVC pooltoys complete with heat-welded pinch seams and a clear plastic air valve — powered 100% locally via PyTorch, Hugging Face `diffusers` (SDXL Depth ControlNet), and `rembg`.

## Features
- **100% Local Offline AI Pipeline:** Uses `Intel/dpt-hybrid-midas` for 3D puffed depth estimation + `diffusers/controlnet-depth-sdxl-1.0-small` + `stabilityai/stable-diffusion-xl-base-1.0`.
- **Automatic Subject Isolation (`rembg`):** Isolates humans and animals from cluttered backgrounds and dilates the silhouette mask dynamically based on your **Inflation Level** so puffed vinyl seams aren't clipped.
- **Interactive Valve Placement:** Toggle **Manual Valve** to click directly on the photo where you want the translucent PVC stem valve welded, or leave on **Auto** for smart torso/flank anchoring.
- **3 Vinyl Finishes + Color Picker:**
  - *Natural Colors (Opaque PVC)*
  - *Tinted Opaque PVC* (with custom GTK4 color swatch)
  - *Translucent Clear PVC* (see-through beach-ball vinyl with optical background refraction)
- **Zero-Wait Background Switching:** Switch between **Original Background**, **Studio Backdrop**, and **Transparent PNG** (with live alpha checkerboard preview) instantaneously after morphing without re-running Stable Diffusion.
- **Custom Pooltoy LoRA Support:** Load a `.safetensors` LoRA from the header bar. SDXL-family LoRAs (SDXL 1.0, Pony, Illustrious, NoobAI) run on SDXL; **SD 1.5 LoRAs** switch the app to Stable Diffusion 1.5 at 768 px automatically, with an optional custom SD 1.5 base checkpoint. Each LoRA's trigger word and material tags are read from the file. SD 2, SD3 and Flux LoRAs are refused with a clear message.
- **Seed, Quality and Cancel:** Reproduce a result with its seed, trade speed for detail (Fast / Balanced / Best), and cancel a running morph. Drag a photo onto the Original Photo panel to load it.
- **LoRA Tags:** Tick the material, valve, face and shape tags a LoRA was trained on (e.g. `ultragloss` vs `matte`, `valve on belly` vs `no valve`). Body tags are never offered. Choices are remembered per LoRA.
- **Subject & Variations:** Name what's in the photo ("white puppy") and make 1, 2 or 4 variations at once, then pick one from the thumbnail strip.
- **Compare:** Drag a before/after divider across the result.
- **Batch Folder:** Morph every photo in a folder with the current settings; results go to `vinyl-morph-output/` inside it.
- **More finishes:** Glitter Vinyl, Metallic Foil and Beach-Ball Stripes, alongside Natural, Tinted and Translucent.
- **Remembers your settings** (sliders, finish, LoRA, tags, base model) in `~/.config/vinyl-morph/settings.json`.
- **Sharp exports:** Exports and batch results are upscaled 4× with Real-ESRGAN (64 MB, downloaded on first use) instead of stretched from the model's ~768–1024 px.
- **Detail pass:** Optionally re-renders the subject at 1.3–1.5× resolution. It helps most when the subject is small in the photo, takes about 3–4× longer, and is skipped automatically if the GPU runs short of memory.
- **Presets & History:** Save named groups of settings; step back to any result from the current session.
- **Exports that remember:** Every exported PNG stores the settings and seed it was made with. Open or drop one back onto the app to restore them, along with its original photo when that file still exists.
- **Before/After and Inflation GIF:** Export a side-by-side comparison, or an animation of the toy inflating and deflating (same seed, five inflation levels).
- **Shortcuts:** Ctrl+O open, Ctrl+V paste a photo, Ctrl+Enter morph, Esc cancel, Ctrl+E export.

## Install on CachyOS / Arch Linux (recommended)

```bash
git clone https://github.com/Gshoe2006/Vinyl-Morph.git
cd Vinyl-Morph
./install-cachyos.sh          # auto-detects GPU; or pass --rocm, --cuda or --cpu
```

This builds and installs a real pacman package (`vinyl-morph-git`) from [`packaging/cachyos/PKGBUILD`](packaging/cachyos/PKGBUILD):
1. Installs the PyTorch build for your GPU from the repos (`python-pytorch-opt-rocm`, `python-pytorch-opt-cuda` or `python-pytorch-opt`).
2. Installs GTK4, Libadwaita, transformers, OpenCV, onnxruntime and the rest from pacman.
3. Adds the few packages not in the repos (`diffusers`, `accelerate`, `peft`, `rembg`, `pymatting`) to a per-user venv in `~/.local/share/vinyl-morph/venv`. PyTorch is pinned so pip never replaces the system build.

Run it from your app menu or with `vinyl-morph`. If you upgrade Python or PyTorch, the venv rebuilds itself on the next launch. Uninstall with:

```bash
sudo pacman -R vinyl-morph-git && rm -rf ~/.local/share/vinyl-morph
```

## Quick Install (Other Linux distros)

```bash
git clone https://github.com/Gshoe2006/Vinyl-Morph.git
cd Vinyl-Morph
chmod +x install.sh
./install.sh
```

The installer automatically:
1. Installs GTK4 + Libadwaita Python GObject bindings (`apt`, `dnf`, `pacman`, or `zypper`).
2. Creates a `.venv` sharing system GTK4 packages and installs Python dependencies (`rembg[cpu]`, `diffusers`, `torch`, etc.).
3. Generates a custom SVG app icon and installs a desktop launcher (`~/.local/share/applications/vinyl-morph.desktop`) so **Vinyl-Morph** appears in your Linux app launcher.

## Running Manually

```bash
./run.sh
# or:
source .venv/bin/activate
python3 app.py
```

## Running the Tests

```bash
pip install pytest transformers
python -m pytest
```

The tests cover LoRA and checkpoint detection, prompt building (every combination is checked against CLIP's 77-token limit), the upscaler's network layout and the install scripts. They need no GPU: the logic they test lives in `core.py`, which imports only the standard library. GitHub Actions runs them on every push (`.github/workflows/tests.yml`).

## Hardware Notes
- **NVIDIA GPU (8GB+ VRAM recommended):** Uses `enable_model_cpu_offload()` and FP16 VAE tiling automatically. For 6GB VRAM GPUs, edit `backend.py` to use `self.pipe.enable_sequential_cpu_offload()`.
- **AMD GPU (ROCm):** Run `./install.sh --rocm` to install ROCm PyTorch wheels automatically.
- **First Launch:** Hugging Face `diffusers` and `rembg` will download model weights (~7 GB total) to `~/.cache/huggingface` and `~/.u2net` on the first morph. The first morph with an SD 1.5 LoRA downloads another ~2.7 GB (SD 1.5 and its depth ControlNet).
- **SD 1.5 vs SDXL:** SD 1.5 morphs are about 3× faster (≈27 s vs ≈90 s per morph on a Radeon 890M) at lower resolution. Only one model family is kept in memory; switching LoRA family reloads models.
