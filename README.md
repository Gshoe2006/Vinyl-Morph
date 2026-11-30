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
- **Custom Pooltoy LoRA Support:** Load any SDXL `.safetensors` LoRA directly from the header bar.

## Quick Install (Linux)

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

## Hardware Notes
- **NVIDIA GPU (8GB+ VRAM recommended):** Uses `enable_model_cpu_offload()` and FP16 VAE tiling automatically. For 6GB VRAM GPUs, edit `backend.py` to use `self.pipe.enable_sequential_cpu_offload()`.
- **AMD GPU (ROCm):** Run `./install.sh --rocm` to install ROCm PyTorch wheels automatically.
- **First Launch:** Hugging Face `diffusers` and `rembg` will download model weights (~7 GB total) to `~/.cache/huggingface` and `~/.u2net` on the first morph.
