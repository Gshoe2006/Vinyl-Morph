# Vinyl-Morph (InflatoMorph)

A native **Linux GTK4 + Libadwaita** desktop application that morphs human or animal photos into glossy inflatable PVC pooltoys complete with heat-welded pinch seams and a clear plastic air valve — powered 100% locally via PyTorch, Hugging Face `diffusers` (SDXL Depth ControlNet), and `rembg`.

![Vinyl-Morph with a photo of an orange tabby and four results; the most toy-like is picked](docs/screenshot.png)

## Gallery
Each result is the most toy-like of four seeds, picked automatically, at Balanced quality with the subject type's preset and no LoRA.

| Photo | Pooltoy |
|:---:|:---:|
| ![Orange tabby cat photo](docs/gallery/tabby_photo.jpg) | ![Orange tabby cat pooltoy](docs/gallery/tabby_toy.jpg) |
| ![Corgi photo](docs/gallery/corgi_photo.jpg) | ![Corgi pooltoy](docs/gallery/corgi_toy.jpg) |
| ![Macaw photo](docs/gallery/macaw_photo.jpg) | ![Macaw pooltoy](docs/gallery/macaw_toy.jpg) |

Photos: Wikimedia Commons, CC0 ([tabby](https://commons.wikimedia.org/wiki/File:Red_tabby_sitting_on_a_cat_house.jpg), [corgi](https://commons.wikimedia.org/wiki/File:Fawn_and_white_Welsh_Corgi_puppy_standing_on_rear_legs_and_sticking_out_the_tongue.jpg), [macaw](https://commons.wikimedia.org/wiki/File:Macaw_parrot_sitting_on_a_tree_branch.jpg_.jpg)).

## Features
- **100% Local AI Pipeline:** morphs run on your computer and your photos never leave it (the only network use is the one-time model download, the optional update check, and Phone Access on your own network when you turn it on). Uses `Intel/dpt-hybrid-midas` for 3D puffed depth estimation + `diffusers/controlnet-depth-sdxl-1.0-small` + `stabilityai/stable-diffusion-xl-base-1.0`.
- **Automatic Subject Isolation (`rembg`):** Isolates humans and animals from cluttered backgrounds with BiRefNet, even a white puppy on a white blanket, and dilates the silhouette mask dynamically based on your **Puffiness** so puffed vinyl seams aren't clipped.
- **Valves your way:** The **Valve** menu picks the design (classic plug, tube stem, flat screw cap, or no valve), adds a **Second Valve**, and turns on **Manual Valve** to click where each one goes (a click moves the nearer valve). Off, valves are placed automatically.
- **Turbo quality:** 8-step renders with the LCM LoRA, about 3× faster than Balanced, for quick results and seed hunting. It works with pooltoy LoRAs too, and Quick Preview drafts always use it.
- **Picks the best draft:** after Quick Preview or several Variations, CLIP ranks how toy-like each result looks and selects the best one; each thumbnail's tooltip shows its place.
- **Shape Guide:** An edge ControlNet keeps faces, ears and hair in place. Lower the **Shape Guide** slider for a looser, more toy-like result, or raise it to keep more likeness.
- **3 Vinyl Finishes + Color Picker:**
  - *Natural Colors (Opaque PVC)*
  - *Tinted Opaque PVC* (with custom GTK4 color swatch)
  - *Translucent Clear PVC* (see-through beach-ball vinyl with optical background refraction)
- **Zero-Wait Background Switching:** Switch between **Original Background**, **Studio Backdrop**, and **Transparent PNG** (with live alpha checkerboard preview) instantaneously after morphing without re-running Stable Diffusion.
- **Custom Pooltoy LoRA Support:** Load a `.safetensors` LoRA from the header bar. SDXL-family LoRAs (SDXL 1.0, Pony, Illustrious, NoobAI) run on SDXL; **SD 1.5 LoRAs** switch the app to Stable Diffusion 1.5 at 768 px automatically, with an optional custom SD 1.5 base checkpoint. Each LoRA's trigger word and material tags are read from the file; for LoRAs that don't store theirs, type them in **Trigger Words** (remembered per LoRA). SD 2, SD3 and Flux LoRAs are refused with a clear message.
- **Seed, Quality and Cancel:** Reproduce a result with its seed, trade speed for detail (Fast / Balanced / Best), and cancel a running morph. Drag a photo onto the Original Photo panel to load it.
- **LoRA Tags:** Tick the material, valve, face and shape tags a LoRA was trained on (e.g. `ultragloss` vs `matte`, `valve on belly` vs `no valve`). Body tags are never offered. Choices are remembered per LoRA.
- **Subject & Variations:** Name what's in the photo ("white puppy") and make 1, 2 or 4 variations at once, then pick one from the thumbnail strip.
- **Compare:** Drag a before/after divider across the result.
- **Batch Folder:** Morph every photo in a folder with the current settings; results go to `vinyl-morph-output/` inside it. With Variations at 2 or 4, each photo gets that many results and the most toy-like is saved (`--best-of N` on the command line).
- **More finishes:** Glitter Vinyl, Metallic Foil and Beach-Ball Stripes, alongside Natural, Tinted and Translucent.
- **Remembers your settings** (sliders, finish, LoRA, tags, base model) in `~/.config/vinyl-morph/settings.json`.
- **Sharp exports:** Exports and batch results are upscaled 4× with Real-ESRGAN (64 MB, downloaded on first use) instead of stretched from the model's ~768–1024 px.
- **Detail pass:** Optionally re-renders the subject at 1.3–1.5× resolution. It helps most when the subject is small in the photo, takes about 3–4× longer, and is skipped automatically if the GPU runs short of memory.
- **Presets & History:** Save named groups of settings; step back to any of your last 24 results, also from earlier sessions (kept in `~/.local/share/vinyl-morph/history`). A result from an earlier session can be viewed, compared and saved; **Morph Again** (in the bar above it) makes it again from the same photo, settings and seed, so its background can be changed and it can be made 3D.
- **Exports that remember:** Every exported PNG stores the settings and seed it was made with. Open or drop one back onto the app to restore them, along with its original photo when that file still exists.
- **Before/After and Inflation GIF:** Export a side-by-side comparison, or an animation of the toy inflating and deflating (same seed, five inflation levels).
- **3D Model:** *Export ▸ 3D Model…* builds a puffy 3D model of the result from its depth. Turn and tilt it in the window, then save a **photo** (PNG with a transparent background), a looping **turntable video** (MP4 or WebM with ffmpeg installed, or WebP or GIF; a full turn, or a sway that keeps the back out of view), or the **model** itself: `.glb` with its colours, for 3D viewers, Blender and the web, `.stl` for 3D printing (10 cm tall, lying face up), or `.usdz` for AR on iPhone and iPad; pick the format next to **Save Model…**, which shows each one's file size. Only the front comes from the picture: the back is a rounded guess in the colours of the toy's sides, so a face or a white chest stays in front. A person is dressed the same at the back, with their hair's colour on the back of the head.
- **Shortcuts:** Ctrl+O open, Ctrl+V paste a photo, Ctrl+Enter morph, Esc cancel, Ctrl+E export, Ctrl+, preferences.
- **Puffiness and Vinyl Strength:** two sliders instead of one Inflation slider. Puffiness sets how rounded the toy is (lower keeps beaks, eyes and thin legs); Vinyl Strength sets how much of the photo is repainted as glossy vinyl. The defaults give the same result as the old slider.
- **Subject Type:** *Small animal*, *Pet* and *Person* set both sliders in one step, with values tuned from test runs on a robin, a corgi puppy and a standing man. People remain the hardest subject without a pooltoy LoRA.
- **Edit Mask:** see the mask of what gets morphed before morphing, and paint parts in or out of it with a brush.
- **Quick Preview:** four small, fast drafts with different seeds. Pick one and click **Morph!** to render it at full quality.
- **Preferences** (menu, or Ctrl+,): choose the device (Automatic, CPU, GPU 0, GPU 1…), turn on **Low memory mode**, pick the **Photo cut-out** (Best, or Fast for half the time on slower CPUs; Automatic picks Fast with 8 CPU threads or fewer), choose when to **Free memory when idle** (after 15 minutes without a morph by default; the next morph takes a few seconds longer), keep on-screen results at the sharper **generation size**, and set the **edge softness** of the morphed toy.
- **Command line:** morph photos or whole folders without the window; results carry the same settings as the app's exports (see below).
- **Phone Access:** morph photos from your phone's browser over your Wi-Fi; this computer does the work (see below).

## Install a package

Download the package for your distribution from the [latest release](https://github.com/Gshoe2006/Vinyl-Morph/releases/latest). Each one installs only the app (under 1 MB) and uses your system's GTK4 and libadwaita. The first launch installs PyTorch for your graphics card (AMD, NVIDIA or CPU) into `~/.local/share/vinyl-morph`: about 7–8 GB for AMD (the download is 18 GB, but only your GPU's kernels are kept; set `VINYL_MORPH_KEEP_ALL_GPUS=1` to keep all), 2–5 GB otherwise. Then a setup window offers to download the AI models, with a progress bar: about 10.4 GB with a graphics card (the half-precision copies), 17.2 GB on the CPU. Choose **Later** and they download on the first morph instead. The model that picks the most toy-like of several variations (1.7 GB) downloads the first time you make more than one, while the variations are being made.

| Distribution | Package | Install |
|---|---|---|
| Debian 12+, Ubuntu 24.04+, Mint, Pop!_OS | `vinyl-morph_<version>_all.deb` | `sudo apt install ./vinyl-morph_*_all.deb` |
| Fedora 40+ | `vinyl-morph-<version>-1.noarch.rpm` | `sudo dnf install ./vinyl-morph-*.noarch.rpm` |
| Arch, CachyOS, Manjaro | `vinyl-morph-<version>-1-any.pkg.tar.zst`, or AUR `vinyl-morph` | `sudo pacman -U vinyl-morph-*-any.pkg.tar.zst`, or `yay -S vinyl-morph` (or `vinyl-morph-git`, or build from source as below) |
| Any distribution, sandboxed | `Vinyl-Morph-<version>-x86_64.flatpak` | `flatpak install --user ./Vinyl-Morph-*.flatpak` (needs Flathub for the GNOME runtime) |
| Any distribution, one file | `Vinyl-Morph-<version>-x86_64.AppImage` | `chmod +x Vinyl-Morph-*.AppImage && ./Vinyl-Morph-*.AppImage` |

- **Choosing the PyTorch build:** run `VINYL_MORPH_TORCH=rocm` (or `cuda`, or `cpu`) `vinyl-morph --setup` to choose it yourself.
- **The AppImage** bundles Python, GTK4 and libadwaita, so it also runs where those aren't installed. It uses your system's graphics drivers.
- **The Flatpak** shares the model download folders (`~/.cache/huggingface`, `~/.u2net`) with a regular install, so the models aren't downloaded twice.
- **openSUSE** names its GTK packages differently from Fedora, so the `.rpm` may not install there. Use the Flatpak or the AppImage instead.

Build the packages yourself with `packaging/build-packages.sh` (`.deb` and `.rpm`), `makepkg` with `packaging/aur/vinyl-morph/PKGBUILD` (Arch), `packaging/appimage/build-appimage.sh` (on Ubuntu 24.04), or the Flatpak manifest in `packaging/flatpak/`.

## Install on CachyOS / Arch Linux (from source)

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

## Command Line

```bash
./run.sh --cli robin.jpg --subject robin --subject-type small_animal --seed 42
./run.sh --cli photos/ --quality fast --background transparent -o results/
./run.sh --cli cat.jpg --from-png earlier_result.png   # reuse a result's settings
./run.sh --cli --list-devices
./run.sh --cli dog.jpg --model glb --turntable mp4 --snapshot   # also a 3D model, video and still
```

With the CachyOS package, use `vinyl-morph --cli …`. Run `--help` for every option.

## Phone Access
Take a photo on your phone and get the toy back on it, with this computer doing the morphing. Nothing to install on the phone, and it works with Android and iPhone alike. (Android also has an optional app; see *Android app* below.)

1. In Vinyl-Morph, open the menu → **Phone Access** and turn on **Allow phone access**. It shows a QR code, an address such as `http://192.168.1.20:8765`, and a 6-digit PIN.
2. On a phone on the same Wi-Fi network, scan the QR code with the camera (or type the address into the browser) and enter the PIN.
3. Tap to take or choose a photo (or choose several: each is morphed in turn and every result lands under *Earlier results*. Tap a photo's thumbnail to give it its own subject type, description and valve; finish, quality and background are shared. A bar shows how far the whole batch has got and about how long is left, and **Retry the failed photos** redoes only the ones that failed), pick what's in it, the finish, quality and background, and tap **Morph!**. Save the result to the phone when it's done.

Without the window, `vinyl-morph --cli --serve` (or `./run.sh --cli --serve`) does the same from a terminal and prints the QR code, address and PIN; `--port` picks another port.

- Gloss, seams, Shape Guide, the valve design, Detail pass and your pooltoy LoRA come from the window's settings at the time of each morph, so phone results match the computer's. With **Other** as the subject type, so do Puffiness and Vinyl Strength. With `--serve`, give these as options (`--gloss 0.9 --lora toy.safetensors`, or `--from-png` to reuse a result's settings).
- Under **Valve**, **Place by hand** lets you tap the photo where the valve goes (with a second valve on, a tap moves the nearer one). **Automatic** places it for you.
- Morphs from the phone and from the window take turns: while one runs, the other waits.
- **Make 3D model** under a result builds its 3D model (see *3D Model* above) and shows it turning. Save the video or the `.glb` model; on an iPhone or iPad, tap the picture below it to see the toy in your room (AR). Android browsers offer the same through Google's AR viewer when the page is plain HTTP (with encryption on, use the Android app). The latest 4 results can be made 3D.
- In an Android browser, the page mentions the Android app at the top. Tap × to hide it.
- The phone page keeps your last choices, and lists the last 12 results under *Earlier results*, also after Vinyl-Morph restarts (they're kept in `~/.local/share/vinyl-morph/phone`). Results from before a restart can be viewed and saved but not made 3D.
- A new PIN is made each time phone access is turned on, or when you click the refresh button beside the PIN in the Phone Access window. A new PIN logs every phone out. After 5 wrong PINs a device is locked out for 5 minutes.
- **Log out** at the bottom of the phone page forgets that phone's login, so it asks for the PIN again.
- The page is plain HTTP unless you turn on **Encrypt the connection (HTTPS)** (`--https` on the command line). Encrypted, the phone also offers a **Share** button. The certificate is this computer's own, so the phone's browser warns about it the first time: choose to continue (Chrome: *Advanced → Proceed*; Safari: *Show Details → visit this website*). It's kept in `~/.config/vinyl-morph`, so the warning doesn't come back unless the computer's address changes. HTTPS needs the `openssl` command, which most Linux systems have. Either way, use it on a network you trust (your home Wi-Fi).
- If the phone can't reach the address, a firewall on the computer is probably blocking port 8765. With ufw (CachyOS's default): `sudo ufw allow 8765/tcp`; with firewalld (Fedora): `sudo firewall-cmd --add-port=8765/tcp`. The Android app also finds the computer by itself on UDP port 8766; if that's blocked too, allow it the same way (`sudo ufw allow 8766/udp`), or scan the QR code instead.

### Away from home
Phone Access is meant for your home network, but with [Tailscale](https://tailscale.com) (a free private network between your own devices) the phone can reach the computer from anywhere:

1. Install Tailscale on the computer and on the phone, and sign in to the same account on both.
2. Turn on Phone Access. The window shows a second address, **Away from home (Tailscale)**, such as `http://100.101.7.42:8765` (the command line prints it too).
3. On the phone, with Tailscale on, open that address in the browser, or in the Android app tap **Enter address** and type it. The app remembers it next to the home address.

The PIN still keeps others out, and only your own devices can reach a Tailscale address. The computer has to be on and awake, with Vinyl-Morph open. With **Encrypt the connection** on, the browser warns about the certificate at the new address too.

### Android app
The browser page above works on any phone. On Android there's also a small app (`android/`), which wraps the same page:

- It finds the computer on the Wi-Fi by itself (or scan the QR code, or type the address), remembers it, and opens it straight away next time. The PIN is asked once per Phone Access session.
- On Android 17 and later, the app asks for local network access the first time (Android lists it under nearby devices). It needs it to reach the computer.
- **Take a photo** opens the camera; **Choose a photo** opens Android's photo picker.
- From the gallery or camera app, **Share → Vinyl-Morph** opens the page with those photos already chosen (up to 20).
- If the computer can't be reached (it's off, or you're out), shared photos are kept for later, and **Choose photos for later** on the first screen adds more. They open on the page, ready to morph, the next time the app finds the computer.
- **Save** puts results in the phone's Pictures, Movies (turntable videos) or Download (3D models) folder, under `Vinyl-Morph`; **Share** opens Android's share menu.
- Tapping a 3D model (the turning model or the picture under it) opens the app's own AR viewer, to see the toy in your room, with encryption on or off. Point the phone at the floor or a table, tap to place the toy, tap again to move it, and pinch or twist to resize or turn it. It needs Google Play Services for AR (ARCore), which the viewer offers to install; phones without ARCore get Google's AR viewer instead. Once the toy is placed, tap the round shutter button for a photo of it in the room (saved to Pictures/Vinyl-Morph), or hold it to film a video of up to a minute (Movies/Vinyl-Morph); either can be shared straight away. **Size** switches between 10 cm, 30 cm and 1 m tall, and **Reset** takes the toy away to place it again.
- **Open in another app** in the AR viewer, or **Open** after saving a 3D model, opens the `.glb` in a 3D viewer on the phone.
- While photos are morphed, the app keeps going in the background (an ongoing "Morphing" notification shows it), so you can switch to another app, even during a batch. When they're done it says so in a notification ("Your toy is ready"); Android 13 and later ask once whether the app may show notifications.
- **Your toys** on the first screen lists the toys made from this phone (the last 30), kept on the phone, even with the computer off. Tap one to save, share or delete it; a toy whose 3D model you made also has **See it in your room**.
- If the computer goes to sleep or Phone Access is turned off while the app is in the background, the app says so when you come back to it.
- Once a day the app checks GitHub for a newer release and offers to install it: it downloads the APK, checks it against the checksum GitHub publishes, and hands it to Android's installer (Android asks once to let the app install updates). Update Vinyl-Morph on the computer too, so the two match.
- With **Encrypt the connection** on, the app asks once whether to trust the computer's certificate and then accepts only that one (it warns if it changes).

To install it, scan the **Android App** QR code in the Phone Access window with the phone, or download the APK from the [releases page](https://github.com/Gshoe2006/Vinyl-Morph/releases); Android asks once to allow installing from your browser. `Vinyl-Morph-<version>.apk` works on any phone; the ones named for a chip type are about 10 MB instead of 17 (`arm64-v8a` suits nearly every phone from the last several years), and the app's own updates pick the right one. The app needs Android 10 or later. To build it, install Android Studio (or the Android SDK 37 and JDK 17) and run `./gradlew assembleRelease` in `android/`. Releases attach a signed APK when the signing key is set up in the repository's secrets.

Releases are made by CI: when a push to `main` brings a version in `core.py` that has no tag yet, the Packages workflow builds everything, creates the `v<version>` tag and release with that version's notes from `CHANGELOG.md`, and attaches the packages. Pushing a `v*` tag by hand does the same. To publish each release to the AUR as well, add an SSH key to an AUR account and save the private key as the repository secret `AUR_SSH_KEY`; the workflow then pushes the new PKGBUILD to the `vinyl-morph` AUR package (the first push creates it). Without the secret it skips that step.

## Updates
Once a day Vinyl-Morph asks GitHub for the latest release. Nothing about you, your photos or your settings is sent, though GitHub sees the request come from your address. Turn it off in **Preferences → Updates**, or use **Check for Updates** in the menu any time. When a newer version is out, a banner offers it. For the .deb, .rpm and Arch packages, **Install** downloads the package, checks it against the checksum GitHub publishes, and installs it after asking for your password (through `pkexec`, the system's standard password prompt); restart to use the new version. Otherwise:
- **AppImage:** downloads the new AppImage and replaces this one; restart to use it.
- **.deb / .rpm:** downloads the package to your Downloads folder and opens it in your software installer.
- **Flatpak:** downloads the bundle in your browser and shows the `flatpak install` command.
- **Arch, AUR or CachyOS package, or a git checkout:** shows the command to run (`yay -Syu vinyl-morph`, or `sudo pacman -U` with the release's Arch package; `git pull && ./install.sh`).

## Hardware Notes
- **Choosing a device:** Preferences lists the CPU and each GPU PyTorch can see. Automatic uses the first GPU, or the CPU if there is none.
- **Memory:** a GPU with 14 GB or more (an RX 7800 XT, an RTX 4080) keeps the whole model on the card: a morph there used about 3 GB of RAM and peaked at 11.5 GB of VRAM. Smaller cards keep the model in RAM and move each part onto the card as it runs (about 11 GB of RAM). **Free Memory** in the menu, or **Free memory when idle** in Preferences, unloads the models until the next morph.
- **NVIDIA GPU (8GB+ VRAM recommended):** Under 14 GB of VRAM, uses `enable_model_cpu_offload()`; FP16 VAE tiling always. For 6GB VRAM GPUs, turn on **Low memory mode** in Preferences; it offloads layer by layer (slower, least VRAM).
- **CPU only:** SDXL in full precision needs about 14 GB of RAM. **Low memory mode** runs it in bfloat16, which needs about half that; on a 4-core CPU a Fast morph took about 3 minutes in testing.
- **AMD GPU (ROCm):** `./install.sh` detects AMD and NVIDIA GPUs and installs the matching PyTorch build (override with `--rocm`, `--cuda` or `--cpu`). The ROCm build was tested on an RX 7800 XT. If an older install left the NVIDIA build on an AMD machine, morphs run on the CPU: run `./install.sh` again. Set `VINYL_MORPH_ROCM_INDEX` to use another PyTorch ROCm wheel index.
- **First Launch:** a setup window downloads the model weights (about 10.4 GB with a graphics card, 17.2 GB on the CPU) to `~/.cache/huggingface` and `~/.u2net` (or `~/.rembg` with newer rembg versions), showing how much is left and how long it will take. Hide it to keep using the app while it downloads, or choose **Later** to download on the first morph (the status line then shows the progress). Open it again from the menu: **Download AI Models…**. The command line shows the same progress on one line. The first morph with an SD 1.5 LoRA downloads another ~2.7 GB (SD 1.5 and its depth ControlNet), and the first time you make 2 or 4 variations, the 1.7 GB model that picks the best one downloads in the background while they're made; if it isn't done when they are, the status line and progress bar show how far it has got.
- **SD 1.5 vs SDXL:** SD 1.5 morphs are about 3× faster (≈27 s vs ≈90 s per morph on a Radeon 890M) at lower resolution. Only one model family is kept in memory; switching LoRA family reloads models.

## Known Limitations
- **Furry pets** can stay photo-like at Balanced; their Turbo drafts (Quick Preview) usually look more like vinyl.
- **People with big objects** (a guitar, a bike) stay photo-like, and the automatic valve can land on the object: turn on **Manual Valve** and click where it should go.
- **Curly hair** sometimes turns cap-like; Quick Preview's automatic pick helps find a seed that keeps it.
- Results depend a lot on the seed: Quick Preview renders four drafts to choose from.
- **3D models** are reliefs: the front follows the picture, but the back, the sides of thin parts and anything hidden in the picture are guessed, so the model looks best from the front and up to about 60° to each side.

## License

Vinyl-Morph is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE).

The models it downloads have their own licenses, which apply to how you use them and what you make with them:
- Stable Diffusion XL base 1.0: CreativeML Open RAIL++-M
- Stable Diffusion 1.5 (used only with SD 1.5 LoRAs): CreativeML Open RAIL-M
- SDXL and SD 1.5 depth ControlNets, the SDXL canny (edge) ControlNet, the SDXL fp16 VAE, MiDaS (Intel/dpt-hybrid-midas), and rembg's BiRefNet (birefnet-general and birefnet-general-lite) and isnet-general-use: see each model's page on Hugging Face or GitHub
- Real-ESRGAN: BSD 3-Clause

LoRAs and checkpoints you load yourself keep their own licenses.
