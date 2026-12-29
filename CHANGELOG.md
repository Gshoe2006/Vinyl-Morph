# Changelog

## [Unreleased]

## [0.8.2] - 2026-12-29

### Fixed
- First-run setup on Arch and CachyOS failed with `No module named 'fastjsonschema'`: newer rembg versions need it, and setup skipped rembg's own requirements. They are now installed with it.
- scikit-image is now installed by the app's own requirements: newer rembg versions no longer bring it, and morphing needs it.

## [0.8.1] - 2026-12-15

### Added
- **Morph Again** for History results from an earlier session: it makes the result again from the same photo (the original file if it's still there, else the copy kept with History), settings and seed, so its background can be changed and it can be made 3D.

## [0.8.0] - 2026-12-14

### Added
- History is kept between sessions: the desktop app's last 24 results and the phone page's last 12 are still there after Vinyl-Morph restarts (in `~/.local/share/vinyl-morph`). Results from an earlier session can be viewed and saved; changing the background or making 3D needs morphing again.
- **Your toys** in the Android app keeps a toy's 3D model too, once made, so **See it in your room** works with the computer off.

## [0.7.9] - 2026-12-14

### Added
- The Android app's AR viewer films too: hold the shutter button for a video of the toy in your room (up to a minute, saved to Movies/Vinyl-Morph); tap it for a photo as before.
- AR **Size** (10 cm, 30 cm or 1 m tall) and **Reset** buttons.
- The Android app keeps going while photos are morphed in the background, with an ongoing notification, and says when they're done ("Your toy is ready"). Batches carry on too.
- **Your toys** in the Android app: the last 30 toys made from the phone, kept on it, to save, share or delete after the computer has forgotten them.

## [0.7.8] - 2026-12-14

### Fixed
- The Android APKs for one chip type are named `Vinyl-Morph-<version>.<chip>.apk`, so GitHub lists the APK for any phone first. The app before 0.7.7 updates to the first APK listed, and could otherwise get one its phone can't install.
- Photos kept for later in the Android app could replace one another when two were kept within the same millisecond.

## [0.7.7] - 2026-12-14

### Added
- The Android app's AR viewer has a shutter button: it saves a photo of the toy in your room to Pictures/Vinyl-Morph and offers to share it.
- Photos for later: when the Android app can't reach the computer, shared photos are kept, and **Choose photos for later** adds more. They open on the page the next time the computer is found.
- Away from home: with Tailscale on the computer and the phone, the Phone Access window (and `--serve`) shows the computer's Tailscale address, which the phone can open from anywhere. The README explains how.
- Releases also attach an Android APK per chip type, about 10 MB instead of 17; the app's updates pick the one for the phone.

### Changed
- CI fetches the Android build's dependencies with retries, so a download that fails now and then doesn't fail the build.

## [0.7.6] - 2026-12-11

### Added
- The Android app has its own AR viewer, built on ARCore, for seeing a 3D model in your room. Google's AR viewer closes straight away on some phones (seen on Android 17), so the app no longer depends on it. Tap to place the toy, tap again to move it, and pinch or twist to resize or turn it. It works with encryption on or off.
- **Open in another app** in the AR viewer, and **Open** after saving a 3D model, open the `.glb` in a 3D viewer on the phone.

### Changed
- The Android app is now about 17 MB, up from about 1 MB, for the AR viewer's 3D renderer.

## [0.7.5] - 2026-12-10

### Fixed
- Android app: on Android 17 it couldn't reach the computer at all. It now asks for Android's new local network access permission.
- Android app: when the Wi-Fi doesn't pass its search on to the computer (a computer on a cable often misses it), the app asks each address on the network in turn.
- Phone page: tapping the turning 3D model opens AR too, not only the small picture under it.
- Android app: if Google's AR viewer closes straight away, the app says so instead of doing nothing.

## [0.7.4] - 2026-12-10

### Added
- Phone page: in a batch, each photo keeps its own subject type, description and valve; tap its thumbnail to change them.
- Phone page: a bar shows how far a batch has got and about how long is left.
- Phone page: **Retry the failed photos** redoes only the photos in a batch that failed.
- Phone page: **Log out** forgets the phone's login, so a PIN can be entered again (in the Android app too).
- Phone Access: a button beside the PIN makes a new one and logs every phone out.

### Fixed
- Android app: **Scan QR code** crashed the app. The release build's shrinking broke the scanner.
- Android app: when a typed address didn't answer, the real error was replaced by "No computer answered" from the search.
- 3D models: the slight ripples just inside the edge are smoothed out.

## [0.7.3] - 2026-12-10

### Added
- Updates: for the .deb, .rpm and Arch packages, **Install** in the update banner downloads the package, checks its checksum and installs it, asking for your password once.
- Android app: offers newer versions with **Install**, which downloads the APK, checks its checksum and hands it to Android's installer.
- Android app: **Share → Vinyl-Morph** from the gallery or camera opens the page with those photos chosen.
- Phone page: choose several photos at once; each is morphed in turn with the same settings.
- Releases: each release can also be pushed to the AUR, once an `AUR_SSH_KEY` secret is set.

### Fixed
- 3D models: the dark line down the side, where the front meets the back, is gone. The edge now curves round to the back, and the turntable no longer shows the back through the front.
- Phone page: logging in over plain HTTP failed silently on a phone that had used Phone Access with encryption on before. The page now also says so if the browser doesn't keep the login.

## [0.7.2] - 2026-12-10

### Added
- Phone page: in an Android browser, a note at the top links to the Android app (tap × to hide it).
- Phone page: Android browsers can see 3D models in your room through Google's AR viewer, when Phone Access is plain HTTP.
- Releases: merging a new version into `main` creates the tag and release automatically, with notes from this changelog.

### Changed
- Android app: the Gradle wrapper scripts are regenerated for Gradle 9.9.3.

## [0.7.1] - 2026-12-10

### Added
- Phone page: **Place by hand** under **Valve** lets you tap the photo where the valve goes, in the Android app and in any phone browser.
- Phone Access window: an **Android App** QR code that downloads the app.
- Android app: AR works with **Encrypt the connection** on. The app fetches the model and hands it to Google's AR viewer from the phone.
- Android app: says so when the computer can't be reached after you come back to the app.
- Android app: checks once a day for a newer release and offers to download it.

### Changed
- 3D models: the line where the front meets the back no longer shows bright dashes.
- Android app: built with Android Gradle Plugin 9.5, Gradle 9.9 and newer AndroidX libraries, and targets Android 17 (SDK 37).

### Fixed
- A window test of the 3D Model window could fail when the start-up checks were slow.

## [0.7.0] - 2026-12-09

### Added
- **An Android app** (`android/`) for Phone Access. It finds the computer on the Wi-Fi by itself
  (or from its QR code or address) and reopens it next time. It takes photos with the camera,
  saves results to the phone's Pictures, Movies and Download folders, shares them with Android's
  share menu, and opens 3D models in Google's AR viewer. With HTTPS on, it trusts the computer's
  own certificate once and then accepts only that one. The computer does the morphing, as with
  the browser page.
- **Phone Access answers the Android app** on UDP port 8766, with the computer's name, address
  and certificate fingerprint.

## [0.6.6] - 2026-12-09

### Changed
- **No more deprecated GTK calls** for the photos, thumbnails and 3D preview: they're drawn
  without GdkPixbuf, which GTK is phasing out.
- **Tests:** the automatic checks on GitHub now run the window tests (with GTK 4 on Arch and a
  virtual display), the 3D video tests, and current versions of transformers instead of an old
  pinned one, as the app installs.

### Fixed
- **A test of the Phone Access QR code failed now and then:** the code was fine (zbar reads every
  address), but OpenCV's reader, used by the test, misses about 1 address in 8.

## [0.6.5] - 2026-12-09

### Changed
- **The picking model downloads while the variations are made:** the first time you make 2 or
  4 variations, its 1.7 GB download starts as soon as the first one begins, instead of after
  they all finish. In testing it finished before the first variation did.
- **The progress bar fills while models download** in the desktop app, for the picking model
  and for a first morph's models, as it already did on the phone page.
- **Tests:** the automatic checks on GitHub now install PyTorch (CPU only) and run the engine
  tests, about 60 more than before, which had been skipped.

### Fixed
- **3D models:** the line down the side, where the front meets the back, no longer shows
  stripes of light and shade.

## [0.6.4] - 2026-12-08

### Added
- **Free Memory** in the menu unloads the AI models, and **Free memory when idle** in
  Preferences does it after 5, 15 (the default) or 60 minutes without a morph, or never. The
  next morph loads them again, which took about 3 seconds longer in testing.

### Changed
- **Much less memory:** a morph on a 16 GB graphics card used 21 GB of RAM; it now uses about
  3 GB.
  - The photo cut-out (BiRefNet) kept 7.6 GB after each photo, and more with every photo;
    it now keeps 1.8 GB, at the same speed.
  - A graphics card with 14 GB or more keeps the whole model on the card instead of a copy in
    RAM (about 6 GB), and morphs are a little faster. Smaller cards work as before, using
    about 11 GB of RAM instead of 21.
  - The model that picks the best variation is unloaded after picking (1.6 GB).
  - Memory the app frees is given back to the system.

## [0.6.3] - 2026-12-08

### Changed
- **Smaller first download:** the first-time setup now downloads about 10.4 GB with a graphics
  card (was 12) and 17.2 GB on the CPU (was 19). The 1.7 GB model that picks the most toy-like
  of several variations downloads the first time you make more than one, with progress in the
  status line (and on the phone page).
- **3D models of people** are dressed the same at the back: the shirt and trousers go round,
  and the back of the head takes the hair's colour instead of the face's. Before, the arms'
  skin spread over the back of the shirt, and a thin figure's jeans and hair came out grey.
- The automatic pick also marks down a result that turned a plain part of the photo (a white
  chest, grey fur) a vivid colour, even one the photo has elsewhere.

### Fixed
- The phone page's progress bar fills while the models download the first time, instead of
  spinning; *Make 3D model* does the same if the depth model has to download.

## [0.6.2] - 2026-12-08

### Added
- **First-time setup window:** on the first launch, Vinyl-Morph offers to download its AI
  models with a progress bar, the size, the speed and the time left. Hide it to keep using
  the app, or choose *Later* to download on the first morph, which now shows the same
  progress in the status line (and on one line on the command line). Reopen it from the menu:
  *Download AI Models…*.
- The 3D window's *Save Model…* has a format drop-down (GLB, STL, USDZ) showing each file's
  size, and the save dialogs filter by file type.

### Changed
- The back of a 3D model takes the colours of the toy's sides, as flat vinyl panels, instead
  of a blurred copy of the front: a corgi's back is orange rather than a brownish wash, and
  its face and white chest stay in front.

### Fixed
- A 3D model of a toy cut off by the picture's edge (a macaw's tail, the shoulders of a
  close-up) ended in a flat wall there; the cut now closes round like the rest of the outline.

## [0.6.1] - 2026-12-08

### Added
- **3D from the phone:** under a phone result, *Make 3D model* builds the toy's 3D model on the
  computer and shows it turning. Save the video (MP4) or the model (`.glb`); on an iPhone or
  iPad, tap the picture below it to see the toy in your room with AR Quick Look (`.usdz`). The latest
  4 results can be made 3D.
- `.usdz` models (for AR on iPhone and iPad) from *Save Model…* and `--model usdz`.

### Changed
- The back of a 3D model follows the toy's body (a fuller back behind a belly, a rounder
  head) instead of being a plain cushion; small features like a snout still stay in front.
- Turntable MP4s use whichever H.264 encoder ffmpeg has, or its built-in MPEG-4 encoder,
  so MP4 works in the Flatpak and with ffmpeg builds without libx264.

### Fixed
- The automatic pick's colour checks looked at the result on its chosen background: on the
  photo or a colour, the background counted as toy and hid a new colour patch. They now look
  at the toy on the studio grey.

## [0.6.0] - 2026-12-08

### Added
- **3D Model** (*Export ▸ 3D Model…*): a puffy 3D model of the result, built from its depth.
  Turn and tilt it in its window, then save a photo of it (PNG, transparent background), a
  looping turntable video (MP4 or WebM with ffmpeg, or WebP or GIF; a full turn or a sway), or
  the model: `.glb` with its colours for viewers and Blender, or `.stl` for 3D printing. The
  front follows the picture; the back is a rounded guess.
- Command line: `--model glb|stl`, `--turntable mp4|webm|gif|webp` (with `--motion spin|sway`)
  and `--snapshot` (with `--angle`) save these next to each result.

## [0.5.1] - 2026-12-07

### Added
- Phone Access shows a **QR code** of its address: point the phone's camera at it instead of
  typing. `--serve` prints it in the terminal.
- **Encrypt the connection (HTTPS)** in Phone Access, or `--serve --https`: the page is served
  with this computer's own certificate, and the phone offers a Share button. The phone warns
  about the certificate the first time.

### Changed
- Phone morphs use the window's look settings: gloss, seams, Shape Guide, the valve design,
  Detail pass and the pooltoy LoRA (and Puffiness and Vinyl Strength with subject type Other).
  With `--serve`, the look options given on the command line.
- For animals, the automatic pick passes over results whose colours changed hue from the
  photo: a corgi came out yellow with dull red patches on one seed, and the pick had scored it
  highest of seven, as none of its colours were more vivid than its orange fur.

## [0.5.0] - 2026-12-05

### Added
- **Phone Access** (menu → Phone Access, or `--cli --serve`): a page that a phone's browser opens
  over your Wi-Fi to send a photo and get the toy back, with this computer doing the morphing.
  It asks for a PIN shown on the computer, offers the subject type, finish, quality, background
  and 1, 2 or 4 results (keeping the most toy-like), and lists the session's earlier results.
  Phone and window morphs take turns on the one engine.

## [0.4.4] - 2026-12-04

### Added
- **Photo cut-out** in Preferences: Fast uses BiRefNet lite, which takes half the time on the
  CPU (3.5 s instead of 7 s per photo on 4 cores) and downloads 0.2 GB instead of 0.9 GB. It
  still keeps a white puppy on a white blanket whole, with slightly rougher outlines.
  Automatic, the default, uses Fast on computers with 8 CPU threads or fewer. On the command
  line, `--cutout auto|best|fast`.

### Changed
- When you paint the mask yourself, the automatic pick checks for new colours on what you
  painted rather than on the automatic cut-out: a dog holding a red ball you painted out
  can't get the ball's red on its belly without being marked down.
- For people, the automatic pick passes over results whose face has a different skin tone
  from the photo: a dark-skinned man came out light-skinned on 2 of 4 seeds, and the pick
  chose one of them. Only when the face fills enough of the photo to judge.

- Shaggy dogs look like vinyl: the edge guide no longer traces every strand of a long coat
  on furry pets, so an Old English sheepdog that kept real-looking fur on all 4 test seeds
  now comes out as a molded toy. Short-haired pets look the same or smoother.

### Fixed
- In a head-and-shoulders portrait, the automatic valve no longer lands on the face (it sat
  over a woman's eye on every seed): it goes on the shoulder below the face instead.

## [0.4.3] - 2026-12-04

### Added
- An Arch Linux package (`vinyl-morph-<version>-1-any.pkg.tar.zst`) is attached to each release:
  install it with `sudo pacman -U`, which also pulls in PyTorch and the rest from the Arch repos.
  For pacman installs, the update dialog offers it alongside the AUR helper command.

## [0.4.2] - 2026-12-04

### Fixed
- Vinyl-Morph no longer closes at startup on computers with an AMD integrated GPU, such as a
  Ryzen 9000's Radeon 610M: checking that GPU crashed AMD's driver, and the app with it, on
  about one launch in three. Each GPU is now tested in a separate process, so a crash only
  marks that GPU as unusable.

## [0.4.1] - 2026-12-04

### Fixed
- Pets that match their background are cut out whole: a white puppy on a white blanket and a
  dark tabby on a dark rug used to lose their bodies on every seed. Photos are now cut out
  with BiRefNet, which also keeps a woman's shoulders the old model dropped. It takes about
  5 s per photo on the CPU, once per photo (variations and re-morphs reuse it), and the first
  morph downloads 0.9 GB more.

### Changed
- The automatic pick passes over results with a patch of colour much more vivid than anything
  of that colour on the subject in the photo, such as a corgi given a bright red belly, or a
  border collie whose chest took the grass's green. Only with the Natural finish and no LoRA,
  since the other finishes add colour on purpose.

### Added
- The README shows the app and a before/after gallery.

## [0.4.0] - 2026-12-03

### Changed
- Furry pets look like vinyl toys: with Subject Type Pet, or a Subject such as "cat" or
  "corgi", the prompt describes a molded vinyl animal with its fur only painted on, and keeps
  fur texture and whiskers out. A tuxedo cat used to keep its real fur at Balanced.
- Smarter automatic valve placement: on people it goes on the side of the chest, so it no
  longer lands on a guitar or on hands holding something; on animals it moves off thin parts
  such as a bird's legs.

### Added
- **Updates**: once a day Vinyl-Morph asks GitHub whether a newer version is out (turn it off
  in Preferences, or check any time from the menu). A banner offers the update, done the way
  that suits your install: an AppImage replaces itself, a .deb or .rpm opens in your software
  installer, a Flatpak bundle downloads with its install command, and AUR or git installs get
  the command to run.
- **Batch Folder picks the best result**: with Variations set to 2 or 4, each photo is morphed
  that many times with different seeds and the most toy-like result is saved. On the command
  line, `--best-of N` does the same.

## [0.3.0] - 2026-12-03

### Added
- **Trigger Words** for a LoRA, next to its tags: many LoRAs don't store the words they were
  trained with, and without them the LoRA barely shows. They're remembered per LoRA, saved in
  result PNGs, and on the command line as `--lora-trigger`.
- Quick Preview and Variations pick the most toy-like result automatically: CLIP ranks the
  results (each thumbnail's tooltip shows its place) and the best is selected. The first time,
  it downloads 1.7 GB.

### Fixed
- A pale toy against the grey backdrop could lose part of its body in the result (a corgi
  draft kept only its head; a bride's skirt came out in ragged pieces): the subject's own
  outline is now always part of the cut-out.

### Changed
- Busy clothes on people (lace, knits, prints) no longer turn into rainbow confetti: a bride's
  lace dress now comes out white and glossy on every test seed. Smoothing the photo or the
  edge guide, or repainting less, didn't help; keeping speckles out of the prompt did.
- People look much more like toys: with Subject Type Person, or a Subject that names a person
  ("woman", "boy"...), the prompt describes an inflatable doll with a toy face and vinyl
  clothes, and Vinyl Strength can repaint more of the photo (up to 0.85 instead of 0.78).
  Before, people stayed photo-like at every slider setting. The Person subject type is now
  0.75/0.95 (was 0.60/0.90).
- Turbo works with pooltoy LoRAs (SDXL and SD 1.5) instead of falling back to Fast.
- Quick Preview drafts render with Turbo. Drafts of people render at full size (about 11 s
  instead of 5 s): at preview size their hair nearly always turned into a cap.
- For people whose photo shows their hair, the automatic pick prefers results that kept it.
- The tube stem valve renders as a clean white stem at Balanced; "clear" came out as a
  rainbow-coloured blob.

## [0.2.0] - 2026-12-01

### Added
- **Shape Guide** slider: how closely the toy follows the photo's outlines, face and hair.
  Lower is looser and more toy-like; higher keeps more likeness. The default matches 0.1.3.
- **Valve designs**: classic plug, tube stem, flat screw cap, or no valve, in a new Valve menu.
- **Second valve**, placed automatically or by hand; with two, a click moves the nearer one.
- **Turbo** quality: 8-step renders with the LCM LoRA, about 3x faster than Balanced (11 s
  instead of 30 s on an RX 7800 XT) with no visible loss. Not combined with a pooltoy LoRA;
  Fast is used then. The first Turbo morph downloads 0.4 GB.
- Command line: `--shape-guide`, `--valve-style`, `--extra-valve`, `--valve2` and
  `--quality turbo`.

### Changed
- SD 1.5 LoRAs get the edge guide too, so their shapes hold like SDXL's.
- Valves are outlined in the edge guide's map, so it no longer erases them.
- Small animal subject type: 0.45/0.75 (was 0.25/0.65). The edge guide keeps beaks and eyes
  at higher Puffiness, so small animals can look more like toys. Pet and Person are unchanged
  after the same test.

### Fixed
- SD 1.5 morphs ran out of memory on a 16 GB GPU once the edge guide was added; attention is
  now sliced in both ControlNets (5.5 GB peak, including the detail pass).

## [0.1.3] - 2026-12-01

### Changed
- Shapes survive the morph much better: an edge (canny) ControlNet now guides SDXL alongside
  the depth one, keeping faces, beaks, ears and hair in place. In testing, a person's curly
  hair no longer turns into a hat, and a robin keeps its head on seeds where it used to warp.
  It adds a 0.6 GB download on the first morph and no measurable time per morph.
- AMD installs are about 11 GB smaller: after installing PyTorch for ROCm, the launcher and
  `install.sh` keep GPU kernels only for the AMD GPU families in your computer (an RX 7800 XT
  setup went from 19 GB to 7.6 GB). Adding a GPU of another family reinstalls them
  automatically; `VINYL_MORPH_KEEP_ALL_GPUS=1` keeps every family.

### Fixed
- The Fedora package installs on Fedora 45: it now requires `gobject-introspection` (GTK
  failed to import without its cairo typelib) and takes onnxruntime and scikit-image from
  Fedora, since PyPI has no builds of them for Python 3.15 yet. Tested in a Fedora 45 root.
- First-run setup checks that GTK and libadwaita really import, not only that they're listed.
- No D-Bus error is printed during setup when there is no desktop to show notifications on.

## [0.1.2] - 2026-12-01

### Added
- Packages for every Linux distribution, attached to each release: `.deb` (Debian, Ubuntu),
  `.rpm` (Fedora), Flatpak, AppImage, and a stable AUR package. The first launch installs
  PyTorch for your GPU (AMD, NVIDIA or CPU) into a per-user folder.

### Fixed
- The window no longer freezes while a GPU is first checked: the check runs in the background
  at startup and in Preferences.
- First-run setup no longer reports success when a step failed (this affected the CachyOS
  launcher too).
- LoRAs made for models Vinyl-Morph can't run, such as Anima or other diffusion transformers,
  are refused with a clear message instead of being silently ignored.

## [0.1.1] - 2026-12-01

### Fixed
- `install.sh` installs the PyTorch build for the GPU it finds (NVIDIA, AMD or none) instead of
  always the NVIDIA one, which made AMD machines run every morph on the CPU. Both installers no
  longer mistake "Intel Corporation" for an AMD GPU.
- GPUs PyTorch lists but can't run on (such as a Radeon 610M iGPU with the ROCm build) are
  refused in Preferences and the CLI, and Automatic skips them.
- Ctrl+Enter still morphs while painting the mask with the keyboard.

### Added
- Paint the mask with the keyboard: arrow keys move the brush, Space or Enter paints,
  + or - resizes.

### Changed
- Subject types tuned from test sweeps: Small animal 0.25/0.65 (was 0.25/0.75), Person 0.6/0.9
  (was 0.45/0.7); Pet stays 0.55/0.75.

## [0.1.0] - 2026-11-30

First release.

### Morphing
- Local pipeline: rembg subject isolation, MiDaS depth, SDXL with a depth ControlNet.
- Puffiness and Vinyl Strength sliders, plus Material Gloss and Seam Prominence.
- Subject Type (Small animal, Pet, Person) sets Puffiness and Vinyl Strength in one step.
- Six vinyl finishes: Natural, Tinted, Translucent, Glitter, Metallic and Beach-Ball, with a tint colour.
- Automatic or hand-placed air valve.
- Edit Mask: see and paint the mask of what gets morphed.
- Pooltoy LoRA support for SDXL-family and SD 1.5 LoRAs, with their trigger and material tags.
- Seed, quality (Fast, Balanced, Best), variations, Quick Preview drafts and cancel.
- Optional detail pass that re-renders small subjects at higher resolution.

### Results
- Instant background switching: original, studio or transparent.
- Compare slider, History of the session's results, and saved Presets.
- Export PNG with 4× Real-ESRGAN upscaling, Before/After images and Inflation GIFs.
- Exported PNGs record their settings; opening one restores them.
- Batch morphing of a whole folder.

### App
- Preferences: device (CPU or any GPU), low memory mode, output size and edge softness.
- Command line tool (`run.sh --cli`, `vinyl-morph --cli`) sharing the app's settings format.
- CachyOS/Arch package and an installer for other distributions.

### Known limitations
- Without a pooltoy LoRA, how well the subject's shape survives depends a lot on the seed;
  Quick Preview helps find a good one.
- The Pet and Person subject types are starting values, not tuned ones.
- Tested on CPU only before release; GPU device choice and low memory mode on GPU are untested.
