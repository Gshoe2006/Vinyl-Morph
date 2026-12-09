#!/usr/bin/env python3
"""Command-line Vinyl-Morph: morph a photo (or a folder of photos) without the GUI.

Examples:
    python3 cli.py robin.jpg --subject robin --subject-type small_animal --seed 42
    python3 cli.py photos/ --quality fast --background transparent
    python3 cli.py cat.jpg --from-png earlier_result.png   # reuse a result's settings
"""
import argparse
import dataclasses
import json
import os
import sys
import time
from typing import List, Optional

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
VINYL_STYLES = ["natural", "tinted", "translucent", "glitter", "metallic", "beachball"]
BG_MODES = ["original", "studio", "transparent"]


def _unit(value: str) -> float:
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return v


def _count(value: str) -> int:
    v = int(value)
    if not 1 <= v <= 16:
        raise argparse.ArgumentTypeError("must be from 1 to 16")
    return v


def _tint(value: str):
    v = value.lstrip("#")
    if len(v) != 6:
        raise argparse.ArgumentTypeError("use a hex colour like #00afff")
    try:
        return tuple(int(v[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        raise argparse.ArgumentTypeError("use a hex colour like #00afff")


def _valve(value: str):
    try:
        x, y = (float(p) for p in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("use two numbers from 0 to 1, like 0.7,0.75")
    return (min(0.95, max(0.05, x)), min(0.95, max(0.05, y)))


def build_parser() -> argparse.ArgumentParser:
    from core import (
        OUTPUT_SIZE_GENERATION, OUTPUT_SIZE_ORIGINAL, QUALITY_STEPS, SUBJECT_TYPES, VALVE_STYLES,
        __version__,
    )

    p = argparse.ArgumentParser(
        prog="vinyl-morph-cli",
        description="Morph photos into glossy inflatable pooltoys from the command line.",
    )
    p.add_argument("input", nargs="?", help="a photo, or a folder of photos")
    p.add_argument("-o", "--output", help="output PNG, or folder for several photos "
                   "(default: <name>_pooltoy.png next to each photo)")
    p.add_argument("--list-devices", action="store_true", help="list devices and exit")
    p.add_argument("--serve", action="store_true",
                   help="phone access: morph photos sent from a phone's browser on the same "
                        "network (prints the address and a PIN; Ctrl+C stops)")
    p.add_argument("--port", type=int, default=8765, help="port for --serve (default 8765)")
    p.add_argument("--https", action="store_true",
                   help="with --serve: encrypt the connection with a self-signed certificate "
                        "(the phone warns once; enables its Share button)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--from-png", metavar="RESULT.png",
                   help="start from the settings saved in an earlier Vinyl-Morph result")

    look = p.add_argument_group("look")
    look.add_argument("--subject-type", choices=sorted(SUBJECT_TYPES),
                      help="set Puffiness and Vinyl Strength for a kind of subject")
    look.add_argument("--puffiness", type=_unit, help="0-1: depth blur and silhouette spread")
    look.add_argument("--vinyl-strength", type=_unit, help="0-1: how much of the photo is repainted")
    look.add_argument("--shape-guide", type=_unit,
                      help="0-1: how closely the photo's outlines are followed (default 0.5)")
    look.add_argument("--gloss", type=_unit)
    look.add_argument("--seams", type=_unit, help="seam prominence, 0-1")
    look.add_argument("--finish", choices=VINYL_STYLES)
    look.add_argument("--tint", type=_tint, help="tint colour, e.g. #00afff")
    look.add_argument("--background", choices=BG_MODES)
    look.add_argument("--subject", help='what is in the photo, e.g. "white puppy"')
    look.add_argument("--valve", type=_valve, metavar="X,Y",
                      help="place the valve at a point, 0-1 across and down")
    look.add_argument("--valve-style", choices=list(VALVE_STYLES),
                      help="valve design: " + ", ".join(
                          f"{k} ({v[0].lower()})" for k, v in VALVE_STYLES.items()))
    look.add_argument("--extra-valve", action="store_true", default=None,
                      help="add a second valve (placed automatically, or with --valve2)")
    look.add_argument("--valve2", type=_valve, metavar="X,Y",
                      help="place the second valve at a point (implies --extra-valve); "
                           "placed valves go by hand together, so also give --valve")

    gen = p.add_argument_group("generation")
    gen.add_argument("--seed", type=int, help="-1 for random")
    gen.add_argument("--quality", choices=["turbo"] + list(QUALITY_STEPS),
                     help="turbo renders in 8 steps, about 3x faster")
    gen.add_argument("--steps", type=int, help="override the step count")
    gen.add_argument("--preview", action="store_true", help="small, fast draft")
    gen.add_argument("--best-of", type=_count, default=1, metavar="N",
                     help="render N results per photo with different seeds and keep the most "
                          "toy-like (try it with --quality turbo)")
    gen.add_argument("--lora", help="pooltoy LoRA .safetensors")
    gen.add_argument("--lora-scale", type=float)
    gen.add_argument("--lora-trigger", metavar="WORDS",
                     help='trigger words for a LoRA that does not store its own, e.g. "pooltoy, inflatable"')
    gen.add_argument("--sd15-base", help="SD 1.5 checkpoint for SD 1.5 LoRAs")

    out = p.add_argument_group("output")
    out.add_argument("--output-size", choices=[OUTPUT_SIZE_ORIGINAL, OUTPUT_SIZE_GENERATION])
    out.add_argument("--edge-softness", type=float, help="cut-out edge blur in pixels (default 1)")

    three = p.add_argument_group(
        "3D", "a puffy 3D model of each result, built from its depth (the back is guessed); "
              "files are saved next to the result PNG")
    three.add_argument("--model", choices=["glb", "stl", "usdz"],
                       help="save a 3D model: glb (textured, for viewers and Blender), "
                            "stl (for 3D printing) or usdz (for AR on iPhone and iPad)")
    three.add_argument("--turntable", choices=["mp4", "webm", "gif", "webp"],
                       help="save a looping video of the model turning (mp4 and webm need ffmpeg)")
    three.add_argument("--motion", choices=["spin", "sway"], default="spin",
                       help="turntable motion: a full turn, or rocking side to side (default spin)")
    three.add_argument("--snapshot", action="store_true",
                       help="save a still PNG of the model, turned by --angle")
    three.add_argument("--angle", type=float, default=30.0,
                       help="degrees the --snapshot is turned (default 30)")

    dev = p.add_argument_group("device")
    dev.add_argument("--device", default="auto", help='"auto", "cpu", or "cuda:0", "cuda:1"...')
    dev.add_argument("--low-memory", action="store_true",
                     help="bfloat16 on CPU (about half the RAM); layer offload on GPU")
    # backend.CUTOUT_CHOICES, spelled out so --help doesn't load PyTorch.
    dev.add_argument("--cutout", choices=["auto", "best", "fast"], default="auto",
                     help="photo cut-out model: best (BiRefNet), fast (BiRefNet lite, half the "
                          "time on a CPU), or auto: fast with 8 CPU threads or fewer")
    return p


def read_png_settings(path: str) -> Optional[dict]:
    """The settings a Vinyl-Morph result PNG (from the app or this tool) was made with."""
    from PIL import Image

    from core import PNG_SETTINGS_KEY

    try:
        with Image.open(path) as img:
            raw = img.info.get(PNG_SETTINGS_KEY)
        settings = json.loads(raw) if raw else None
    except (OSError, ValueError):
        return None
    return settings if isinstance(settings, dict) else None


def save_png_with_settings(img, path: str, params, source_path: Optional[str]):
    """Saves a result PNG with its settings, in the same format the app writes."""
    from PIL.PngImagePlugin import PngInfo

    from core import PNG_SETTINGS_KEY, params_to_settings

    info = PngInfo()
    info.add_text(PNG_SETTINGS_KEY, json.dumps(
        dict(params_to_settings(params), source_path=os.path.abspath(source_path) if source_path else None)
    ))
    img.save(path, format="PNG", pnginfo=info)


def params_from_args(args, base_settings: Optional[dict] = None):
    from core import (
        QUALITY_STEPS, QUALITY_TURBO, SUBJECT_TYPES, TURBO_STEPS, MorphParams, settings_to_params,
    )

    params = settings_to_params(base_settings) if base_settings else MorphParams()

    changes = {}
    if args.subject_type:
        changes["inflation"], changes["vinyl_strength"] = SUBJECT_TYPES[args.subject_type]
        changes["subject_type"] = args.subject_type
    for arg, field_name in (
        ("puffiness", "inflation"), ("vinyl_strength", "vinyl_strength"), ("gloss", "gloss"),
        ("seams", "seam_prominence"), ("finish", "vinyl_style"), ("tint", "tint_rgb"),
        ("background", "bg_mode"), ("subject", "subject"), ("seed", "seed"),
        ("lora", "lora_path"), ("lora_scale", "lora_scale"), ("sd15_base", "sd15_base"),
        ("lora_trigger", "lora_trigger"),
        ("output_size", "output_size"), ("edge_softness", "edge_softness"),
        ("shape_guide", "shape_guide"), ("valve_style", "valve_style"),
        ("extra_valve", "extra_valve"),
    ):
        value = getattr(args, arg)
        if value is not None:
            changes[field_name] = value
    if args.valve is not None:
        changes["manual_valve"], changes["valve_xy"] = True, args.valve
    if args.valve2 is not None:
        changes["extra_valve"], changes["valve2_xy"] = True, args.valve2
        if args.valve is None:
            # Placing one valve by hand places both: keep the first where it was.
            changes["manual_valve"] = True
            changes["valve_xy"] = params.valve_xy
    if args.quality == QUALITY_TURBO:
        changes["turbo"], changes["steps"] = True, TURBO_STEPS
    elif args.quality:
        changes["turbo"], changes["steps"] = False, QUALITY_STEPS[args.quality]
    if args.steps:
        changes["steps"] = args.steps
    changes["preview"] = args.preview
    return dataclasses.replace(params, **changes)


def variation_seeds(seed: int, count: int) -> List[int]:
    """Seeds for `count` results: consecutive from `seed`, or random when it is -1."""
    import random

    if seed < 0:
        return [random.randint(0, 2**32 - 1) for _ in range(count)]
    return [(seed + k) % 2**32 for k in range(count)]


def collect_photos(path: str) -> List[str]:
    if os.path.isdir(path):
        return sorted(
            os.path.join(path, n) for n in os.listdir(path)
            if n.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(os.path.join(path, n))
        )
    return [path]


def output_path(photo: str, output: Optional[str], many: bool) -> str:
    stem = os.path.splitext(os.path.basename(photo))[0]
    if output and (many or os.path.isdir(output)):
        return os.path.join(output, f"{stem}_pooltoy.png")
    if output:
        return output
    return os.path.join(os.path.dirname(photo) or ".", f"{stem}_pooltoy.png")


class StatusPrinter:
    """Prints morph status lines; the download progress, which comes twice a
    second, rewrites one line instead of filling the terminal."""

    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.rewriting = False

    def __call__(self, message: str):
        if message.startswith("Downloading the AI models"):
            self.out.write(f"\r  {message}\033[K")
            self.rewriting = True
        else:
            if self.rewriting:
                self.out.write("\n")
                self.rewriting = False
            self.out.write(f"  {message}\n")
        self.out.flush()


def save_3d(engine, out: str, args) -> List[str]:
    """Writes the 3D files asked for next to the result PNG `out`; their paths."""
    if not (args.model or args.turntable or args.snapshot):
        return []
    import model3d

    mesh = engine.toy_model(status_cb=lambda m: print(f"  {m}", flush=True))
    stem = os.path.splitext(out)[0]
    saved = []
    if args.model:
        path = f"{stem}_3d.{args.model}"
        model3d.save_model(mesh, path)
        saved.append(path)
    renderer = model3d.TurntableRenderer(mesh) if (args.turntable or args.snapshot) else None
    if args.snapshot:
        path = f"{stem}_3d.png"
        renderer.render(args.angle, size=1024).save(path)
        saved.append(path)
    if args.turntable:
        path = f"{stem}_turntable.{args.turntable}"
        model3d.write_turntable(
            renderer, path, motion=args.motion,
            progress=lambda k, n: print(f"  turntable frame {k}/{n}", end="\r", flush=True))
        print(flush=True)
        saved.append(path)
    return saved


def make_engine(parser: argparse.ArgumentParser, args):
    """The engine for args.device, or a parser error if it can't run morphs."""
    from backend import InflatoEngine, check_device, list_devices

    if args.device not in dict(list_devices()):
        parser.error(f"unknown device {args.device!r}; see --list-devices")
    problem = check_device(args.device)
    if problem:
        parser.error(f"{args.device} can't run morphs with this PyTorch build ({problem}); "
                     "choose another device (see --list-devices)")
    engine = InflatoEngine(device=args.device, low_memory=args.low_memory)
    engine.cutout = args.cutout
    print(f"Device: {engine.device_label()}", flush=True)
    return engine


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        from backend import list_devices

        for key, label in list_devices():
            print(f"{key:10} {label}")
        return 0
    if args.serve:
        # The look options given here (--gloss, --lora, --from-png...) apply to
        # every phone's morph; the phone picks the finish, quality and so on.
        base_settings = read_png_settings(args.from_png) if args.from_png else None
        if args.from_png and base_settings is None:
            parser.error(f"{args.from_png} has no saved Vinyl-Morph settings")
        try:
            base = params_from_args(args, base_settings)
        except (TypeError, ValueError) as exc:
            parser.error(f"bad settings: {exc}")
        engine = make_engine(parser, args)
        import webui

        cert_dir = None
        if args.https:
            cert_dir = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"),
                                    "vinyl-morph")
        try:
            webui.serve(engine, port=args.port, base=base, cert_dir=cert_dir)
        except webui.CertificateError as exc:
            parser.error(str(exc))
        except OSError as exc:
            parser.error(f"can't use port {args.port} ({exc.strerror or exc}); try --port")
        return 0
    if not args.input:
        parser.error("give a photo or a folder (or --serve, or --list-devices)")
    if not os.path.exists(args.input):
        parser.error(f"not found: {args.input}")

    base_settings = None
    if args.from_png:
        base_settings = read_png_settings(args.from_png)
        if base_settings is None:
            parser.error(f"{args.from_png} has no saved Vinyl-Morph settings")

    try:
        params = params_from_args(args, base_settings)
    except (TypeError, ValueError) as exc:
        parser.error(f"bad settings: {exc}")
    photos = collect_photos(args.input)
    if not photos:
        parser.error(f"no PNG, JPG or WEBP photos in {args.input}")
    many = len(photos) > 1
    if many and args.output:
        os.makedirs(args.output, exist_ok=True)

    from PIL import Image

    from backend import MorphCancelled

    engine = make_engine(parser, args)
    status = StatusPrinter()
    failed = 0
    from core import best_index, checks_colours, is_person, studio_images

    for photo in photos:
        start = time.time()
        print(f"{os.path.basename(photo)}:", flush=True)
        try:
            img = Image.open(photo).convert("RGB")
            results, caches = [], []
            for k, seed in enumerate(variation_seeds(params.seed, max(1, args.best_of))):
                if args.best_of > 1:
                    print(f"  result {k + 1}/{args.best_of} (seed {seed})", flush=True)
                run_params = dataclasses.replace(params, seed=seed)
                result = engine.morph(
                    img, run_params,
                    status_cb=status,
                    step_cb=lambda s, n: (args.best_of > 1 and engine.prefetch_scorer(),
                                          print(f"  step {s}/{n}", end="\r", flush=True)),
                )
                results.append((result, run_params))
                caches.append(engine.get_cache())
            if len(results) > 1:
                try:
                    scores = engine.toy_scores([r for r, _ in results], source=img,
                                               keep_hair=is_person(params),
                                               check_colours=checks_colours(params),
                                               studio=studio_images(caches), status_cb=status)
                    best = best_index(scores)
                except Exception as exc:  # picking is a convenience; keep the first
                    print(f"\n  couldn't compare results ({exc})", file=sys.stderr, flush=True)
                    best = 0
                print(f"\n  kept result {best + 1} (seed {results[best][1].seed}), the most toy-like",
                      flush=True)
                result, run_params = results[best]
                engine.set_cache(caches[best])  # the 3D model is of the kept result
        except MorphCancelled:
            return 130
        except Exception as exc:  # keep going with the rest of a folder
            failed += 1
            print(f"\n  failed: {exc}", file=sys.stderr, flush=True)
            continue
        out = output_path(photo, args.output, many)
        save_png_with_settings(result, out, run_params, photo)
        print(f"\n  saved {out}", flush=True)
        try:
            for path in save_3d(engine, out, args):
                print(f"  saved {path}", flush=True)
        except Exception as exc:  # the PNG is saved; report and carry on
            failed += 1
            print(f"  3D export failed: {exc}", file=sys.stderr, flush=True)
        print(f"  done in {time.time() - start:.0f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
