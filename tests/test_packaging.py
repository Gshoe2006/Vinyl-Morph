"""Packaging stays in step with the app. Pure Python; runs in CI."""
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import pytest

import core

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_ID = "io.github.gshoe2006.VinylMorph"


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("script", [
    "packaging/common/vinyl-morph", "packaging/build-packages.sh",
    "packaging/appimage/build-appimage.sh", "packaging/appimage/AppRun",
    "packaging/appimage/vinyl-morph-python", "packaging/flatpak/vinyl-morph-flatpak",
])
def test_packaging_scripts_parse(script):
    path = os.path.join(ROOT, script)
    if not os.path.exists(path):
        pytest.skip(f"{script} not present")
    subprocess.run(["bash", "-n", path], check=True)


def test_aur_package_is_the_current_release():
    pkgbuild = read("packaging", "aur", "vinyl-morph", "PKGBUILD")
    srcinfo = read("packaging", "aur", "vinyl-morph", ".SRCINFO")
    assert re.search(rf"^pkgver={re.escape(core.__version__)}$", pkgbuild, re.M)
    assert f"pkgver = {core.__version__}" in srcinfo
    assert f"#tag=v{core.__version__}" in srcinfo  # .SRCINFO regenerated after the bump


def test_appstream_lists_this_release_first():
    root = ET.fromstring(read("packaging", "common", f"{APP_ID}.metainfo.xml"))
    assert root.findtext("id") == APP_ID
    assert root.findtext("project_license") == "GPL-3.0-or-later"
    first = root.find("releases/release")
    assert first is not None and first.get("version") == core.__version__


def test_launcher_runs_the_installed_app_and_cli():
    launcher = read("packaging", "common", "vinyl-morph")
    assert '"$APP_DIR/app.py"' in launcher and '"$APP_DIR/cli.py"' in launcher
    # The same GPU detection as install.sh: whole-word AMD match, NVIDIA first.
    assert r"'\b(amd|ati|radeon)\b'" in launcher


def test_packages_ship_every_module():
    script = read("packaging", "build-packages.sh")
    for module in ("app.py", "backend.py", "core.py", "upscale.py", "cli.py", "updater.py", "webui.py",
                   "requirements.txt"):
        assert module in script
    # Every package lists the modules itself.
    for path in (("packaging", "flatpak", "io.github.gshoe2006.VinylMorph.yml"),
                 ("packaging", "appimage", "build-appimage.sh"),
                 ("packaging", "cachyos", "PKGBUILD"),
                 ("packaging", "aur", "vinyl-morph", "PKGBUILD")):
        assert "webui.py" in read(*path), path


def test_appimage_keeps_its_libraries_away_from_host_tools():
    # LD_LIBRARY_PATH in AppRun made the host's bash load the bundle's readline.
    apprun = read("packaging", "appimage", "AppRun")
    assert "LD_LIBRARY_PATH" not in apprun.split("# AppImage entry point")[1].split("HERE=")[1]
    assert "LD_LIBRARY_PATH" in read("packaging", "appimage", "vinyl-morph-python")


def test_rpm_requires_what_fedora_needs():
    # Without gobject-introspection GTK can't import (no cairo typelib); onnxruntime and
    # scikit-image have no PyPI wheels for Fedora 45's Python 3.15.
    spec = read("packaging", "build-packages.sh")
    for dep in ("gobject-introspection", "python3-onnxruntime", "python3-scikit-image"):
        assert re.search(rf"^Requires:.*\b{re.escape(dep)}\b", spec, re.M), dep


def test_the_flatpak_job_cannot_hang_a_release():
    workflow = read(".github", "workflows", "packages.yml")
    flatpak_job = workflow.split("  flatpak:", 1)[1].split("\n  release:", 1)[0]
    assert "timeout-minutes:" in flatpak_job and "timeout 600 flatpak install" in flatpak_job


def test_per_chip_apks_sort_after_the_one_for_any_phone():
    # GitHub lists a release's files by name, and the Android app before 0.7.7
    # updates to the first APK listed, so that has to be the one for any phone.
    workflow = read(".github", "workflows", "packages.yml")
    assert '"../dist/Vinyl-Morph-$VERSION$SUFFIX.apk"' in workflow
    assert '"../dist/Vinyl-Morph-$VERSION.$abi$SUFFIX.apk"' in workflow
    names = ["Vinyl-Morph-0.7.8.apk"] + [f"Vinyl-Morph-0.7.8.{abi}.apk"
                                          for abi in ("arm64-v8a", "armeabi-v7a", "x86_64")]
    assert min(names, key=str.lower) == "Vinyl-Morph-0.7.8.apk"


def test_every_module_the_app_imports_is_packaged():
    # A module missing from a package makes the installed app fail to start.
    import ast
    import os as _os
    root = _os.path.join(_os.path.dirname(__file__), "..")
    local = {f[:-3] for f in _os.listdir(root) if f.endswith(".py")}
    needed = set()
    for entry in ("app.py", "cli.py", "webui.py", "backend.py", "core.py"):
        tree = ast.parse(read(entry))
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            needed.update(n.split(".")[0] for n in names if n.split(".")[0] in local)
    assert "results_store" in needed and "webui" in needed
    for path in (("packaging", "build-packages.sh"),
                 ("packaging", "flatpak", "io.github.gshoe2006.VinylMorph.yml"),
                 ("packaging", "appimage", "build-appimage.sh"),
                 ("packaging", "cachyos", "PKGBUILD"),
                 ("packaging", "aur", "vinyl-morph", "PKGBUILD")):
        listed = read(*path)
        missing = sorted(m for m in needed if f"{m}.py" not in listed)
        assert not missing, (path, missing)


def test_rembg_is_installed_with_its_requirements():
    # Newer rembg needs fastjsonschema; --no-deps left it out and setup failed.
    launcher = read("packaging", "cachyos", "vinyl-morph.sh")
    assert "--no-deps" not in launcher and '-r "$REQ"' in launcher
    assert "rembg" in read("packaging", "cachyos", "requirements-pip.txt").splitlines()


def test_requirements_name_scikit_image():
    # backend.py imports it, and rembg no longer brings it.
    assert "scikit-image" in read("requirements.txt").splitlines()
