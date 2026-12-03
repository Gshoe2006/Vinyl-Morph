"""Project-level checks that need no GPU libraries."""
import os
import py_compile
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES = ["app.py", "backend.py", "core.py", "upscale.py", "cli.py", "updater.py"]
SCRIPTS = ["install.sh", "install-cachyos.sh", "push_to_github.sh",
           "packaging/cachyos/vinyl-morph.sh"]


@pytest.mark.parametrize("module", MODULES)
def test_modules_compile(module, tmp_path):
    py_compile.compile(os.path.join(ROOT, module), cfile=str(tmp_path / "out.pyc"), doraise=True)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("script", SCRIPTS)
def test_shell_scripts_parse(script):
    subprocess.run(["bash", "-n", os.path.join(ROOT, script)], check=True)


def test_pkgbuild_installs_every_module():
    with open(os.path.join(ROOT, "packaging", "cachyos", "PKGBUILD"), encoding="utf-8") as f:
        pkgbuild = f.read()
    for module in MODULES:
        assert module in pkgbuild, f"PKGBUILD does not install {module}"


def test_core_imports_no_gpu_libraries():
    """core.py must stay importable without torch/diffusers (CI relies on it)."""
    code = ("import sys; sys.path.insert(0, %r); import core; "
            "bad = [m for m in ('torch', 'diffusers', 'transformers') if m in sys.modules]; "
            "assert not bad, bad") % ROOT
    subprocess.run([shutil.which("python3") or "python3", "-I", "-c", code], check=True)
