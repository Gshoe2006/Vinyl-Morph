"""Release bookkeeping that needs no GPU libraries."""
import os
import re

import core

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", core.__version__)


def test_changelog_starts_with_this_version():
    versions = re.findall(r"^## \[([^\]]+)\]", read("CHANGELOG.md"), re.MULTILINE)
    released = [v for v in versions if v != "Unreleased"]
    assert released and released[0] == core.__version__


def test_license_is_gpl3_everywhere():
    assert "GNU GENERAL PUBLIC LICENSE" in read("LICENSE") and "Version 3" in read("LICENSE")
    pkgbuild = read("packaging", "cachyos", "PKGBUILD")
    assert "license=('GPL-3.0-or-later')" in pkgbuild
    assert "usr/share/licenses" in pkgbuild  # the license file is installed
