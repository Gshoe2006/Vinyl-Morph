"""Update checks: versions, install kinds, release parsing and downloads. Pure
Python with fake network responses; runs in CI."""
import io
import json
import os
import urllib.error

import pytest

import updater
from updater import Release


def test_versions_compare_numerically():
    assert updater.parse_version("v0.10.0") == (0, 10, 0)
    assert updater.is_newer("v0.10.0", "0.9.9")
    assert updater.is_newer("1.0", "0.9.9")
    assert not updater.is_newer("0.3", "0.3.0")
    assert not updater.is_newer("0.2.9", "0.3.0")
    assert not updater.is_newer("nightly", "0.3.0")


@pytest.mark.parametrize("env,app_dir,present,expected", [
    ({"FLATPAK_ID": "io.github.gshoe2006.VinylMorph"}, "/app/share/vinyl-morph", set(), "flatpak"),
    ({"APPIMAGE": "/home/u/Vinyl-Morph.AppImage"}, "/tmp/.mount_x/usr/share/vinyl-morph", set(), "appimage"),
    ({}, "/home/u/Vinyl-Morph", {"/home/u/Vinyl-Morph/.git"}, "git"),
    ({}, "/usr/share/vinyl-morph", {"/usr/bin/pacman"}, "pacman"),
    ({}, "/usr/share/vinyl-morph", {"/usr/bin/dpkg"}, "deb"),
    ({}, "/usr/share/vinyl-morph", {"/usr/bin/rpm"}, "rpm"),
    ({}, "/opt/somewhere", set(), "unknown"),
])
def test_install_kind(env, app_dir, present, expected):
    assert updater.install_kind(env, app_dir, exists=lambda p: p in present) == expected


RELEASE_JSON = {
    "tag_name": "v0.4.0",
    "body": "## Highlights\n- Faster",
    "html_url": "https://github.com/Gshoe2006/Vinyl-Morph/releases/tag/v0.4.0",
    "assets": [
        {"name": "vinyl-morph_0.4.0_all.deb", "browser_download_url": "https://x/deb"},
        {"name": "vinyl-morph-0.4.0-1.noarch.rpm", "browser_download_url": "https://x/rpm"},
        {"name": "Vinyl-Morph-0.4.0-x86_64.AppImage", "browser_download_url": "https://x/appimage"},
        {"name": "Vinyl-Morph-0.4.0-x86_64.flatpak", "browser_download_url": "https://x/flatpak"},
    ],
}


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, length=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_fetch_latest_reads_the_release():
    release = updater.fetch_latest(opener=lambda req, timeout: FakeResponse(json.dumps(RELEASE_JSON).encode()))
    assert release.version == "0.4.0" and "Faster" in release.notes
    assert updater.asset_for(release, "appimage") == ("Vinyl-Morph-0.4.0-x86_64.AppImage", "https://x/appimage")
    assert updater.asset_for(release, "deb")[0].endswith(".deb")
    assert updater.asset_for(release, "pacman") is None


def test_fetch_latest_explains_failures():
    def not_found(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    def offline(req, timeout):
        raise urllib.error.URLError("no route")

    with pytest.raises(updater.UpdateError, match="no published release"):
        updater.fetch_latest(opener=not_found)  # also what a private repository answers
    with pytest.raises(updater.UpdateError, match="no connection"):
        updater.fetch_latest(opener=offline)


@pytest.mark.parametrize("kind,needle", [
    ("appimage", "replace this one"), ("flatpak", "flatpak install --user Vinyl-Morph-0.4.0"),
    ("deb", "sudo apt install ./vinyl-morph_0.4.0_all.deb"), ("rpm", "sudo dnf install"),
    ("pacman", "yay -Syu vinyl-morph"), ("git", "git pull"), ("unknown", "release page"),
])
def test_instructions_fit_the_install(kind, needle):
    release = updater.fetch_latest(opener=lambda req, timeout: FakeResponse(json.dumps(RELEASE_JSON).encode()))
    assert needle in updater.instructions(kind, release, app_dir="/home/u/Vinyl-Morph")


def test_download_and_replace_an_appimage(tmp_path):
    current = tmp_path / "Vinyl-Morph.AppImage"
    current.write_bytes(b"old")
    new = str(current) + ".new"
    seen = []
    updater.download("https://x/appimage", new, progress=lambda d, t: seen.append((d, t)),
                     opener=lambda req, timeout: FakeResponse(b"new version"))
    assert seen[-1] == (11, 11)
    updater.replace_appimage(new, str(current))
    assert current.read_bytes() == b"new version"
    assert os.access(current, os.X_OK) and not os.path.exists(new)


def test_a_cut_off_download_leaves_nothing_behind(tmp_path):
    dest = tmp_path / "pkg.deb"
    with pytest.raises(updater.UpdateError, match="cut off"):
        updater.download("https://x/deb", str(dest),
                         opener=lambda req, timeout: FakeResponse(b"half", length=100))
    assert list(tmp_path.iterdir()) == []


def test_release_notes_become_plain_text():
    md = "## Highlights\n- **Faster drafts:** see [the docs](https://x)\n- `--turbo` flag\n\nSee CHANGELOG."
    assert updater.plain_notes(md) == (
        "Highlights\n• Faster drafts: see the docs\n• --turbo flag\n\nSee CHANGELOG."
    )
    long = "\n".join(f"- line {i}" for i in range(200))
    cut = updater.plain_notes(long, limit=100)
    assert len(cut) <= 102 and cut.endswith("…")
