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
    ("appimage", "replace this one"),
    ("flatpak", "flatpak install --user '/home/u/My Downloads/Vinyl-Morph-0.4.0-x86_64.flatpak'"),
    ("deb", "sudo apt install '/home/u/My Downloads/vinyl-morph_0.4.0_all.deb'"),
    ("rpm", "sudo dnf install '/home/u/My Downloads/vinyl-morph-0.4.0-1.noarch.rpm'"),
    ("pacman", "yay -Syu"), ("git", "cd '/home/u/Vinyl Morph' && git pull"), ("unknown", "release page"),
])
def test_instructions_fit_the_install(kind, needle):
    release = updater.fetch_latest(opener=lambda req, timeout: FakeResponse(json.dumps(RELEASE_JSON).encode()))
    text = updater.instructions(kind, release, app_dir="/home/u/Vinyl Morph", folder="/home/u/My Downloads")
    assert needle in text  # full, quoted paths: they work from any folder


def test_a_release_without_a_matching_file_says_so():
    release = Release(version="0.4.0", notes="", page_url="", assets={})
    assert "no file for your kind of install" in updater.instructions("appimage", release)
    assert "no file" in updater.instructions("deb", release)


def test_the_architecture_matches():
    release = Release(version="1", notes="", page_url="", assets={
        "Vinyl-Morph-1-aarch64.AppImage": "https://x/arm", "Vinyl-Morph-1-x86_64.AppImage": "https://x/x86",
        "vinyl-morph_1_all.deb": "https://x/deb"})
    assert updater.asset_for(release, "appimage", machine="x86_64")[1] == "https://x/x86"
    assert updater.asset_for(release, "appimage", machine="aarch64")[1] == "https://x/arm"
    assert updater.asset_for(release, "appimage", machine="riscv64") is None
    assert updater.asset_for(release, "deb", machine="aarch64")[1] == "https://x/deb"


def test_odd_answers_become_readable_errors():
    for body in (b"[]", b'"text"', b'{"tag_name": "v1", "assets": ["bad"]}'):
        try:
            release = updater.fetch_latest(opener=lambda req, timeout, b=body: FakeResponse(b))
        except updater.UpdateError:
            continue
        assert release.assets == {}  # a bad asset entry is skipped, not a crash
    def limited(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 403, "rate limited", {}, None)
    with pytest.raises(updater.UpdateError, match="limiting requests"):
        updater.fetch_latest(opener=limited)


def test_a_found_release_survives_a_restart():
    release = updater.fetch_latest(opener=lambda req, timeout: FakeResponse(json.dumps(RELEASE_JSON).encode()))
    again = updater.release_from_json(json.loads(json.dumps(updater.release_to_json(release))))
    assert again == release


FAKE_APPIMAGE = b"\x7fELF\x02\x01\x01\x00AI\x02" + b"\x00" * (2 << 20)


def test_download_and_replace_an_appimage(tmp_path):
    current = tmp_path / "Vinyl-Morph.AppImage"
    current.write_bytes(b"old")
    new = str(current) + ".new"
    seen = []
    updater.download("https://x/appimage", new, progress=lambda d, t: seen.append((d, t)),
                     opener=lambda req, timeout: FakeResponse(FAKE_APPIMAGE))
    assert seen[-1] == (len(FAKE_APPIMAGE), len(FAKE_APPIMAGE))
    updater.replace_appimage(new, str(current))
    assert current.read_bytes() == FAKE_APPIMAGE
    assert os.access(current, os.X_OK) and not os.path.exists(new)


def test_an_error_page_never_replaces_the_appimage(tmp_path):
    current = tmp_path / "Vinyl-Morph.AppImage"
    current.write_bytes(b"old")
    new = tmp_path / "Vinyl-Morph.AppImage.new"
    new.write_bytes(b"<html>Sign in to the Wi-Fi</html>" * 50000)  # big, but not an AppImage
    with pytest.raises(updater.UpdateError, match="isn't a valid AppImage"):
        updater.replace_appimage(str(new), str(current))
    assert current.read_bytes() == b"old" and not new.exists()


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


def test_pacman_installs_are_offered_the_arch_package_when_there_is_one():
    without = Release(version="0.4.3", notes="", page_url="", assets={})
    assert "pacman -U" not in updater.instructions("pacman", without, folder="/d")
    release = Release(version="0.4.3", notes="", page_url="", assets={
        "vinyl-morph-0.4.3-1-any.pkg.tar.zst": "https://x/arch",
        "vinyl-morph_0.4.3_all.deb": "https://x/deb"})
    text = updater.instructions("pacman", release, folder="/home/u/My Downloads")
    assert "yay -Syu" in text
    assert "sudo pacman -U '/home/u/My Downloads/vinyl-morph-0.4.3-1-any.pkg.tar.zst'" in text


def test_github_digests_are_read_and_saved():
    data = {"tag_name": "v1.2.0", "assets": [
        {"name": "a.deb", "browser_download_url": "https://x/a.deb", "digest": "sha256:" + "ab" * 32},
        {"name": "b.rpm", "browser_download_url": "https://x/b.rpm", "digest": "md5:zzz"},
        {"name": "c.rpm", "browser_download_url": "https://x/c.rpm"}]}
    release = updater.release_from_json(data)
    assert release.digests == {"a.deb": "ab" * 32}
    again = updater.release_from_json(updater.release_to_json(release))
    assert again.digests == release.digests and again.assets == release.assets


def test_install_commands_need_pkexec_and_a_known_installer():
    def which(name):
        return "/usr/bin/" + name

    assert updater.install_command(updater.KIND_PACMAN, "/c/p.pkg.tar.zst", which) == [
        "pkexec", "pacman", "-U", "--noconfirm", "/c/p.pkg.tar.zst"]
    assert updater.install_command(updater.KIND_DEB, "/c/p.deb", which) == [
        "pkexec", "apt-get", "install", "-y", "/c/p.deb"]
    assert updater.install_command(updater.KIND_RPM, "/c/p.rpm", which,
                                   exists=lambda p: p == "/usr/bin/dnf")[:3] == ["pkexec", "dnf", "install"]
    assert updater.install_command(updater.KIND_RPM, "/c/p.rpm", which, exists=lambda p: False) is None
    assert updater.install_command(updater.KIND_PACMAN, "/c/p", lambda name: None) is None
    for kind in (updater.KIND_APPIMAGE, updater.KIND_FLATPAK, updater.KIND_GIT):
        assert updater.install_command(kind, "/c/p", which) is None


def test_the_checksum_must_match(tmp_path):
    import hashlib
    f = tmp_path / "p"
    f.write_bytes(b"package")
    updater.verify_digest(str(f), hashlib.sha256(b"package").hexdigest())
    with pytest.raises(updater.UpdateError, match="match"):
        updater.verify_digest(str(f), "0" * 64)
    with pytest.raises(updater.UpdateError, match="no checksum"):
        updater.verify_digest(str(f), None)


def test_install_failures_are_explained():
    class Done:
        def __init__(self, code, out=""):
            self.returncode, self.stdout = code, out

    updater.install_package(["pkexec", "pacman"], run=lambda *a, **k: Done(0))
    with pytest.raises(updater.UpdateError, match="cancelled"):
        updater.install_package(["pkexec", "pacman"], run=lambda *a, **k: Done(126))
    with pytest.raises(updater.UpdateError, match="conflicting files"):
        updater.install_package(["pkexec", "pacman"],
                                run=lambda *a, **k: Done(1, "checking...\nerror: conflicting files\n"))
