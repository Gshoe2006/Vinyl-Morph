"""Checking GitHub for a newer Vinyl-Morph release, and fetching it.

How an update is installed depends on how Vinyl-Morph was installed: an
AppImage can replace itself; the Arch package, .deb or .rpm is downloaded,
checked against the SHA-256 GitHub publishes for it, and installed with the
system's package manager through pkexec (which asks for the password); git
installs get the command to run. Standard library only, so it is testable without GTK or torch.
"""
import hashlib
import http.client
import json
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

RELEASES_URL = "https://api.github.com/repos/Gshoe2006/Vinyl-Morph/releases/latest"
CHECK_INTERVAL = 24 * 60 * 60  # automatic checks at most once a day
APP_DIR = os.path.dirname(os.path.abspath(__file__))

# How Vinyl-Morph was installed, as detected by install_kind().
KIND_APPIMAGE = "appimage"
KIND_FLATPAK = "flatpak"
KIND_DEB = "deb"
KIND_RPM = "rpm"
KIND_PACMAN = "pacman"   # the AUR or CachyOS package
KIND_GIT = "git"         # a git checkout run with run.sh / install.sh
KIND_UNKNOWN = "unknown"


class UpdateError(Exception):
    """Checking or downloading failed; the message says why, for the user."""


@dataclass
class Release:
    version: str                      # "0.4.0"
    notes: str                        # the release's description (Markdown)
    page_url: str                     # the release page on GitHub
    assets: Dict[str, str] = field(default_factory=dict)  # file name -> download URL
    digests: Dict[str, str] = field(default_factory=dict)  # file name -> SHA-256 (hex), if GitHub gave one


def parse_version(text: str) -> Tuple[int, ...]:
    """(0, 4, 0) from "v0.4.0" or "0.4.0"; () when it isn't a version."""
    match = re.match(r"\s*v?(\d+(?:\.\d+)*)", text or "")
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


def is_newer(latest: str, current: str) -> bool:
    new, old = parse_version(latest), parse_version(current)
    if not new or not old:
        return False
    width = max(len(new), len(old))  # 0.4 == 0.4.0
    return new + (0,) * (width - len(new)) > old + (0,) * (width - len(old))


def fetch_latest(timeout: float = 10.0, opener: Callable = urllib.request.urlopen) -> Release:
    """The latest published release. Raises UpdateError with a readable reason."""
    request = urllib.request.Request(
        RELEASES_URL,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "Vinyl-Morph update check"},
    )
    try:
        with opener(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            # Also what GitHub answers while the repository is private.
            raise UpdateError("no published release was found") from exc
        if exc.code in (403, 429):
            raise UpdateError("GitHub is limiting requests right now; try again later") from exc
        raise UpdateError(f"GitHub answered with error {exc.code}") from exc
    except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
        raise UpdateError("no connection to GitHub") from exc
    except ValueError as exc:
        raise UpdateError("GitHub sent an unreadable answer") from exc
    return release_from_json(data)


def release_from_json(data) -> Release:
    """A Release from GitHub's JSON (or the copy saved in settings)."""
    if not isinstance(data, dict):
        raise UpdateError("GitHub sent an unreadable answer")
    tag = str(data.get("tag_name") or data.get("version") or "")
    if not parse_version(tag):
        raise UpdateError("the latest release has no version number")
    assets, digests = {}, {}
    raw_assets = data.get("assets", [])
    saved_digests = data.get("digests") if isinstance(data.get("digests"), dict) else {}
    if isinstance(raw_assets, dict):  # the saved copy
        raw_assets = [{"name": k, "browser_download_url": v, "digest": saved_digests.get(k)}
                      for k, v in raw_assets.items()]
    for asset in raw_assets if isinstance(raw_assets, list) else []:
        if isinstance(asset, dict) and asset.get("name") and asset.get("browser_download_url"):
            url = str(asset["browser_download_url"])
            if url.startswith("https://"):
                name = os.path.basename(str(asset["name"]))
                assets[name] = url
                digest = str(asset.get("digest") or "")
                digest = digest[len("sha256:"):] if digest.startswith("sha256:") else digest
                if re.fullmatch(r"[0-9a-f]{64}", digest):
                    digests[name] = digest
    page = str(data.get("html_url") or data.get("page_url") or "")
    return Release(
        version=".".join(str(p) for p in parse_version(tag)),
        notes=str(data.get("body") or data.get("notes") or ""),
        page_url=page if page.startswith("https://") else "",
        assets=assets,
        digests=digests,
    )


def release_to_json(release: Release) -> dict:
    """What is saved in settings, so the banner can come back after a restart."""
    return {"version": release.version, "notes": release.notes,
            "page_url": release.page_url, "assets": dict(release.assets),
            "digests": dict(release.digests)}


def plain_notes(markdown: str, limit: int = 900) -> str:
    """Release notes for a dialog: Markdown headings, emphasis, links and
    bullets as plain text, cut at a line break near `limit` characters."""
    lines = []
    for line in (markdown or "").replace("\r", "").splitlines():
        line = re.sub(r"^\s*#+\s*", "", line)                    # ## Heading
        line = re.sub(r"^(\s*)[-*]\s+", r"\1• ", line)            # - bullet
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)     # [text](url)
        line = re.sub(r"(\*\*|__|`)", "", line)                    # **bold**, `code`
        lines.append(line.rstrip())
    text = "\n".join(lines).strip()
    if len(text) > limit:
        text = text[:limit].rsplit("\n", 1)[0] + "\n…"
    return text


def install_kind(environ=None, app_dir: str = APP_DIR,
                 exists: Callable[[str], bool] = os.path.exists) -> str:
    """How this copy of Vinyl-Morph was installed."""
    env = os.environ if environ is None else environ
    if env.get("FLATPAK_ID") or exists("/.flatpak-info"):
        return KIND_FLATPAK
    if env.get("APPIMAGE"):
        return KIND_APPIMAGE
    if exists(os.path.join(app_dir, ".git")):
        return KIND_GIT
    if app_dir.startswith("/usr/"):
        if exists("/usr/bin/pacman"):
            return KIND_PACMAN
        if exists("/usr/bin/dpkg"):
            return KIND_DEB
        if exists("/usr/bin/rpm"):
            return KIND_RPM
    return KIND_UNKNOWN


_ASSET_SUFFIX = {
    KIND_APPIMAGE: ".AppImage",
    KIND_FLATPAK: ".flatpak",
    KIND_DEB: ".deb",
    KIND_RPM: ".rpm",
}


def asset_for(release: Release, kind: str, machine: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """(file name, URL) of the release file for this kind of install, if it has
    one; for files built per architecture, this machine's."""
    suffix = _ASSET_SUFFIX.get(kind)
    if suffix is None:
        return None
    machine = machine or platform.machine()
    matches = sorted((n, u) for n, u in release.assets.items() if n.endswith(suffix))
    for name, url in matches:  # this architecture's build first
        if machine in name:
            return name, url
    arch_tagged = ("x86_64", "aarch64", "arm64", "i686")
    for name, url in matches:  # then one built for any architecture (noarch, _all)
        if not any(tag in name for tag in arch_tagged):
            return name, url
    return None


def download_folder() -> str:
    """Where .deb and .rpm updates are saved: the XDG Downloads folder."""
    try:
        with open(os.path.expanduser("~/.config/user-dirs.dirs"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("XDG_DOWNLOAD_DIR="):
                    path = line.split("=", 1)[1].strip().strip('"').replace("$HOME", os.path.expanduser("~"))
                    if os.path.isdir(path):
                        return path
    except OSError:
        pass
    path = os.path.expanduser("~/Downloads")
    return path if os.path.isdir(path) else os.path.expanduser("~")


def instructions(kind: str, release: Release, app_dir: str = APP_DIR,
                 folder: Optional[str] = None) -> str:
    """What the user does to update, in a sentence or two."""
    asset = asset_for(release, kind)
    if kind in _ASSET_SUFFIX and asset is None:
        return "This release has no file for your kind of install. See the release page."
    if kind == KIND_APPIMAGE:
        return "Vinyl-Morph can download the new AppImage and replace this one; then restart it."
    name = asset[0] if asset else ""
    path = shlex.quote(os.path.join(folder or download_folder(), name)) if name else ""
    if kind == KIND_FLATPAK:
        return (f"Download {name} (it opens in your browser), then install it with:\n"
                f"flatpak install --user {path}")
    if kind == KIND_DEB:
        return (f"Vinyl-Morph can download {name} and open it in your software installer, "
                f"or install it with:\nsudo apt install {path}")
    if kind == KIND_RPM:
        return (f"Vinyl-Morph can download {name} and open it in your software installer, "
                f"or install it with:\nsudo dnf install {path}")
    if kind == KIND_PACMAN:
        text = ("Update it with your package manager or AUR helper, for example:\n"
                "paru -Syu  or  yay -Syu")
        package = sorted(n for n in release.assets if n.endswith(".pkg.tar.zst"))
        if package:  # the Arch package attached to the release, from 0.4.3 on
            where = shlex.quote(os.path.join(folder or download_folder(), package[0]))
            text += (f"\nOr download {package[0]} from the release page and install it with:\n"
                     f"sudo pacman -U {where}")
        return text
    if kind == KIND_GIT:
        return ("Update the checkout, then run the installer again:\n"
                f"cd {shlex.quote(app_dir)} && git pull && ./install.sh")
    return "Download the new version from the release page."


def download(url: str, dest: str, progress: Optional[Callable[[int, int], None]] = None,
             opener: Callable = urllib.request.urlopen, timeout: float = 30.0) -> str:
    """Downloads url to dest (through dest + ".part", so a failed download
    never leaves a half-written file under the real name). Returns dest."""
    partial = dest + ".part"
    try:
        with opener(urllib.request.Request(url, headers={"User-Agent": "Vinyl-Morph updater"}),
                    timeout=timeout) as response, open(partial, "wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        if total and done != total:
            raise UpdateError("the download was cut off")
        os.replace(partial, dest)
        return dest
    except UpdateError:
        raise
    except OSError as exc:
        if isinstance(exc, urllib.error.URLError) or getattr(exc, "errno", None) is None:
            raise UpdateError("no connection to GitHub") from exc
        raise UpdateError(exc.strerror.lower() if exc.strerror else "the file couldn't be saved") from exc
    except (http.client.HTTPException, ValueError) as exc:
        raise UpdateError("the download was cut off") from exc
    finally:
        if os.path.exists(partial):
            os.remove(partial)


MIN_APPIMAGE_SIZE = 1 << 20  # Vinyl-Morph's AppImage is ~60 MB; an error page is not


def is_appimage(path: str) -> bool:
    """A real type-2 AppImage: an ELF file with "AI\\x02" at byte 8, of a
    plausible size. Catches HTML error pages and truncated downloads."""
    try:
        if os.path.getsize(path) < MIN_APPIMAGE_SIZE:
            return False
        with open(path, "rb") as f:
            head = f.read(11)
    except OSError:
        return False
    return head[:4] == b"\x7fELF" and head[8:11] == b"AI\x02"


def replace_appimage(new_file: str, appimage: str) -> None:
    """Puts a downloaded AppImage in place of the running one, if it is a real
    AppImage; the downloaded file is removed either way. The running copy keeps
    working until it exits; the next start uses the new one."""
    try:
        if not is_appimage(new_file):
            raise UpdateError("the downloaded file isn't a valid AppImage")
        mode = os.stat(new_file).st_mode
        os.chmod(new_file, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        os.replace(new_file, appimage)
    except OSError as exc:
        raise UpdateError(f"the new AppImage couldn't be put in place ({exc.strerror or exc})") from exc
    finally:
        if os.path.exists(new_file):
            os.remove(new_file)


# The package each package manager installs, and how (as root, through pkexec).
_PACKAGE_SUFFIX = {KIND_PACMAN: ".pkg.tar.zst", KIND_DEB: ".deb", KIND_RPM: ".rpm"}


def package_asset(release: Release, kind: str) -> Optional[Tuple[str, str]]:
    """(file name, URL) of the package a package-manager install updates with."""
    if kind == KIND_PACMAN:
        names = sorted(n for n in release.assets if n.endswith(_PACKAGE_SUFFIX[kind]))
        return (names[0], release.assets[names[0]]) if names else None
    return asset_for(release, kind) if kind in _PACKAGE_SUFFIX else None


def install_command(kind: str, path: str, which: Optional[Callable[[str], Optional[str]]] = None,
                    exists: Optional[Callable[[str], bool]] = None) -> Optional[list]:
    """The command that installs the downloaded package, or None if this
    system can't do it from the app (no pkexec, or no known installer)."""
    which = which or shutil.which  # looked up now, so tests can patch it
    exists = exists or os.path.exists
    if kind not in _PACKAGE_SUFFIX or not which("pkexec"):
        return None
    path = os.path.abspath(path)
    if kind == KIND_PACMAN:
        return ["pkexec", "pacman", "-U", "--noconfirm", path]
    if kind == KIND_DEB:
        return ["pkexec", "apt-get", "install", "-y", path]
    if exists("/usr/bin/dnf"):
        return ["pkexec", "dnf", "install", "-y", path]
    if exists("/usr/bin/zypper"):
        return ["pkexec", "zypper", "--non-interactive", "install", "--allow-unsigned-rpm", path]
    return None


def can_install(kind: str, release: Release) -> bool:
    """The app can download this release's package and install it itself."""
    asset = package_asset(release, kind)
    return asset is not None and install_command(kind, asset[0]) is not None


def verify_digest(path: str, expected: Optional[str]) -> None:
    """Raises UpdateError unless the file's SHA-256 is the one GitHub published.
    A release without digests can't be checked, so it isn't installed as root."""
    if not expected:
        raise UpdateError("GitHub gave no checksum for the file, so it wasn't installed")
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected.lower():
        raise UpdateError("the downloaded file doesn't match its checksum")


def install_package(command: list, run: Callable = subprocess.run) -> None:
    """Runs the install command; pkexec shows the password prompt. Raises
    UpdateError with a readable reason if it doesn't install."""
    try:
        result = run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except OSError as exc:
        raise UpdateError(f"the installer couldn't start ({exc.strerror or exc})") from exc
    if result.returncode == 0:
        return
    if result.returncode in (126, 127) and command[0] == "pkexec":
        raise UpdateError("the password prompt was cancelled")
    last = [line for line in (result.stdout or "").splitlines() if line.strip()]
    raise UpdateError("the package manager couldn't install it" + (f": {last[-1].strip()}" if last else ""))
