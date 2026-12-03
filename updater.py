"""Checking GitHub for a newer Vinyl-Morph release, and fetching it.

How an update is installed depends on how Vinyl-Morph was installed: an
AppImage can replace itself, a .deb or .rpm is downloaded for the system's
installer (it needs admin rights), and package-manager or git installs get the
command to run. Standard library only, so it is testable without GTK or torch.
"""
import json
import os
import re
import stat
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
        raise UpdateError(f"GitHub answered {exc.code}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise UpdateError("no connection to GitHub") from exc
    except ValueError as exc:
        raise UpdateError("GitHub sent an unreadable answer") from exc
    tag = str(data.get("tag_name", ""))
    if not parse_version(tag):
        raise UpdateError("the latest release has no version number")
    return Release(
        version=".".join(str(p) for p in parse_version(tag)),
        notes=str(data.get("body") or ""),
        page_url=str(data.get("html_url") or ""),
        assets={str(a.get("name")): str(a.get("browser_download_url"))
                for a in data.get("assets", []) if a.get("name") and a.get("browser_download_url")},
    )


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


def asset_for(release: Release, kind: str) -> Optional[Tuple[str, str]]:
    """(file name, URL) of the release file for this kind of install, if it has one."""
    suffix = _ASSET_SUFFIX.get(kind)
    if suffix is None:
        return None
    for name, url in sorted(release.assets.items()):
        if name.endswith(suffix):
            return name, url
    return None


def instructions(kind: str, release: Release, app_dir: str = APP_DIR) -> str:
    """What the user does to update, in a sentence or two."""
    asset = asset_for(release, kind)
    name = asset[0] if asset else "the package"
    if kind == KIND_APPIMAGE:
        return "Vinyl-Morph can download the new AppImage and replace this one; then restart it."
    if kind == KIND_FLATPAK:
        return (f"Download {name}, then install it with:\n"
                f"flatpak install --user {name}")
    if kind == KIND_DEB:
        return (f"Vinyl-Morph can download {name} and open it in your software installer, "
                f"or install it with:\nsudo apt install ./{name}")
    if kind == KIND_RPM:
        return (f"Vinyl-Morph can download {name} and open it in your software installer, "
                f"or install it with:\nsudo dnf install ./{name}")
    if kind == KIND_PACMAN:
        return "Update it with your AUR helper, for example:\nyay -Syu vinyl-morph"
    if kind == KIND_GIT:
        return f"Update the checkout, then run the installer again:\ncd {app_dir} && git pull && ./install.sh"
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
    except (urllib.error.URLError, OSError) as exc:
        raise UpdateError(f"the download failed ({exc})") from exc
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def replace_appimage(new_file: str, appimage: str) -> None:
    """Puts a downloaded AppImage in place of the running one. The running
    copy keeps working until it exits; the next start uses the new one."""
    mode = os.stat(new_file).st_mode
    os.chmod(new_file, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    os.replace(new_file, appimage)
