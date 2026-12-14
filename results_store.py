"""Finished results kept on disk, so the desktop app's History and the phone
page's Earlier results are still there after Vinyl-Morph restarts.

Each result is a few files sharing a stem ("<milliseconds>-<random>"): the
PNG, any extra files (the photo it was made from, a thumbnail), and a JSON file
of what it was made with, written last, so a result counts only once complete.
Only the newest `keep` are kept. The morph's working layers aren't kept (they
are large), so a restored result can be shown and saved, but changing its
background or making it 3D needs morphing it again.
"""

import json
import os
import secrets
import threading
import time
from typing import Dict, List, Optional


def data_dir() -> str:
    """~/.local/share/vinyl-morph (or under $XDG_DATA_HOME)."""
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "vinyl-morph")


def _write(path: str, data: bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


class ResultStore:
    def __init__(self, directory: str, keep: int):
        self.directory = directory
        self.keep = keep
        self.lock = threading.Lock()

    def add(self, png: bytes, meta: dict, extra: Optional[Dict[str, bytes]] = None) -> Optional[str]:
        """Keeps a result; returns its stem, or None if it couldn't be written
        (a full disk mustn't stop a morph)."""
        with self.lock:
            # Named by when it was kept, always after the newest so far (two in
            # the same millisecond still sort in the order they came)
            newest = self._stems()[-1:] or ["0"]
            when = max(int(time.time() * 1000), int(newest[0].split("-")[0] or 0) + 1)
            stem = f"{when:013d}-{secrets.token_hex(3)}"
            try:
                os.makedirs(self.directory, exist_ok=True)
                _write(os.path.join(self.directory, stem + ".png"), png)
                for suffix, data in (extra or {}).items():
                    _write(os.path.join(self.directory, stem + suffix), data)
                _write(os.path.join(self.directory, stem + ".json"),
                       json.dumps(meta).encode("utf-8"))
            except OSError:
                self._remove(stem)
                return None
            self._trim()
        return stem

    def entries(self) -> List[dict]:
        """The kept results, oldest first: {"stem", "meta", "png" (a path),
        "files" ({suffix: path})}. Broken ones are skipped."""
        with self.lock:
            out = []
            for stem in self._stems():
                try:
                    with open(os.path.join(self.directory, stem + ".json"), encoding="utf-8") as f:
                        meta = json.load(f)
                except (OSError, ValueError):
                    continue
                png = os.path.join(self.directory, stem + ".png")
                if not isinstance(meta, dict) or not os.path.isfile(png):
                    continue
                files = {}
                for name in os.listdir(self.directory):
                    if name.startswith(stem) and name not in (stem + ".png", stem + ".json") \
                            and not name.endswith(".tmp"):
                        files[name[len(stem):]] = os.path.join(self.directory, name)
                out.append({"stem": stem, "meta": meta, "png": png, "files": files})
            return out

    def _stems(self) -> List[str]:
        try:
            names = os.listdir(self.directory)
        except OSError:
            return []
        return sorted(n[:-5] for n in names if n.endswith(".json"))

    def _remove(self, stem: str):
        try:
            for name in os.listdir(self.directory):
                if name.startswith(stem):
                    os.remove(os.path.join(self.directory, name))
        except OSError:
            pass

    def _trim(self):
        stems = self._stems()
        for stem in stems[:max(0, len(stems) - self.keep)]:
            self._remove(stem)
