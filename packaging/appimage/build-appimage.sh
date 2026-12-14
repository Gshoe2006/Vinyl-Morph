#!/usr/bin/env bash
# Builds dist/Vinyl-Morph-<version>-x86_64.AppImage on Ubuntu 24.04 (or in CI).
#
# The AppImage bundles Python 3.12, PyGObject, GTK4 and libadwaita from
# Ubuntu 24.04's packages, so it runs on distributions without them. What
# every desktop has and must come from the host stays out: glibc, the display
# server libraries and the GPU drivers (Mesa, libGL/EGL, libdrm, Vulkan).
# PyTorch and the other machine-learning packages are installed per user on
# first run by the shared launcher (into a plain folder, not a venv, because
# the AppImage's Python moves to a new mount point every run).
#
# Needs: apt-get, dpkg-deb, glib-compile-schemas, and network access for the
# Ubuntu packages and appimagetool.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APP_ID=io.github.gshoe2006.VinylMorph
VERSION="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$ROOT/core.py")"
WORK="${WORK:-$(mktemp -d)}"
APPDIR="$WORK/AppDir"
DIST="$ROOT/dist"
APPIMAGETOOL_URL="${APPIMAGETOOL_URL:-https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage}"

ROOTS=(python3.12 python3-gi python3-gi-cairo python3-cairo gir1.2-gtk-4.0 gir1.2-adw-1
       libgtk-4-1 libadwaita-1-0 librsvg2-common gsettings-desktop-schemas
       libgdk-pixbuf2.0-bin python3-pip python3-setuptools)

# Host-provided: the base system, display server and GPU stack. Matching names
# are not bundled. (Patterns follow the AppImage project's excludelist.)
EXCLUDE='^(libc6|libc-bin|libgcc-s1|libstdc\+\+6|libcrypt1|debconf.*|dpkg|perl.*|libperl.*|'\
'coreutils|bash|dash|sed|grep|tar|gzip|findutils|base-files|base-passwd|sensible-utils|tzdata|'\
'adduser|passwd|login|util-linux|mount|init-system-helpers|lsb-release|readline-common|media-types|netbase|'\
'libx11-.*|libxcb.*|libxau6|libxdmcp6|libwayland-.*|libgl1.*|libglx.*|libegl.*|libgles.*|libopengl0|'\
'libglvnd0|libdrm.*|mesa-.*|libgbm1|libvulkan1|libllvm.*|'\
'fontconfig-config|libfontconfig1|fonts-.*|libfreetype6|'\
'libdbus-1-3|dbus.*|libsystemd0|libudev1|udev|systemd.*|libasound2.*|libpulse.*|libapparmor1|libseccomp2)$'

echo "== Resolving packages for ${ROOTS[*]}"
mapfile -t PACKAGES < <(
    apt-cache depends --recurse --no-recommends --no-suggests --no-conflicts --no-breaks \
        --no-replaces --no-enhances --no-pre-depends "${ROOTS[@]}" 2>/dev/null \
    | sed -n 's/^\([a-z0-9][a-z0-9+.:-]*\)$/\1/p' | sed 's/:amd64$//' | sort -u \
    | grep -Ev "$EXCLUDE" || true
)
# Virtual packages have no .deb; drop the names apt can't download.
mkdir -p "$WORK/debs" "$APPDIR"
cd "$WORK/debs"
echo "== Downloading ${#PACKAGES[@]} packages"
for p in "${PACKAGES[@]}"; do
    apt-get download -qq "$p" >/dev/null 2>&1 || echo "   (skipped $p: virtual or unavailable)"
done
echo "== Unpacking"
for deb in "$WORK"/debs/*.deb; do
    dpkg-deb -x "$deb" "$APPDIR"
done

echo "== Adding Vinyl-Morph $VERSION"
for f in app.py backend.py core.py upscale.py cli.py rocm_prune.py updater.py webui.py model3d.py viewer3d.py downloads.py results_store.py requirements.txt vinyl-morph.svg; do
    install -Dm644 "$ROOT/$f" "$APPDIR/usr/share/vinyl-morph/$f"
done
install -Dm755 "$ROOT/packaging/common/vinyl-morph" "$APPDIR/usr/libexec/vinyl-morph-launcher"
install -Dm755 "$ROOT/packaging/appimage/vinyl-morph-python" "$APPDIR/usr/bin/vinyl-morph-python"
install -Dm644 "$ROOT/packaging/cachyos/$APP_ID.desktop" "$APPDIR/usr/share/applications/$APP_ID.desktop"
install -Dm644 "$ROOT/vinyl-morph.svg" "$APPDIR/usr/share/icons/hicolor/scalable/apps/$APP_ID.svg"
install -Dm644 "$ROOT/packaging/common/$APP_ID.metainfo.xml" "$APPDIR/usr/share/metainfo/$APP_ID.appdata.xml"
install -Dm644 "$ROOT/LICENSE" "$APPDIR/usr/share/licenses/vinyl-morph/LICENSE"
cp "$ROOT/packaging/cachyos/$APP_ID.desktop" "$APPDIR/$APP_ID.desktop"
cp "$ROOT/vinyl-morph.svg" "$APPDIR/$APP_ID.svg"
# .DirIcon must be a PNG; fall back to the SVG where rsvg-convert is missing.
rsvg-convert -w 256 -h 256 "$ROOT/vinyl-morph.svg" -o "$APPDIR/.DirIcon" 2>/dev/null \
    || cp "$ROOT/vinyl-morph.svg" "$APPDIR/.DirIcon"

# GTK reads its settings schemas from here; compile the bundled ones.
glib-compile-schemas "$APPDIR/usr/share/glib-2.0/schemas"

install -Dm755 "$ROOT/packaging/appimage/AppRun" "$APPDIR/AppRun"

# Everyone must be able to read the mounted image (some packages ship 0700 dirs).
chmod -R a+rX "$APPDIR"

echo "== Packing"
TOOL="$WORK/appimagetool"
if [ ! -x "$TOOL" ]; then
    curl -fsSL -o "$TOOL" "$APPIMAGETOOL_URL"
    chmod +x "$TOOL"
fi
mkdir -p "$DIST"
OUT="$DIST/Vinyl-Morph-$VERSION-x86_64.AppImage"
# --appimage-extract-and-run: works without FUSE (containers, CI).
ARCH=x86_64 "$TOOL" --appimage-extract-and-run --no-appstream "$APPDIR" "$OUT" >/dev/null
echo "$OUT"
