#!/usr/bin/env bash
# Builds Vinyl-Morph's .deb and .rpm packages into dist/.
#
#   packaging/build-packages.sh            both
#   packaging/build-packages.sh deb        only the .deb (needs dpkg-deb)
#   packaging/build-packages.sh rpm        only the .rpm (needs rpmbuild)
#
# Both packages hold the same files: the app in /usr/share/vinyl-morph, the
# shared launcher as /usr/bin/vinyl-morph, the desktop entry, icon and
# AppStream metadata. PyTorch is installed per user on first run by the
# launcher, so the packages are small and architecture-independent.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_ID=io.github.gshoe2006.VinylMorph
VERSION="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$ROOT/core.py")"
DIST="$ROOT/dist"
FORMATS=("$@")
[ ${#FORMATS[@]} -eq 0 ] && FORMATS=(deb rpm)
[ -n "$VERSION" ] || { echo "could not read __version__ from core.py"; exit 1; }

# Shared file tree under $1.
stage() {
    local dest="$1"
    install -Dm755 "$ROOT/packaging/common/vinyl-morph" "$dest/usr/bin/vinyl-morph"
    for f in app.py backend.py core.py upscale.py cli.py rocm_prune.py updater.py webui.py model3d.py viewer3d.py downloads.py results_store.py requirements.txt vinyl-morph.svg; do
        install -Dm644 "$ROOT/$f" "$dest/usr/share/vinyl-morph/$f"
    done
    install -Dm644 "$ROOT/packaging/cachyos/$APP_ID.desktop" "$dest/usr/share/applications/$APP_ID.desktop"
    install -Dm644 "$ROOT/vinyl-morph.svg" "$dest/usr/share/icons/hicolor/scalable/apps/$APP_ID.svg"
    install -Dm644 "$ROOT/packaging/common/$APP_ID.metainfo.xml" "$dest/usr/share/metainfo/$APP_ID.metainfo.xml"
    install -Dm644 "$ROOT/README.md" "$dest/usr/share/doc/vinyl-morph/README.md"
    install -Dm644 "$ROOT/CHANGELOG.md" "$dest/usr/share/doc/vinyl-morph/CHANGELOG.md"
    install -Dm644 "$ROOT/LICENSE" "$dest/usr/share/licenses/vinyl-morph/LICENSE"
}

build_deb() {
    local work pkg
    work="$(mktemp -d)"
    pkg="$work/vinyl-morph_${VERSION}_all"
    stage "$pkg"
    # Debian keeps the licence in the doc folder.
    install -Dm644 "$ROOT/LICENSE" "$pkg/usr/share/doc/vinyl-morph/copyright"
    mkdir -p "$pkg/DEBIAN"
    local size
    size="$(du -sk "$pkg/usr" | cut -f1)"
    cat > "$pkg/DEBIAN/control" <<EOF
Package: vinyl-morph
Version: $VERSION
Architecture: all
Maintainer: Gshoe2006 <https://github.com/Gshoe2006>
Installed-Size: $size
Depends: python3 (>= 3.10), python3-venv, python3-gi, python3-gi-cairo, gir1.2-gtk-4.0, gir1.2-adw-1
Recommends: pciutils, libnotify-bin
Section: graphics
Priority: optional
Homepage: https://github.com/Gshoe2006/Vinyl-Morph
Description: Turn photos of people and animals into glossy inflatable pool toys
 Vinyl-Morph morphs a photo into a glossy PVC pool toy with welded seams and
 a clear air valve, locally with Stable Diffusion XL. On first run it installs
 PyTorch for your GPU (AMD, NVIDIA or CPU) into a per-user environment.
EOF
    mkdir -p "$DIST"
    dpkg-deb --root-owner-group --build "$pkg" "$DIST/vinyl-morph_${VERSION}_all.deb" >/dev/null
    rm -rf "$work"
    echo "$DIST/vinyl-morph_${VERSION}_all.deb"
}

build_rpm() {
    local top stage_dir
    top="$(mktemp -d)"
    stage_dir="$top/stage"
    stage "$stage_dir"
    mkdir -p "$top"/{BUILD,RPMS,SPECS,SRPMS,SOURCES}
    cat > "$top/SPECS/vinyl-morph.spec" <<EOF
Name:           vinyl-morph
Version:        $VERSION
Release:        1
Summary:        Turn photos of people and animals into glossy inflatable pool toys
License:        GPL-3.0-or-later
URL:            https://github.com/Gshoe2006/Vinyl-Morph
BuildArch:      noarch
Requires:       python3 >= 3.10, python3-gobject, python3-cairo, gobject-introspection, gtk4, libadwaita
# rembg's native dependencies from Fedora: PyPI has no wheels of these for
# new Pythons (Fedora 45 ships 3.15), and the venv sees system packages.
Requires:       python3-onnxruntime, python3-scikit-image
Recommends:     pciutils, libnotify

%description
Vinyl-Morph morphs a photo into a glossy PVC pool toy with welded seams and a
clear air valve, locally with Stable Diffusion XL. On first run it installs
PyTorch for your GPU (AMD, NVIDIA or CPU) into a per-user environment.

%install
cp -a $stage_dir/. %{buildroot}/

%files
/usr/bin/vinyl-morph
/usr/share/vinyl-morph
/usr/share/applications/$APP_ID.desktop
/usr/share/icons/hicolor/scalable/apps/$APP_ID.svg
/usr/share/metainfo/$APP_ID.metainfo.xml
%doc /usr/share/doc/vinyl-morph
%license /usr/share/licenses/vinyl-morph/LICENSE
EOF
    # Skip the Python bytecode step: the files run from a per-user venv.
    rpmbuild --quiet --define "_topdir $top" --define "__brp_python_bytecompile %{nil}" \
        --define "__python %{nil}" -bb "$top/SPECS/vinyl-morph.spec"
    mkdir -p "$DIST"
    cp "$top"/RPMS/noarch/vinyl-morph-"$VERSION"-1.noarch.rpm "$DIST/"
    rm -rf "$top"
    echo "$DIST/vinyl-morph-$VERSION-1.noarch.rpm"
}

for format in "${FORMATS[@]}"; do
    case "$format" in
        deb) build_deb ;;
        rpm) build_rpm ;;
        *) echo "unknown format: $format (use deb or rpm)"; exit 1 ;;
    esac
done
