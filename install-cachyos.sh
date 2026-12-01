#!/usr/bin/env bash
# Vinyl-Morph installer for CachyOS (also works on Arch and other Arch derivatives).
#
# Builds a real pacman package from packaging/cachyos/PKGBUILD so the app can
# be removed cleanly with `sudo pacman -R vinyl-morph-git`.
#
#   ./install-cachyos.sh            auto-detect GPU and pick a PyTorch build
#   ./install-cachyos.sh --rocm     AMD GPU  (python-pytorch-opt-rocm)
#   ./install-cachyos.sh --cuda     NVIDIA   (python-pytorch-opt-cuda)
#   ./install-cachyos.sh --cpu      CPU only (python-pytorch-opt)
#   ./install-cachyos.sh --github   build from GitHub instead of this clone
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND=""
FROM_GITHUB=false

for arg in "$@"; do
    case "$arg" in
        --rocm)   BACKEND=rocm ;;
        --cuda)   BACKEND=cuda ;;
        --cpu)    BACKEND=cpu ;;
        --github) FROM_GITHUB=true ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; exit 1 ;;
    esac
done

echo "=== Vinyl-Morph installer for CachyOS ==="

if ! command -v pacman >/dev/null 2>&1; then
    echo "[!] pacman not found. This installer is for CachyOS/Arch; use ./install.sh on other distros." >&2
    exit 1
fi
if [ "$(id -u)" -eq 0 ]; then
    echo "[!] Run this as your normal user, not root. makepkg refuses to run as root; sudo is used where needed." >&2
    exit 1
fi

# 1. Pick a PyTorch build -----------------------------------------------------
if [ -z "$BACKEND" ]; then
    gpus="$(lspci 2>/dev/null | grep -iE 'vga|3d|display' || true)"
    if grep -qi nvidia <<<"$gpus"; then
        BACKEND=cuda
    elif grep -qiE '\b(amd|ati|radeon)\b' <<<"$gpus"; then
        BACKEND=rocm
    else
        BACKEND=cpu
    fi
    echo "[1/4] Detected GPU backend: $BACKEND  (override with --rocm, --cuda or --cpu)"
else
    echo "[1/4] Using requested backend: $BACKEND"
fi

# The -opt builds need AVX2, which every CPU CachyOS's x86-64-v3/v4/znver repos target has.
opt="-opt"
grep -qw avx2 /proc/cpuinfo || opt=""

case "$BACKEND" in
    rocm) TORCH_PKG="python-pytorch${opt}-rocm" ;;
    cuda) TORCH_PKG="python-pytorch${opt}-cuda" ;;
    cpu)  TORCH_PKG="python-pytorch${opt}" ;;
esac

# Keep a PyTorch build that is already installed, unless a backend was asked for.
installed_torch="$(pacman -Qq 2>/dev/null | grep -E '^python-pytorch(-opt)?(-rocm|-cuda)?$' | head -n1 || true)"
if [ -n "$installed_torch" ] && [ "$installed_torch" != "$TORCH_PKG" ] && [[ " $* " != *" --$BACKEND "* ]]; then
    echo "      Keeping the PyTorch already installed: $installed_torch"
    TORCH_PKG="$installed_torch"
fi

if [ "$BACKEND" = rocm ] && ! pacman -Qq "$TORCH_PKG" >/dev/null 2>&1; then
    echo "      Note: ROCm PyTorch pulls in the full ROCm stack (roughly 9 GB to download, 27 GB installed)."
fi

# 2. System packages ----------------------------------------------------------
echo "[2/4] Installing build tools and $TORCH_PKG with pacman..."
# Installing PyTorch first means the package's "python-pytorch" dependency is
# met by the build you chose, instead of pacman asking which provider to use.
sudo pacman -S --needed base-devel git "$TORCH_PKG"

# 3. Build and install the package -------------------------------------------
echo "[3/4] Building and installing the vinyl-morph-git package..."
BUILD_DIR="$(mktemp -d -t vinyl-morph-build.XXXXXX)"
trap 'rm -rf "$BUILD_DIR"' EXIT
cp "$APP_DIR"/packaging/cachyos/* "$BUILD_DIR/"

if [ "$FROM_GITHUB" = false ] && git -C "$APP_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
        && [ "$(git -C "$APP_DIR" rev-parse --show-toplevel)" = "$APP_DIR" ]; then
    export VINYL_MORPH_REPO="file://$APP_DIR"
    if [ -n "$(git -C "$APP_DIR" status --porcelain -- app.py backend.py vinyl-morph.svg)" ]; then
        echo "      Note: building from the last commit; uncommitted edits to the app are not included."
    fi
    echo "      Source: this clone ($APP_DIR)"
else
    echo "      Source: https://github.com/Gshoe2006/Vinyl-Morph"
fi

(cd "$BUILD_DIR" && makepkg -si --syncdeps --needed --cleanbuild)

# An older ./install.sh run leaves its own launcher, which would show a second
# "Vinyl-Morph" entry in the app menu.
OLD_DESKTOP="$HOME/.local/share/applications/vinyl-morph.desktop"
if [ -f "$OLD_DESKTOP" ] && grep -q '/run.sh' "$OLD_DESKTOP"; then
    echo "      Removing the old launcher from install.sh: $OLD_DESKTOP"
    rm -f "$OLD_DESKTOP"
fi

# 4. Per-user Python packages ------------------------------------------------
echo "[4/4] Installing the Python packages that are not in the repos (per-user venv)..."
vinyl-morph --setup

echo ""
echo "Installation complete!"
echo "Launch 'Vinyl-Morph' from your app menu, or run: vinyl-morph"
echo "Uninstall with: sudo pacman -R vinyl-morph-git   (then rm -rf ~/.local/share/vinyl-morph)"
