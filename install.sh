#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$APP_DIR/.venv"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
DESKTOP_DIR="$HOME/.local/share/applications"
USE_ROCM=false

for arg in "$@"; do
    case "$arg" in
        --rocm) USE_ROCM=true ;;
    esac
done

echo "=== Vinyl-Morph (InflatoMorph) Linux Installer ==="

# 1. Detect distro package manager and install GTK4 + Libadwaita bindings
if command -v apt-get >/dev/null 2>&1; then
    echo "[1/4] Installing GTK4 & Libadwaita system packages via apt..."
    sudo apt-get update
    sudo apt-get install -y python3 python3-venv python3-pip python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1
elif command -v dnf >/dev/null 2>&1; then
    echo "[1/4] Installing GTK4 & Libadwaita system packages via dnf..."
    sudo dnf install -y python3 python3-pip python3-gobject python3-cairo gtk4 libadwaita
elif command -v pacman >/dev/null 2>&1; then
    echo "[1/4] Installing GTK4 & Libadwaita system packages via pacman..."
    sudo pacman -S --needed --noconfirm python python-pip python-gobject python-cairo gtk4 libadwaita
elif command -v zypper >/dev/null 2>&1; then
    echo "[1/4] Installing GTK4 & Libadwaita system packages via zypper..."
    sudo zypper install -y python3 python3-pip python3-gobject python3-gobject-Gdk python3-cairo typelib-1_0-Gtk-4_0 typelib-1_0-Adw-1
else
    echo "[!] Could not auto-detect apt/dnf/pacman/zypper. Ensure GTK4, Libadwaita, and PyGObject are installed."
fi

# 2. Create virtual environment sharing system GObject/GTK4 packages
echo "[2/4] Setting up Python virtual environment at $VENV_DIR..."
python3 -m venv --system-site-packages "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel

# 3. Install PyTorch + Diffusers + Rembg
echo "[3/4] Installing PyTorch, SDXL Diffusers, ControlNet, and rembg..."
if [ "$USE_ROCM" = true ]; then
    pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
fi

pip install -r "$APP_DIR/requirements.txt"
pip install "rembg[cpu]"

# 4. Create run.sh helper & Linux Desktop Launcher
echo "[4/4] Creating launcher script and desktop entry..."
cat > "$APP_DIR/run.sh" <<EOF
#!/usr/bin/env bash
cd "$APP_DIR"
source "$VENV_DIR/bin/activate"
if [ "\${1:-}" = "--cli" ]; then
    shift
    exec python3 "$APP_DIR/cli.py" "\$@"
fi
exec python3 "$APP_DIR/app.py" "\$@"
EOF
chmod +x "$APP_DIR/run.sh"

mkdir -p "$ICON_DIR" "$DESKTOP_DIR"
cp "$APP_DIR/vinyl-morph.svg" "$ICON_DIR/io.github.gshoe2006.VinylMorph.svg"

cat > "$DESKTOP_DIR/vinyl-morph.desktop" <<EOF
[Desktop Entry]
Name=Vinyl-Morph
GenericName=Pooltoy Photo Morpher
Comment=Morph human or animal photos into glossy PVC pooltoys with valves
Exec=$APP_DIR/run.sh
Icon=io.github.gshoe2006.VinylMorph
Terminal=false
Type=Application
Categories=Graphics;Photography;GTK;
StartupWMClass=io.github.gshoe2006.VinylMorph
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$DESKTOP_DIR" || true
fi

echo ""
echo "Installation complete!"
echo "Launch from your app menu ('Vinyl-Morph') or run:"
echo "  $APP_DIR/run.sh"
