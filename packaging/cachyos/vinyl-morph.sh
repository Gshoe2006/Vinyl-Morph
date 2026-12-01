#!/usr/bin/env bash
# Vinyl-Morph launcher (installed by the vinyl-morph-git package).
#
# The first run builds a per-user venv that uses the system's pacman-installed
# packages (--system-site-packages) and adds only what the repos lack. The
# venv is rebuilt when the requirements or the system Python version change.
#
#   vinyl-morph            launch the app (setting up the venv if needed)
#   vinyl-morph --setup    (re)build the venv only, then exit
#   vinyl-morph --cli ...  morph from the command line (see vinyl-morph --cli --help)
set -euo pipefail

APP_DIR=/usr/share/vinyl-morph
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/vinyl-morph"
VENV="$DATA_DIR/venv"
REQ="$APP_DIR/requirements-pip.txt"
STAMP="$VENV/.vinyl-morph-stamp"
LOG="$DATA_DIR/setup.log"

notify() {
    echo "vinyl-morph: $1" >&2
    if [ ! -t 2 ] && command -v notify-send >/dev/null 2>&1; then
        notify-send -a Vinyl-Morph -i io.github.gshoe2006.VinylMorph "Vinyl-Morph" "$1" || true
    fi
}

# What the venv was built from: requirements file + system Python + torch version.
expected_stamp() {
    {
        cat "$REQ"
        /usr/bin/python3 -c 'import sys; print(sys.version)'
        /usr/bin/python3 -c 'import importlib.metadata as m; print("torch", m.version("torch"))' 2>/dev/null || true
    } | sha256sum | cut -d' ' -f1
}

# The install steps. Each is checked: inside "{ ...; } || ..." bash ignores
# set -e, so a failed step must stop the function explicitly.
install_steps() {
    set -x
    rm -rf "$VENV" || return 1
    /usr/bin/python3 -m venv --system-site-packages "$VENV" || return 1

    # Never let pip replace the pacman-provided PyTorch with a PyPI wheel.
    local constraints="$VENV/constraints.txt"
    /usr/bin/python3 -c 'import importlib.metadata as m; print("torch==" + m.version("torch"))' \
        > "$constraints" || return 1

    "$VENV/bin/pip" install --disable-pip-version-check --no-input \
        --constraint "$constraints" -r "$REQ" || return 1
    # rembg's own requirements are all satisfied from pacman (opencv,
    # onnxruntime, scikit-image, ...). --no-deps stops pip from pulling
    # opencv-python-headless and onnxruntime wheels from PyPI as well.
    "$VENV/bin/pip" install --disable-pip-version-check --no-input --no-deps rembg || return 1
    "$VENV/bin/python" -c 'import diffusers, accelerate, peft, rembg' || return 1
    set +x
}

setup_venv() {
    mkdir -p "$DATA_DIR"
    notify "First-run setup: installing diffusers, accelerate, peft and rembg (a few minutes)…"

    if ! /usr/bin/python3 -c 'import torch' 2>/dev/null; then
        notify "PyTorch is missing. Install python-pytorch-opt-rocm (AMD), python-pytorch-opt-cuda (NVIDIA) or python-pytorch-opt (CPU) with pacman."
        exit 1
    fi

    local status=0
    # The steps trace into the log; keep that trace off the terminal.
    { install_steps >"$LOG" 2>&1 || status=$?; set +x; } 2>/dev/null
    if [ "$status" -ne 0 ]; then
        notify "Setup failed. See $LOG"
        exit 1
    fi

    expected_stamp > "$STAMP"
    notify "Setup complete."
}

needs_setup() {
    [ -x "$VENV/bin/python" ] || return 0
    [ -f "$STAMP" ] || return 0
    [ "$(cat "$STAMP")" = "$(expected_stamp)" ] || return 0
    return 1
}

if [ "${1:-}" = "--setup" ]; then
    setup_venv
    exit 0
fi

if needs_setup; then
    setup_venv
fi

if [ "${1:-}" = "--cli" ]; then
    shift
    exec "$VENV/bin/python" "$APP_DIR/cli.py" "$@"
fi

exec "$VENV/bin/python" "$APP_DIR/app.py" "$@"
