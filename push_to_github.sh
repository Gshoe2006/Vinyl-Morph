#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/Gshoe2006/Vinyl-Morph.git"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

if [ ! -d ".git" ]; then
    git init -b main
fi

git add .gitignore README.md requirements.txt backend.py app.py vinyl-morph.svg install.sh push_to_github.sh

if ! git diff --cached --quiet; then
    git commit -m "Initial release: GTK4/Libadwaita Vinyl-Morph local SDXL pooltoy morpher"
fi

if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "$REPO_URL"
else
    git remote add origin "$REPO_URL"
fi

echo "Pushing Vinyl-Morph to $REPO_URL ..."
git push -u origin main
