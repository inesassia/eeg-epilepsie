#!/usr/bin/env bash
# Assemble le dossier à envoyer sur Hugging Face Spaces dans space/build.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf space/build && mkdir -p space/build/results space/build/src
cp space/README.md space/requirements.txt app.py space/build/
cp -r src/eegseizure space/build/src/
cp results/RESULTATS.md results/comparatif_abcd_e.png space/build/results/
find space/build -name "__pycache__" -prune -exec rm -rf {} +
echo "Prêt : space/build"
