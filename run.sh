#!/bin/bash
# MedVision AI Desktop App Launcher
set -e

cd "$(dirname "$0")"

echo ""
echo "╔══════════════════════════════════════╗"
echo "║      MedVision AI  v2.0              ║"
echo "║   Medical Imaging Diagnostic Suite   ║"
echo "╚══════════════════════════════════════╝"
echo ""

# Generate sample images if missing
echo "[*] Preparing sample library..."
.venv/bin/python download_dataset.py 2>/dev/null || true

echo "[*] Launching MedVision Desktop App..."
.venv/bin/python main.py
