#!/bin/bash
# ============================================================
# SETUP SCRIPT — SnapAnnotator (Day 12)
# Run this ONCE to set up your environment.
# Usage: bash setup.sh
# ============================================================

echo ""
echo "=============================="
echo "  SnapAnnotator — Day 12 Setup"
echo "=============================="
echo ""

# STEP 1: Create a virtual environment named 'snapenv'
# A virtual environment is an isolated box for Python packages.
# This prevents conflicts with other Python projects on your Mac.
echo "📦 Step 1: Creating virtual environment (snapenv)..."
python3 -m venv snapenv

# STEP 2: Activate the virtual environment
# After this, all pip installs go INTO snapenv, not your system.
echo "✅ Step 2: Activating virtual environment..."
source snapenv/bin/activate

# STEP 3: Upgrade pip (the Python package installer)
echo "⬆️  Step 3: Upgrading pip..."
pip install --upgrade pip --quiet

# STEP 4: Install all required libraries
echo "📥 Step 4: Installing libraries (this may take a minute)..."

# opencv-python → for accessing your webcam and drawing on frames
pip install opencv-python --quiet

# mediapipe 0.10.33 → Google's ML library (used here for potential hand/pose tracking)
pip install mediapipe==0.10.33 --quiet

# Pillow → Python Imaging Library, for image manipulation
pip install Pillow --quiet

# requests → for making HTTP calls to the ollama local server
pip install requests --quiet

echo ""
echo "=============================="
echo "  All packages installed! ✅"
echo "=============================="
echo ""
echo "⚠️  BEFORE running the app, make sure ollama is running:"
echo "   1. Open a NEW Terminal tab"
echo "   2. Run: ollama serve"
echo "   3. If you haven't pulled moondream yet, run: ollama pull moondream"
echo ""
echo "To run SnapAnnotator:"
echo "   source snapenv/bin/activate"
echo "   python snap_annotator.py"
echo ""