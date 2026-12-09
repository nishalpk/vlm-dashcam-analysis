#!/usr/bin/env bash
# =============================================================================
#  Zerops / Docker startup script
#  - Starts Ollama server in the background
#  - Pulls required AI models (skips if already present)
#  - Launches the Gradio web UI
# =============================================================================
set -e

echo "============================================================"
echo "  Local AI Dashcam Incident Explainer — Starting Up"
echo "============================================================"

# ── 1. Start Ollama server in background ──────────────────────────────────────
echo "[*] Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!

# Give Ollama a moment to start
sleep 5

# ── 2. Pull required AI models (idempotent — skips if already cached) ─────────
echo "[*] Checking / pulling MiniCPM-V 2.6 (vision model)..."
ollama pull minicpm-v || echo "[WARN] Could not pull minicpm-v — continuing..."

echo "[*] Checking / pulling Mistral 7B (report LLM)..."
ollama pull mistral || echo "[WARN] Could not pull mistral — continuing..."

# ── 3. Ensure output directories exist ───────────────────────────────────────
mkdir -p outputs/keyframes outputs/incidents outputs/reports data/samples

echo ""
echo "============================================================"
echo "  ✅  Models ready — launching Gradio UI on port 7860"
echo "============================================================"

# ── 4. Launch the Gradio app ──────────────────────────────────────────────────
# server_name=0.0.0.0 is already set in app.py so it's accessible externally
exec python3 src/phase4/app.py
