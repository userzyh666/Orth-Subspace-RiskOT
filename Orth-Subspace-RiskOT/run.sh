#!/usr/bin/env bash
# ==============================================================================
# Reproducible Entry Script for Code Ocean / IEEE DataPort
# Manuscript: Orthogonal Subspace Risk-Certified Optimal Transport for Safe
#             Test-Time Adaptation in Industrial Visual Inspection (IEEE OJIES)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/code:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "======================================================================"
echo " Orth-Subspace-RiskOT: Automated Verification & Synthetic Demo"
echo "======================================================================"

echo "[1/2] Running theoretical & zero-leakage guarantee verification suite..."
"${PYTHON_BIN}" -m unittest discover -s "${SCRIPT_DIR}/code/tests" -p "test_*.py" -v

echo ""
echo "[2/2] Running self-contained synthetic industrial inspection benchmark..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/code/scripts/run_demo.py" --seed 0

echo ""
echo "[DONE] All theoretical checks and demonstration runs completed cleanly."
