#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-/usr/bin/python3}"
cd "${REPO_ROOT}"

echo "=== [1/8] Shell syntax checks ==="
bash -n scripts/remote/sync_to_devbox.sh scripts/remote/setup_remote_env.sh scripts/remote/run_phase0_remote_checks.sh scripts/run_all_verifications.sh

echo "=== [2/8] Unit tests (Phase 0-5) ==="
PYTHONPATH=src "${PYTHON_BIN}" -m unittest discover -s tests -v

echo "=== [3/8] Phase 0 alignment ==="
PYTHONPATH=src "${PYTHON_BIN}" scripts/phase0/verify_phase0_alignment.py

echo "=== [4/8] Phase 1 embodied core ==="
PYTHONPATH=src "${PYTHON_BIN}" scripts/phase1/verify_phase1_core.py

echo "=== [5/8] Phase 2 perception & active vision ==="
PYTHONPATH=src "${PYTHON_BIN}" scripts/phase2/verify_phase2_perception.py

echo "=== [6/8] Phase 3 MCP & dual runtime ==="
PYTHONPATH=src "${PYTHON_BIN}" scripts/phase3/verify_phase3_mcp_and_runtime.py

echo "=== [7/8] Phase 4 training flywheel ==="
PYTHONPATH=src "${PYTHON_BIN}" scripts/phase4/verify_phase4_flywheel.py

echo "=== [8/8] Phase 5 end-to-end release & real_g1 preflight ==="
PYTHONPATH=src "${PYTHON_BIN}" scripts/phase5/verify_phase5_release.py

echo "=== ALL VERIFICATIONS (PHASE 0-5) PASSED ==="
