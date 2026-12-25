#!/usr/bin/env bash
set -euo pipefail

# Run Phase 0 checks on the remote Linux GPU DevBox.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

echo "=== Running unit tests ==="
PYTHONPATH=src python3 -m unittest discover -s tests -v

echo "=== Running Phase 0 alignment & gating checks ==="
PYTHONPATH=src python3 scripts/phase0/verify_phase0_alignment.py

echo "=== Patching minimal MJCF with head/wrist cameras ==="
PYTHONPATH=src python3 scripts/phase0/patch_g1_mjcf_cameras.py \
  --mjcf-in assets/g1_29dof/mjcf/g1_29dof_minimal.xml \
  --extrinsics assets/g1_29dof/cameras/wrist_cameras_extrinsics.json \
  --mjcf-out assets/g1_29dof/mjcf/g1_29dof_minimal.patched.xml

echo "=== Emitting USD camera manifest dry-run ==="
PYTHONPATH=src python3 scripts/phase0/patch_g1_usd_cameras.py \
  --dry-run \
  --extrinsics assets/g1_29dof/cameras/wrist_cameras_extrinsics.json \
  --usd-out assets/g1_29dof/usd/g1_29dof.manifest.json

echo "=== Phase 0 remote checks completed ==="
