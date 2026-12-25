#!/usr/bin/env bash
set -euo pipefail

# Idempotent environment check / bootstrap helper for remote Linux GPU DevBox.
# Usage:
#   bash scripts/remote/setup_remote_env.sh --check-only
#   bash scripts/remote/setup_remote_env.sh --install-core

CHECK_ONLY=0
INSTALL_CORE=0

for arg in "$@"; do
  case "$arg" in
    --check-only) CHECK_ONLY=1 ;;
    --install-core) INSTALL_CORE=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "=== Remote GPU DevBox Environment Check ==="
python3 --version || true
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
  echo "[WARN] nvidia-smi not found"
fi

python3 - <<'PY'
import importlib
for pkg in ("numpy", "pydantic", "yaml", "mujoco", "mujoco_warp", "genesis", "isaaclab", "unitree_sdk2py", "fastmcp", "lerobot"):
    try:
        mod = importlib.import_module(pkg)
        ver = getattr(mod, "__version__", "installed")
        print(f"[OK]   {pkg}: {ver}")
    except ImportError:
        print(f"[MISS] {pkg}")
PY

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  exit 0
fi

if [[ "$INSTALL_CORE" -eq 1 ]]; then
  echo "Installing roboticx-sim-harness editable package with core + mcp + training extras..."
  pip install -e ".[dev,mcp]"
fi

echo ""
echo "Manual heavy components (install per team GPU image policy):"
echo "  1. Genesis (genesis-world) GPU PBR Rasterizer (on V100 sm_70 keep torch==2.6.0+cu124)"
echo "  2. Isaac Lab + unitree_sim_isaaclab (follow NVIDIA Isaac Lab docs on RTX GPUs)"
echo "  3. Unitree SDK2 Python bindings (unitree_sdk2py + cyclonedds)"
echo "  4. Optional Phase 1/4: pin, pin-pink, curobo, h5py, lerobot"
