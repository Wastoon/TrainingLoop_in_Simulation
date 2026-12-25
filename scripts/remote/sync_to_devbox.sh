#!/usr/bin/env bash
set -euo pipefail

# Sync local authoring workspace to remote Linux GPU DevBox via rsync.
# Provide DEVBOX_HOST (IP/hostname or ~/.ssh/config alias), optional DEVBOX_USER,
# optional DEVBOX_PORT, optional DEVBOX_SSH_OPTS, and DEVBOX_DIR via environment or .env.
: "${DEVBOX_HOST:?DEVBOX_HOST is required (set in .env or environment)}"
DEVBOX_USER="${DEVBOX_USER:-}"
DEVBOX_PORT="${DEVBOX_PORT:-}"
DEVBOX_SSH_OPTS="${DEVBOX_SSH_OPTS:--o ControlPath=none}"
DEVBOX_DIR="${DEVBOX_DIR:-~/roboticx_sim_harness}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ -n "${DEVBOX_USER}" ]]; then
  REMOTE_TARGET="${DEVBOX_USER}@${DEVBOX_HOST}"
else
  REMOTE_TARGET="${DEVBOX_HOST}"
fi

SSH_CMD="ssh ${DEVBOX_SSH_OPTS}"
if [[ -n "${DEVBOX_PORT}" ]]; then
  SSH_CMD="${SSH_CMD} -p ${DEVBOX_PORT}"
fi

echo "Syncing ${REPO_ROOT} -> ${REMOTE_TARGET}:${DEVBOX_DIR}"
rsync -avz --delete \
  -e "${SSH_CMD}" \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude '.env' \
  --exclude 'data/*' \
  --exclude 'runs/*' \
  --exclude 'checkpoints' \
  --exclude 'logs' \
  --exclude '*.hdf5' \
  --exclude '*.mp4' \
  --exclude '.DS_Store' \
  "${REPO_ROOT}/" "${REMOTE_TARGET}:${DEVBOX_DIR}/"
echo "Sync complete."
