#!/bin/bash
# Usage: bash launch_scripts/sync_models.sh <private-password-file>
set -euo pipefail

PASSWORD_FILE="${1:?Usage: bash launch_scripts/sync_models.sh <private-password-file>}"
if [[ ! -f "${PASSWORD_FILE}" || ! -r "${PASSWORD_FILE}" || ! -s "${PASSWORD_FILE}" ]]; then
  echo "Password file must be a readable, nonempty file." >&2
  exit 1
fi
if [[ ! -O "${PASSWORD_FILE}" ]] ||
   [[ ! "$(stat -c %a "${PASSWORD_FILE}")" =~ ^[46]00$ ]]; then
  echo "Password file must be owned by you with permissions 400 or 600." >&2
  exit 1
fi
for TOOL in sshpass rsync ssh; do
  if ! command -v "${TOOL}" >/dev/null; then
    echo "Required tool not installed: ${TOOL}" >&2
    exit 1
  fi
done

while true; do
  # Each attempt gets a new authenticated connection, not a stale control socket.
  if sshpass -f "${PASSWORD_FILE}" \
    rsync -avu --partial --human-readable --info=progress2 \
      --prune-empty-dirs --timeout=120 \
      --exclude="*optim*" \
      --exclude="checkpoints/" \
      --exclude="checkpoint-*/" \
      --exclude="global_step_*/" \
      --include="**/best/***" \
      --include="**/last/***" \
      --include="*/" \
      --exclude="*.safetensors" \
      --exclude="*.bin" \
      --exclude="*.pt" \
      --exclude="*.pth" \
      -e "ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=no -o PreferredAuthentications=password,keyboard-interactive -o ConnectTimeout=30 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -p 2222" \
      mover@localhost:/data/tanyagoyal/models/ \
      /home/tanyagoyal/abstention-reasoning/models/
  then
    STATUS=0
  else
    STATUS=$?
  fi
  echo "$(date): rsync exited with status ${STATUS}; retrying in 5 minutes"
  sleep 300
done
