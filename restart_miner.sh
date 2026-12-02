#!/usr/bin/env bash
# Safe restart for the SN54 miner (pm2 app: sn54-miner). Use this, not bare `pm2 restart`.
#  1. waits until no challenge is mid-generation (a restart discards in-flight work)
#  2. exports allocator settings glibc only reads at process start
#     (offload churn fragmented the heap; the miner was OOM-killed at 28-35 GB on 2026-09-14)
#  3. restarts with --update-env and saves the PM2 dump so reboots/resurrects match
# Miner settings themselves live in .miner_env_vars and are loaded by neurons/miner.py.
set -euo pipefail
cd "$(dirname "$0")"
LOG=miner.log
if [[ "${1:-}" != "--now" ]]; then
  for _ in $(seq 1 300); do
    last=$(tail -c 300000 "$LOG" | sed 's/\x1b\[[0-9;]*m//g' | grep -E "GPU mem \[before_request\]|Request completed in" | tail -1 || true)
    [[ -z "$last" || "$last" == *"Request completed in"* ]] && break
    sleep 5
  done
fi
set -a; source ./.miner_env_vars; set +a
unset MIID_ADAFACE_MIN MIID_ADAFACE_MIN_COMBO MIID_NEVER_SKIP MIID_COMPLIANCE_RETRY
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=131072
# PyTorch teardown outlasts PM2's ~1.6 s kill window; a bare restart then fails
# with "process already exists" and leaves the app errored (2026-10-20 18:14).
# Stop, wait for the process to really exit, then start.
pm2 stop sn54-miner >/dev/null 2>&1 || true
for _ in $(seq 1 30); do
  pgrep -f "neurons/miner.py" >/dev/null || break
  sleep 1
done
pkill -9 -f "neurons/miner.py" 2>/dev/null || true
pm2 restart sn54-miner --update-env
pm2 save
