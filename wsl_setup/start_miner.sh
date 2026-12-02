#!/usr/bin/env bash
# First start of the SN54 miner under pm2 (app: sn54-miner). Later restarts: ./restart_miner.sh
#   wallet: miner  hotkey: yanez_hotkey  uid: 173
#   Axon listens locally on :18091 and is published on-chain as the VPS
#   103.245.231.239:18091; the VPS relays that port back to this PC (vps_tunnel.sh).
set -euo pipefail
cd "$(dirname "$0")"
AXON_PORT="${AXON_PORT:-18091}"
AXON_EXTERNAL_IP="${AXON_EXTERNAL_IP:-103.245.231.239}"
AXON_EXTERNAL_PORT="${AXON_EXTERNAL_PORT:-18091}"

[[ -f "$HOME/.bittensor/wallets/miner/hotkeys/yanez_hotkey" ]] || { echo "hotkey file missing"; exit 1; }
grep -q '^HF_TOKEN=hf_REPLACE_ME' .miner_env_vars && { echo "set HF_TOKEN in .miner_env_vars first"; exit 1; }

set -a; source ./.miner_env_vars; set +a
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=131072

pm2 delete sn54-miner >/dev/null 2>&1 || true
pm2 start "$PWD/miner_env/bin/python" --name sn54-miner --cwd "$PWD" \
  --log "$PWD/miner.log" --merge-logs --time -- \
  neurons/miner.py \
  --netuid 54 \
  --subtensor.network finney \
  --wallet.name miner \
  --wallet.hotkey yanez_hotkey \
  --axon.port "$AXON_PORT" \
  --axon.external_ip "$AXON_EXTERNAL_IP" \
  --axon.external_port "$AXON_EXTERNAL_PORT" \
  --logging.debug
pm2 save
echo "Started. Follow logs:  pm2 logs sn54-miner   (look for 'Phase 4 image generation: ENABLED')"
