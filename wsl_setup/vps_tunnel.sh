#!/usr/bin/env bash
# Reverse tunnel: VPS 103.245.231.239:18091  ->  this PC (WSL) 127.0.0.1:18091 (miner axon).
# Validators connect to the VPS IP published on-chain; the miner runs locally on the GPU.
#
# One-time VPS prep (as root on the VPS):
#   echo 'GatewayPorts clientspecified' >> /etc/ssh/sshd_config && systemctl restart ssh   # (sshd on some distros)
#   ufw allow 18091/tcp 2>/dev/null || true
#   append ~/.ssh/sn54_vps_tunnel.pub (from WSL) to the VPS user's ~/.ssh/authorized_keys
#
# Run under pm2:  pm2 start ~/MIID-subnet/vps_tunnel.sh --name sn54-tunnel && pm2 save
set -uo pipefail
VPS_HOST="${VPS_HOST:-103.245.231.239}"
VPS_USER="${VPS_USER:-root}"
VPS_SSH_PORT="${VPS_SSH_PORT:-22}"
AXON_PORT="${AXON_PORT:-18091}"
KEY="${VPS_KEY:-$HOME/.ssh/sn54_vps_tunnel}"

while true; do
  ssh -N -i "$KEY" -p "$VPS_SSH_PORT" \
    -o IdentitiesOnly=yes -o BatchMode=yes \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o TCPKeepAlive=yes -o StrictHostKeyChecking=accept-new \
    -R "0.0.0.0:${AXON_PORT}:127.0.0.1:${AXON_PORT}" \
    "${VPS_USER}@${VPS_HOST}"
  echo "$(date -Is) tunnel dropped (exit $?), reconnecting in 5s" >&2
  sleep 5
done
