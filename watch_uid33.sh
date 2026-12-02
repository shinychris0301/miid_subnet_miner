#!/usr/bin/env bash
# Autonomous monitor for Yanez UID 33 — run under systemd/cron/tmux
set -euo pipefail
OUT="$HOME/MIID-subnet/uid33_metrics.log"
STATE="$HOME/MIID-subnet/uid33_last_score.txt"
mkdir -p "$(dirname "$OUT")"

while true; do
  TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  DATA=$(curl -sS --max-time 20 https://miners-stats.yanezcompliance.net/miners/33 || echo '[]')
  LINE=$(python3 - <<'PY' "$DATA"
import json,sys
raw=sys.argv[1]
try:
    h=json.loads(raw)
    r=h[0] if h else {}
except Exception:
    r={}
print(r.get("timestamp"),
      "score", r.get("score"),
      "reward", r.get("final_reward_scaled"),
      "sub", r.get("num_submitted"),
      "id", r.get("avg_identity_preservation"))
vb=r.get("validator_variation_breakdown") or {}
for vk,vv in vb.items():
    for s in vv.get("scores",[]):
        print(vk, s.get("variation_type"), "val", s.get("validation_score"), "id", s.get("identity_score"))
PY
)
  echo "==== $TS ====" >> "$OUT"
  echo "$LINE" >> "$OUT"
  echo "$LINE" > "$HOME/MIID-subnet/uid33_latest.txt"

  SCORE=$(echo "$LINE" | head -1 | awk '{print $3}')
  SUB=$(echo "$LINE" | head -1 | awk '{print $7}')
  echo "$SCORE" > "$STATE"

  # Flag file when human/Codex should patch (agent reads this)
  python3 - <<PY
score=float("$SCORE" or 0)
sub=float("$SUB" or 0)
flag="$HOME/MIID-subnet/NEED_PATCH"
open(flag,"w").write("1\n") if (sub < 0.7 or score < 0.3) else open(flag,"w").write("0\n")
print("flag", open(flag).read().strip(), "score", score, "sub", sub)
PY

  # Board updates ~hourly; sleep 55 minutes
  sleep 3300
done
