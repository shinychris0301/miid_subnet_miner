#!/usr/bin/env bash
# SN54 (Yanez / MIID) miner setup inside WSL2 Ubuntu 24.04.
#   wallet: miner   hotkey: yanez_hotkey   uid: 173   GPU: RTX 5060 Ti 16 GB (Blackwell, sm_120)
#
# Run inside Ubuntu as your normal user (NOT root):
#   bash /mnt/d/bbb/wsl_setup/setup_miner_wsl.sh
#
# Re-runnable: every step skips work that is already done.
# HF_TOKEN: put it in ~/MIID-subnet/.miner_env_vars (created by this script) and re-run
# to pre-download the model weights.
set -euo pipefail

REPO_URL="https://github.com/shinychris0301/miid_subnet_miner.git"
REPO="$HOME/MIID-subnet"
SETUP_DIR="$(cd "$(dirname "$0")" && pwd)"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"   # Blackwell needs CUDA >= 12.8 builds

log()  { echo -e "\e[34m[setup]\e[0m $*"; }
ok()   { echo -e "\e[32m[ ok  ]\e[0m $*"; }
warn() { echo -e "\e[33m[warn ]\e[0m $*"; }

[[ "$(id -u)" == "0" ]] && { echo "Run as your normal user, not root."; exit 1; }

# ---------------------------------------------------------------------------
# 1. System packages, Node/pm2, uv
# ---------------------------------------------------------------------------
log "Installing system packages (sudo password may be asked)..."
# Flaky VPN path: retry downloads instead of failing the whole install.
echo 'Acquire::Retries "10"; Acquire::http::Timeout "30"; Acquire::https::Timeout "30";' \
  | sudo tee /etc/apt/apt.conf.d/80-retries >/dev/null
export PIP_RETRIES=10 PIP_DEFAULT_TIMEOUT=60 PIP_RESUME_RETRIES=100
export UV_HTTP_RETRIES=10 UV_HTTP_TIMEOUT=120 HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HUB_DISABLE_XET=1   # xet CAS transfers break on the VPN; plain LFS resumes
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  python3 python3-venv python3-dev python3-pip build-essential cmake pkg-config \
  git git-lfs curl wget jq nano htop ffmpeg libgl1 libglib2.0-0 libsndfile1 nodejs npm
if ! command -v pm2 >/dev/null; then
  sudo npm install -g pm2
fi
if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
ok "system packages, pm2 $(pm2 -v 2>/dev/null), uv $(uv --version | awk '{print $2}')"

log "GPU visible from WSL:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || warn "nvidia-smi failed inside WSL — update the Windows NVIDIA driver."

# ---------------------------------------------------------------------------
# 2. Repo (fresh clone on ext4 — the Windows copy cannot hold ':memory:.ses'
#    and /mnt/d is slow for venv/model I/O)
# ---------------------------------------------------------------------------
if [[ ! -d "$REPO/.git" ]]; then
  log "Cloning repo to $REPO ..."
  git clone "$REPO_URL" "$REPO"
fi
cd "$REPO"
ok "repo at $REPO ($(git log -1 --format=%h))"

# ---------------------------------------------------------------------------
# 3. Miner venv (Python 3.12) + CUDA torch + miner packages
# ---------------------------------------------------------------------------
if [[ ! -x miner_env/bin/python ]]; then
  python3 -m venv miner_env
fi
# shellcheck source=/dev/null
source miner_env/bin/activate
pip install --upgrade pip "setuptools>=68,<82" wheel

if ! python -c "import torch,sys; sys.exit(0 if torch.version.cuda and tuple(map(int,torch.version.cuda.split('.')[:2]))>=(12,8) else 1)" 2>/dev/null; then
  log "Installing PyTorch (CUDA 12.8 build for Blackwell)..."
  pip install torch torchvision --index-url "$TORCH_INDEX"
fi

log "Installing base requirements + MIID (editable)..."
pip install -r requirements.txt
pip install -e . || pip install -e . --no-build-isolation

log "Installing miner image-generation requirements..."
pip install -r requirements-miner.txt
# Imported by the miner but missing from the requirement files:
#   rembg (portrait matting in face_ops.py), hf CLI for pre-downloads,
#   AdaFace repo deps (scikit-image/pandas/tqdm/prettytable).
pip install "rembg[cpu]" "huggingface_hub[cli,hf_xet]" scikit-image pandas tqdm prettytable

# FLUX.2 Klein pipeline class must exist in diffusers.
if ! python -c "from diffusers import Flux2KleinPipeline" 2>/dev/null; then
  warn "Flux2KleinPipeline missing in released diffusers — installing diffusers from git main"
  pip install -U "git+https://github.com/huggingface/diffusers"
fi

# scalecodec/cyscale conflict guard (see requirements.txt note)
if python -c "import scalecodec" 2>/dev/null && python -c "import cyscale" 2>/dev/null; then
  pip uninstall -y scalecodec substrate-interface || true
fi
btcli --version >/dev/null 2>&1 && ok "btcli works" || warn "btcli failed to start — check scalecodec/cyscale"

python - <<'PY'
import torch, diffusers, transformers, bittensor as bt
print(f"torch {torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))
    x = torch.randn(1024, 1024, device="cuda"); print("matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
print("diffusers", diffusers.__version__, "| transformers", transformers.__version__, "| bittensor", bt.__version__)
import bittensor_drand; print("bittensor_drand ok (timelock encryption available)")
PY

# ---------------------------------------------------------------------------
# 4. AdaFace (identity check) — repo pinned to the submodule commit + checkpoint
# ---------------------------------------------------------------------------
ADAFACE_DIR="MIID/miner/AdaFace"
ADAFACE_COMMIT="c60eaa786a42c03444f3df7096dbaf9d57ae010d"
if [[ ! -f "$ADAFACE_DIR/inference.py" ]]; then
  log "Cloning AdaFace..."
  for attempt in 1 2 3 4 5 6; do
    rm -rf "$ADAFACE_DIR"   # empty submodule placeholder / partial clone
    git clone https://github.com/mk-minchul/AdaFace.git "$ADAFACE_DIR" && break
    warn "AdaFace clone failed (attempt $attempt), retrying..."; sleep 5
  done
  git -C "$ADAFACE_DIR" checkout -q "$ADAFACE_COMMIT" || warn "pinned AdaFace commit not found; using default branch"
fi
ADAFACE_CKPT="$ADAFACE_DIR/pretrained/adaface_ir50_ms1mv2.ckpt"
if [[ ! -s "$ADAFACE_CKPT" ]]; then
  mkdir -p "$ADAFACE_DIR/pretrained"
  # Google Drive often answers "Quota exceeded"; fall back to an HF mirror and
  # verify against the sha256 shared by two independent mirrors.
  gdown 1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI -O "$ADAFACE_CKPT" \
    || hf download VishalMishraTss/AdaFace adaface_ir50_ms1mv2.ckpt --local-dir "$ADAFACE_DIR/pretrained" >/dev/null \
    || warn "AdaFace checkpoint download failed -> $REPO/$ADAFACE_CKPT"
  echo "234da6ce931f821e0a8e920063dc2091d8122ea46285c159d2f25d3f762fecb3  $ADAFACE_CKPT" | sha256sum -c --quiet \
    || { warn "AdaFace checkpoint sha256 mismatch — removing"; rm -f "$ADAFACE_CKPT"; }
fi
[[ -s "$ADAFACE_CKPT" ]] && ok "AdaFace checkpoint present ($(du -h "$ADAFACE_CKPT" | cut -f1))"

# ---------------------------------------------------------------------------
# 5. Settings file (.miner_env_vars) — the miner loads it at startup and it
#    overrides the shell. Never overwrite an existing one.
# ---------------------------------------------------------------------------
if [[ ! -f .miner_env_vars ]]; then
  sed "s#__HOME__#$HOME#g" "$SETUP_DIR/miner_env_vars.template" > .miner_env_vars
  chmod 600 .miner_env_vars
  ok "created .miner_env_vars (add your HF_TOKEN to it)"
fi
mkdir -p "$HOME/miner_image" "$HOME/miid_submissions"
cp -f "$SETUP_DIR/start_miner.sh" "$SETUP_DIR/vps_tunnel.sh" "$REPO/"
chmod +x "$REPO/start_miner.sh" "$REPO/vps_tunnel.sh" "$REPO/restart_miner.sh"
# Dedicated key for the VPS axon relay (public half goes into the VPS authorized_keys).
if [[ ! -f "$HOME/.ssh/sn54_vps_tunnel" ]]; then
  mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
  ssh-keygen -q -t ed25519 -N "" -C "sn54-axon-tunnel@$(hostname)" -f "$HOME/.ssh/sn54_vps_tunnel"
fi

set -a; source .miner_env_vars; set +a

# ---------------------------------------------------------------------------
# 6. Model weights (needs HF_TOKEN; accept the FLUX.2-klein-4B license on HF first)
# ---------------------------------------------------------------------------
if [[ -n "${HF_TOKEN:-}" && "$HF_TOKEN" != hf_REPLACE_ME ]]; then
  log "Downloading FLUX.2-klein-4B (~15 GB) + CLIP QA model..."
  hf download black-forest-labs/FLUX.2-klein-4B --token "$HF_TOKEN" >/dev/null && ok "FLUX.2-klein-4B cached"
  hf download openai/clip-vit-base-patch32 --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 >/dev/null && ok "CLIP cached"
  python -c "from rembg import new_session; new_session('u2net_human_seg')" >/dev/null 2>&1 && ok "rembg u2net_human_seg cached"
else
  warn "HF_TOKEN not set in $REPO/.miner_env_vars — skipping model pre-download. Add it and re-run this script."
fi
deactivate

# ---------------------------------------------------------------------------
# 7. Voice-clone worker venv (CPU only, isolated; UAV post-graded)
#    Mirrors the commands documented in requirements-voice.txt.
# ---------------------------------------------------------------------------
VOICE_ENV="$HOME/voice_env"
if [[ ! -x "$VOICE_ENV/bin/python" ]] || ! "$VOICE_ENV/bin/python" -c "import chatterbox, speechbrain, faster_whisper" 2>/dev/null; then
  log "Building voice venv at $VOICE_ENV (Python 3.11, CPU torch)..."
  uv venv "$VOICE_ENV" --python 3.11 --allow-existing
  uv pip install --python "$VOICE_ENV/bin/python" torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python "$VOICE_ENV/bin/python" --no-deps chatterbox-tts==0.1.7
  uv pip install --python "$VOICE_ENV/bin/python" -r requirements-voice.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
fi
VOICE_CKPT="$HOME/voice_models/chatterbox"
if [[ ! -s "$VOICE_CKPT/t3_mtl23ls_v2.safetensors" ]]; then
  log "Downloading chatterbox voice weights..."
  "$REPO/miner_env/bin/hf" download ResembleAI/chatterbox \
    ve.pt t3_mtl23ls_v2.safetensors s3gen.pt grapheme_mtl_merged_expanded_v1.json conds.pt Cangjie5_TC.json \
    --local-dir "$VOICE_CKPT" >/dev/null || warn "chatterbox weight download failed"
fi
"$VOICE_ENV/bin/python" -c "import chatterbox, speechbrain, faster_whisper; print('voice env ok')" || warn "voice env import check failed"

# ---------------------------------------------------------------------------
# 8. Wallet check (hotkey + coldkeypub are enough to mine; coldkey not needed)
# ---------------------------------------------------------------------------
W="$HOME/.bittensor/wallets/miner"
if [[ -f "$W/hotkeys/yanez_hotkey" && -f "$W/coldkeypub.txt" ]]; then
  chmod 700 "$HOME/.bittensor" "$W" "$W/hotkeys"; chmod 600 "$W/hotkeys/yanez_hotkey"
  ok "wallet miner/yanez_hotkey present"
  "$REPO/miner_env/bin/python" - <<'PY' || true
import bittensor as bt
w = bt.Wallet(name="miner", hotkey="yanez_hotkey")
st = bt.Subtensor(network="finney")
hk = w.hotkey.ss58_address
uid = st.get_uid_for_hotkey_on_subnet(hk, 54)
print(f"hotkey {hk} -> uid on SN54: {uid}  (expected 173)")
PY
else
  warn "Wallet files missing. Copy from your other machine into WSL:"
  warn "  $W/coldkeypub.txt   and   $W/hotkeys/yanez_hotkey"
fi

echo
ok "Setup finished. Next: put HF_TOKEN in $REPO/.miner_env_vars, copy wallet, then:  cd $REPO && ./start_miner.sh"
