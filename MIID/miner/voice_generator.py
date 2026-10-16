# MIID/miner/voice_generator.py
#
# Voice-clone hook for miners.
#
# generate_voice_clone() hands the reference WAV + prompt to a long-lived CPU
# worker (MIID/miner/voice_worker.py) running in a SEPARATE venv
# (MIID_VOICE_PYTHON, default /home/k2/voice_env/bin/python) over a Unix
# socket. The miner process never imports torch/chatterbox for voice, never
# touches CUDA, and any failure/timeout returns None so images are unaffected.
#
# Env knobs:
#   MIID_VOICE_ENABLE=0        disable voice entirely (returns None)
#   MIID_VOICE_PYTHON          python of the voice venv
#   MIID_VOICE_SOCK            worker socket path
#   MIID_VOICE_TIMEOUT         seconds per request (default 240)
#   MIID_VOICE_THREADS         CPU threads for the worker (default 8)
#   MIID_VOICE_SAVE_REFS=1     keep validator reference WAVs for offline tuning

import base64
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional

import bittensor as bt

_HERE = Path(__file__).resolve().parent
_WORKER = _HERE / "voice_worker.py"
_VOICE_PY = os.environ.get("MIID_VOICE_PYTHON", "/home/k2/voice_env/bin/python")
_SOCK = os.environ.get("MIID_VOICE_SOCK", "/home/k2/MIID-subnet/.voice_worker.sock")
_TIMEOUT = float(os.environ.get("MIID_VOICE_TIMEOUT", "240"))
_LOAD_WAIT = float(os.environ.get("MIID_VOICE_LOAD_WAIT", "180"))
_LOG = os.environ.get("MIID_VOICE_LOG", str(_HERE.parent.parent / "voice_worker.log"))
_spawn_lock = threading.Lock()
_req_lock = threading.Lock()  # worker is serial; queue here instead of piling on the socket


def decode_base_voice(base64_voice: str) -> bytes:
    """Decode a base64-encoded WAV into raw bytes."""
    return base64.b64decode(base64_voice)


def _rpc(payload: dict, timeout: float) -> Optional[dict]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(_SOCK)
        s.sendall((json.dumps(payload) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode()) if buf else None
    finally:
        s.close()


def _ping() -> bool:
    try:
        r = _rpc({"op": "ping"}, 3)
        return bool(r and r.get("pong"))
    except Exception:
        return False


def ensure_worker(wait: float = _LOAD_WAIT) -> bool:
    """Start the CPU voice worker if it is not already serving. Safe to call often."""
    if _ping():
        return True
    with _spawn_lock:
        if _ping():
            return True
        if not (os.path.exists(_VOICE_PY) and _WORKER.exists()):
            bt.logging.warning(f"Voice: worker unavailable ({_VOICE_PY} / {_WORKER})")
            return False
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["MIID_VOICE_SOCK"] = _SOCK
        env.pop("PYTHONPATH", None)
        logf = open(_LOG, "ab")
        subprocess.Popen(
            [_VOICE_PY, str(_WORKER)],
            stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env=env, start_new_session=True, close_fds=True,
        )
        bt.logging.info("Voice: started CPU voice worker, waiting for model load")
        t = time.time()
        while time.time() - t < wait:
            time.sleep(2)
            if _ping():
                bt.logging.info(f"Voice: worker ready after {time.time()-t:.0f}s")
                return True
        bt.logging.warning("Voice: worker did not become ready in time")
        return False


def prewarm_async() -> None:
    """Kick off worker start in the background (call at miner startup)."""
    if os.environ.get("MIID_VOICE_ENABLE", "1") == "0":
        return
    threading.Thread(target=ensure_worker, daemon=True).start()


def generate_voice_clone(
    base_wav_bytes: bytes,
    target_words: List[str],
    language: str,
    target_text: str = "",
) -> Optional[bytes]:
    """Generate a voice-cloned WAV (16 kHz mono PCM16) speaking the target prompt.

    Returns WAV bytes, or None on any failure/timeout.
    """
    if os.environ.get("MIID_VOICE_ENABLE", "1") == "0":
        return None
    prompt = (target_text or " ".join(target_words or [])).strip()
    words = list(target_words or []) or prompt.split()
    if not base_wav_bytes or not words:
        return None
    t0 = time.time()
    tmpdir = tempfile.mkdtemp(prefix="miid_voice_")
    ref_path = os.path.join(tmpdir, "ref.wav")
    out_path = os.path.join(tmpdir, "out.wav")
    try:
        with open(ref_path, "wb") as f:
            f.write(base_wav_bytes)
        if os.environ.get("MIID_VOICE_SAVE_REFS", "1") == "1":
            try:
                store = Path(os.environ.get("MIID_LOCAL_STORAGE", "/tmp/miid_submissions")) / "voice_refs"
                store.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha1(base_wav_bytes).hexdigest()[:12]
                p = store / f"{language}_{h}.wav"
                if not p.exists() and len(list(store.glob("*.wav"))) < 200:
                    p.write_bytes(base_wav_bytes)
                with open(store / "requests.jsonl", "a") as f:
                    f.write(json.dumps({"t": int(t0), "lang": language, "ref": p.name,
                                        "words": words}) + "\n")
            except Exception:
                pass
        if not ensure_worker():
            return None
        remaining = _TIMEOUT - (time.time() - t0)
        if not _req_lock.acquire(timeout=max(1.0, remaining)):
            bt.logging.warning("Voice: worker busy past timeout, skipping")
            return None
        try:
            remaining = _TIMEOUT - (time.time() - t0)
            if remaining < 30:
                return None
            resp = _rpc({"ref_path": ref_path, "out_path": out_path, "words": words,
                         "text": prompt, "lang": language, "budget_s": remaining - 15},
                        timeout=remaining)
        finally:
            _req_lock.release()
        if not resp or not resp.get("ok"):
            bt.logging.warning(f"Voice: worker failed: {(resp or {}).get('error')}")
            return None
        best = resp.get("best", {})
        bt.logging.info(
            f"Voice: clone ok lang={language} {time.time()-t0:.1f}s sim={best.get('sim')} "
            f"word_acc={best.get('word_acc')} window_acc={best.get('window_acc')} "
            f"layout={best.get('layout')} prompt={prompt!r}"
        )
        with open(out_path, "rb") as f:
            data = f.read()
        return data if len(data) > 1000 else None
    except Exception as e:
        bt.logging.warning(f"Voice: generate_voice_clone error: {type(e).__name__}: {e}")
        return None
    finally:
        for p in (ref_path, out_path):
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass


def hash_voice_bytes(wav_bytes: bytes) -> str:
    """SHA256 hex digest of WAV bytes (same role as image_hash)."""
    return hashlib.sha256(wav_bytes).hexdigest()
