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
import itertools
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
# 2026-10-29: a clip that would start with less than this left is skipped so the
# serial worker is free for the next request (a clip takes ~200 s p50).
_MIN_CLIP_S = float(os.environ.get("MIID_VOICE_MIN_CLIP_S", "90"))
# 2026-10-29 voice queue: earliest deadline first, and a running clip's optional
# work (extra candidates, similarity re-rolls, whole-clip repair) must leave each
# queued clip its estimated time. Live 10:52-11:03: four requests in 11 min, one
# clip ran 819 s while Yuma's 545 s request waited behind it.
_EST_CLIP_S = {
    "en": float(os.environ.get("MIID_VOICE_EST_CLIP_EN", "150")),
    "es": float(os.environ.get("MIID_VOICE_EST_CLIP_ES", "240")),
}
_EDF = os.environ.get("MIID_VOICE_EDF", "1").strip().lower() not in ("0", "false", "no")
_gate = threading.Condition()
_gate_state = {"busy": False}
_gate_wait = {}  # (deadline_ts, seq) -> language of every clip waiting for the worker
_gate_seq = itertools.count()


def _lang_key(language) -> str:
    return "es" if str(language or "").lower().startswith("es") else "en"


def _est_clip(language) -> float:
    return _EST_CLIP_S.get(_lang_key(language), 200.0)


def _min_start(language) -> float:
    """Below this much time left a clip cannot realistically finish: don't start it."""
    return max(30.0, _MIN_CLIP_S, 0.6 * _est_clip(language))


def _gate_acquire(end_ts: float, language) -> bool:
    """Wait for the worker; earliest deadline goes first, hopeless waiters drop out."""
    key = (float(end_ts), next(_gate_seq))
    with _gate:
        _gate_wait[key] = _lang_key(language)
        try:
            while True:
                left = end_ts - time.time()
                if left < _min_start(language):
                    return False
                first = min(_gate_wait) if _EDF else key
                if not _gate_state["busy"] and first == key:
                    _gate_state["busy"] = True
                    return True
                _gate.wait(timeout=min(5.0, max(0.1, left)))
        finally:
            _gate_wait.pop(key, None)
            _gate.notify_all()


def _gate_release() -> None:
    with _gate:
        _gate_state["busy"] = False
        _gate.notify_all()


def _optional_end(end_ts: float) -> float:
    """Latest time optional work may run so every queued clip keeps its estimate."""
    with _gate:
        waiting = sorted(_gate_wait.items())
    need, opt = 0.0, float(end_ts)
    for (deadline, _seq), lang in waiting:
        need += _EST_CLIP_S.get(lang, 200.0)
        opt = min(opt, deadline - need)
    return opt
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


def _worker_process_alive() -> bool:
    """True if any voice_worker.py process exists (serving, loading or busy)."""
    try:
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    if b"voice_worker.py" in f.read():
                        return True
            except OSError:
                continue
    except OSError:
        pass
    return False


def _wait_for_ping(wait: float) -> bool:
    t = time.time()
    while time.time() - t < wait:
        if _ping():
            return True
        time.sleep(2)
    return False


def ensure_worker(wait: float = _LOAD_WAIT) -> bool:
    """Start the CPU voice worker if it is not already serving. Safe to call often.

    Never spawns a second worker while one process exists: a worker that does not
    answer yet is loading, and replacing it orphaned the old one (2026-10-21:
    13 workers x 4.7 GB exhausted RAM and swap).
    """
    if _ping():
        return True
    with _spawn_lock:
        if _ping():
            return True
        if _worker_process_alive():
            if _wait_for_ping(wait):
                return True
            bt.logging.warning("Voice: worker process exists but is not answering; not spawning another")
            return False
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
    deadline_ts: Optional[float] = None,
    fullfix: bool = False,
) -> Optional[bytes]:
    """Generate a voice-cloned WAV (16 kHz mono PCM16) speaking the target prompt.

    deadline_ts: wall-clock time by which the clip must be back (the request's
    own deadline minus upload time). Without it the old fixed MIID_VOICE_TIMEOUT
    from call time applies. fullfix: ask the worker to repair the joined clip.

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
        # 2026-10-29: budget against the request's own deadline. The fixed
        # _TIMEOUT counted from here let clips queued behind the serial worker
        # time out (22 of 423 voice slots empty since 10-26) while their request
        # still had hundreds of seconds left.
        end_ts = float(deadline_ts) if deadline_ts else t0 + _TIMEOUT
        if not _gate_acquire(end_ts, language):
            bt.logging.warning(
                f"Voice: only {end_ts - time.time():.0f}s left after "
                f"{time.time() - t0:.0f}s queue; skipping clip"
            )
            return None
        try:
            waited = time.time() - t0
            remaining = end_ts - time.time()
            if remaining < _min_start(language):
                bt.logging.warning(
                    f"Voice: only {remaining:.0f}s left after {waited:.0f}s queue; skipping clip"
                )
                return None
            opt_budget = max(0.0, min(end_ts, _optional_end(end_ts)) - time.time() - 15)
            resp = _rpc({"ref_path": ref_path, "out_path": out_path, "words": words,
                         "text": prompt, "lang": language, "budget_s": remaining - 15,
                         "opt_budget_s": opt_budget, "fullfix": bool(fullfix)},
                        timeout=remaining)
        finally:
            _gate_release()
        if not resp or not resp.get("ok"):
            bt.logging.warning(f"Voice: worker failed: {(resp or {}).get('error')}")
            return None
        best = resp.get("best", {})
        bt.logging.info(
            f"Voice: clone ok lang={language} {time.time()-t0:.1f}s sim={best.get('sim')} "
            f"word_acc={best.get('word_acc')} window_acc={best.get('window_acc')} "
            f"layout={best.get('layout')} fullfix={best.get('fullfix')} "
            f"acc_first={best.get('acc_first')} queue={waited:.0f}s "
            f"opt_budget={opt_budget:.0f}s prompt={prompt!r}"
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
