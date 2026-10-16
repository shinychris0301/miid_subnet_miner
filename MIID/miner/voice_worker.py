#!/usr/bin/env python3
"""SN54 voice-clone worker (runs in the isolated /home/k2/voice_env venv, CPU only).

Long-lived process that keeps Chatterbox Multilingual + ECAPA + faster-whisper
loaded and serves requests over a Unix socket (one JSON line in, one out).
The miner never imports torch/chatterbox; it only talks to this socket.

Output follows the validator's karaoke layout (MIID/validator/voice_words.py):
16 kHz mono PCM16, 1 s lead-in, then one token per 2 s window.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPU
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import io
import json
import socket
import sys
import time
import traceback
import unicodedata

import numpy as np

SR_OUT = 16_000
LEAD_IN_S = 1.0
SLOT_S = 2.0
SOCK = os.environ.get("MIID_VOICE_SOCK", "/home/k2/MIID-subnet/.voice_worker.sock")
THREADS = int(os.environ.get("MIID_VOICE_THREADS", "8"))
N_CAND = int(os.environ.get("MIID_VOICE_CANDIDATES", "2"))
WHISPER_SIZE = os.environ.get("MIID_VOICE_ASR", "small")
ES_FIX = {"jardin": "jardín", "rio": "río"}

_M = {}


def log(msg):
    print(f"[voice_worker {time.strftime('%H:%M:%S')}] {msg}", flush=True)


NUM_WORDS = {
    "en": ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
    "es": ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"],
}
_LANG = {"cur": "en"}


def norm(w):
    w = unicodedata.normalize("NFKD", w.lower())
    w = "".join(c for c in w if not unicodedata.combining(c))
    w = "".join(c for c in w if c.isalnum())
    if w.isdigit() and len(w) == 1:
        w = NUM_WORDS.get(_LANG["cur"], NUM_WORDS["en"])[int(w)]
    elif w == "un" and _LANG["cur"] == "es":
        w = "uno"
    return w


def load():
    import torch
    torch.set_num_threads(THREADS)
    t = time.time()
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    ckpt = os.environ.get("MIID_VOICE_CKPT", "/home/k2/voice_models/chatterbox")
    if os.path.exists(os.path.join(ckpt, "t3_mtl23ls_v2.safetensors")):
        _M["tts"] = ChatterboxMultilingualTTS.from_local(ckpt, device="cpu")
    else:
        _M["tts"] = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    from speechbrain.inference.speaker import EncoderClassifier
    _M["ecapa"] = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=os.path.expanduser("~/.cache/huggingface/speechbrain_ecapa"),
        run_opts={"device": "cpu"},
    )
    from faster_whisper import WhisperModel
    _M["asr"] = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8", cpu_threads=THREADS)
    assert not torch.cuda.is_available()
    log(f"models loaded in {time.time()-t:.1f}s (threads={THREADS})")


def load_ref(path):
    import librosa
    wav, sr = librosa.load(path, sr=None, mono=True)
    wav, _ = librosa.effects.trim(wav, top_db=35)
    # Collapse long internal pauses so the 6 s / 10 s conditioning windows are mostly speech.
    iv = librosa.effects.split(wav, top_db=35)
    if len(iv):
        gap = int(0.15 * sr)
        parts = []
        for a, b in iv:
            parts.append(wav[a:b])
            parts.append(np.zeros(gap, dtype=wav.dtype))
        wav = np.concatenate(parts)
    return wav.astype(np.float32), sr


def ecapa_sim(a16, b16):
    import torch
    enc = _M["ecapa"]
    with torch.no_grad():
        ea = enc.encode_batch(torch.from_numpy(a16).unsqueeze(0)).squeeze()
        eb = enc.encode_batch(torch.from_numpy(b16).unsqueeze(0)).squeeze()
    return float(torch.nn.functional.cosine_similarity(ea, eb, dim=0))


def asr_words(wav16, lang):
    _LANG["cur"] = lang
    segs, _ = _M["asr"].transcribe(wav16, language=lang, word_timestamps=True,
                                   beam_size=5, vad_filter=False,
                                   condition_on_previous_text=False)
    out = []
    for s in segs:
        for w in (s.words or []):
            raw = "".join(c for c in w.word if c.isalnum())
            if raw.isdigit() and len(raw) > 1:
                step = (float(w.end) - float(w.start)) / len(raw)
                for j, d in enumerate(raw):
                    out.append((norm(d), float(w.start) + j * step, float(w.start) + (j + 1) * step))
            else:
                out.append((norm(w.word), float(w.start), float(w.end)))
    return [w for w in out if w[0]]


def word_acc(hyp, target):
    tgt = [norm(t) for t in target]
    hyp = list(hyp)
    hit = 0
    for t in tgt:
        if t in hyp:
            hit += 1
            hyp.remove(t)
    return hit / max(1, len(tgt))


def slot_layout(gen16, words16, n):
    """Place each recognised word into its 2 s karaoke window. Returns None if alignment fails."""
    if len(words16) != n:
        return None
    total = int((LEAD_IN_S + n * SLOT_S) * SR_OUT)
    out = np.zeros(total, dtype=np.float32)
    pad = int(0.06 * SR_OUT)
    for i, (_, s, e) in enumerate(words16):
        a = max(0, int(s * SR_OUT) - pad)
        b = min(len(gen16), int(e * SR_OUT) + pad)
        seg = gen16[a:b].copy()
        maxlen = int(SLOT_S * SR_OUT * 0.9)
        seg = seg[:maxlen]
        f = min(len(seg) // 4, int(0.01 * SR_OUT))
        if f > 0:
            seg[:f] *= np.linspace(0, 1, f)
            seg[-f:] *= np.linspace(1, 0, f)
        start = int((LEAD_IN_S + i * SLOT_S) * SR_OUT) + (int(SLOT_S * SR_OUT) - len(seg)) // 2
        out[start:start + len(seg)] = seg
    return out


def to_wav_bytes(wav16):
    import soundfile as sf
    peak = float(np.max(np.abs(wav16))) or 1.0
    wav16 = (wav16 / peak * 0.89).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav16, SR_OUT, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def generate(req):
    import librosa
    import soundfile as sf
    import torch
    t0 = time.time()
    deadline = t0 + float(req.get("budget_s", 150))
    lang = "es" if str(req.get("lang", "en")).lower().startswith("es") else "en"
    _LANG["cur"] = lang
    words = [w for w in (req.get("words") or []) if w] or str(req.get("text", "")).split()
    if not words:
        return {"ok": False, "error": "no words"}
    spoken = [ES_FIX.get(w.lower(), w) if lang == "es" else w for w in words]
    text = ", ".join(spoken) + "."

    ref, rsr = load_ref(req["ref_path"])
    ref16 = librosa.resample(ref, orig_sr=rsr, target_sr=SR_OUT) if rsr != SR_OUT else ref
    tmp_ref = req["out_path"] + ".ref.wav"
    sf.write(tmp_ref, ref, rsr)
    tts = _M["tts"]
    tts.prepare_conditionals(tmp_ref, exaggeration=float(req.get("exaggeration", 0.5)))
    t_prep = time.time() - t0

    best = None
    tries = []
    for k in range(max(1, int(req.get("candidates", N_CAND)))):
        if k > 0 and (time.time() + (tries[-1]["gen_s"] * 1.3)) > deadline:
            break
        tg = time.time()
        torch.manual_seed(1234 + k)
        with torch.inference_mode():
            wav = tts.generate(text, language_id=lang,
                               cfg_weight=float(req.get("cfg_weight", 0.5)),
                               exaggeration=float(req.get("exaggeration", 0.5)),
                               temperature=float(req.get("temperature", 0.7)))
        gen = wav.squeeze(0).cpu().numpy().astype(np.float32)
        gen16 = librosa.resample(gen, orig_sr=tts.sr, target_sr=SR_OUT)
        gen_s = time.time() - tg
        hyp = asr_words(gen16, lang)
        acc_raw = word_acc([h[0] for h in hyp], words)
        laid = slot_layout(gen16, hyp, len(words)) if acc_raw >= 0.99 else None
        if laid is None:
            # fallback: continuous speech after the 1 s lead-in, padded to the full karaoke length
            total = int((LEAD_IN_S + len(words) * SLOT_S) * SR_OUT)
            laid = np.zeros(max(total, int(LEAD_IN_S * SR_OUT) + len(gen16)), dtype=np.float32)
            laid[int(LEAD_IN_S * SR_OUT):int(LEAD_IN_S * SR_OUT) + len(gen16)] = gen16
            layout = "continuous"
        else:
            layout = "slots"
        sim = ecapa_sim(ref16, laid)
        # per-window ASR check of the final layout (what a karaoke grader would see)
        win_hits = 0
        if layout == "slots":
            # one ASR pass over the final layout: a word counts if it is heard
            # with its centre inside its own 2 s karaoke window
            lh = asr_words(laid, lang)
            for i, w in enumerate(words):
                lo = LEAD_IN_S + i * SLOT_S
                hi = lo + SLOT_S
                win_hits += int(any(h[0] == norm(w) and lo <= (h[1] + h[2]) / 2 <= hi for h in lh))
        win_acc = win_hits / len(words)
        score = sim + 0.5 * acc_raw + 0.3 * win_acc
        info = {"k": k, "gen_s": round(gen_s, 1), "sim": round(sim, 4), "word_acc": round(acc_raw, 3),
                "window_acc": round(win_acc, 3), "layout": layout, "score": round(score, 4),
                "hyp": " ".join(h[0] for h in hyp)}
        tries.append(info)
        if best is None or score > best[0]:
            best = (score, laid, info)
        if acc_raw >= 0.99 and win_acc >= 0.99 and sim >= 0.55:
            break
    data = to_wav_bytes(best[1])
    with open(req["out_path"], "wb") as f:
        f.write(data)
    try:
        os.remove(tmp_ref)
    except OSError:
        pass
    return {"ok": True, "out_path": req["out_path"], "best": best[2], "tries": tries,
            "prep_s": round(t_prep, 1), "total_s": round(time.time() - t0, 1), "text": text}


def serve():
    load()
    if os.path.exists(SOCK):
        os.remove(SOCK)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK)
    os.chmod(SOCK, 0o600)
    srv.listen(8)
    log(f"listening on {SOCK}")
    while True:
        conn, _ = srv.accept()
        with conn:
            try:
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                req = json.loads(buf.decode() or "{}")
                if req.get("op") == "ping":
                    resp = {"ok": True, "pong": True, "pid": os.getpid()}
                else:
                    resp = generate(req)
                    log(f"done lang={req.get('lang')} total={resp.get('total_s')}s best={resp.get('best')}")
            except Exception as e:
                resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                log(traceback.format_exc())
            try:
                conn.sendall((json.dumps(resp) + "\n").encode())
            except OSError:
                pass


if __name__ == "__main__":
    serve()
