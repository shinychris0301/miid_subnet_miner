#!/usr/bin/env python3
"""SN54 voice-clone worker (runs in the isolated /home/k2/voice_env venv, CPU only).

Long-lived process that keeps Chatterbox Multilingual + ECAPA + faster-whisper
loaded and serves requests over a Unix socket (one JSON line in, one out).
The miner never imports torch/chatterbox; it only talks to this socket.

Output: 16 kHz mono PCM16, natural pace (upstream voice_words.py, 2026-10-17:
"Clip length is not prescribed"). The prompt carries the miner hotkey's first and
last 4 characters as single tokens; they are spoken by letter name so ASR can
match them individually.

Similarity levers (target: SpeechBrain ECAPA cosine > 0.6 vs the reference):
  - conditioning built from the reference's most speaker-typical speech chunks
    (Chatterbox otherwise uses only the first 6 s / 10 s, silence and noise included)
  - long-term spectrum + loudness matched to the reference (kept only if ECAPA improves)
  - several varied candidates within the time budget, best by sim + word accuracy
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never touch the GPU
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import io
import json
import socket
import sys
import threading
import time
import traceback
import unicodedata

import numpy as np

SR_OUT = 16_000
EDGE_S = 0.3  # silence kept before/after speech
SOCK = os.environ.get("MIID_VOICE_SOCK", "/home/k2/MIID-subnet/.voice_worker.sock")
THREADS = int(os.environ.get("MIID_VOICE_THREADS", "8"))
N_CAND = int(os.environ.get("MIID_VOICE_CANDIDATES", "3"))
WHISPER_SIZE = os.environ.get("MIID_VOICE_ASR", "small")
COND_S = float(os.environ.get("MIID_VOICE_COND_S", "10"))
ES_FIX = {"jardin": "jardín", "rio": "río"}

# Spoken letter names (what a person says when reading a hotkey character).
LETTER_SAY = {
    "en": {"A": "ay", "B": "bee", "C": "see", "D": "dee", "E": "ee", "F": "eff", "G": "gee",
           "H": "aitch", "I": "eye", "J": "jay", "K": "kay", "L": "el", "M": "em", "N": "en",
           "O": "oh", "P": "pee", "Q": "cue", "R": "ar", "S": "ess", "T": "tee", "U": "you",
           "V": "vee", "W": "double you", "X": "ex", "Y": "why", "Z": "zee"},
    "es": {"A": "a", "B": "be", "C": "ce", "D": "de", "E": "e", "F": "efe", "G": "ge",
           "H": "hache", "I": "i", "J": "jota", "K": "ka", "L": "ele", "M": "eme", "N": "ene",
           "O": "o", "P": "pe", "Q": "cu", "R": "erre", "S": "ese", "T": "te", "U": "u",
           "V": "uve", "W": "uve doble", "X": "equis", "Y": "ye", "Z": "zeta"},
}
# What ASR may write for a spoken letter -> the letter (scoring only).
LETTER_HEARD = {
    "en": {"ay": "a", "bee": "b", "be": "b", "see": "c", "sea": "c", "dee": "d", "ee": "e",
           "eff": "f", "gee": "g", "aitch": "h", "eitch": "h", "haitch": "h", "eye": "i",
           "jay": "j", "kay": "k", "el": "l", "em": "m", "en": "n", "oh": "o", "pee": "p",
           "cue": "q", "queue": "q", "ar": "r", "are": "r", "ess": "s", "tee": "t", "tea": "t",
           "you": "u", "vee": "v", "doubleyou": "w", "ex": "x", "why": "y", "zee": "z", "zed": "z",
           # 2026-10-26: ASR spellings seen for spoken hotkey letters (A/N/H/K/D were the
           # most often "missed" tokens; many were transcription variants, not silence).
           "age": "h", "each": "h", "aich": "h", "hey": "a", "eh": "a", "and": "n", "an": "n",
           "the": "d", "di": "d", "okay": "k", "ok": "k", "kai": "k", "gi": "g", "pea": "p",
           "pi": "p", "bi": "b", "vi": "v", "si": "c", "ti": "t", "wye": "y", "zi": "z"},
    "es": {"be": "b", "ce": "c", "de": "d", "efe": "f", "ge": "g", "hache": "h", "jota": "j",
           "ka": "k", "ca": "k", "ele": "l", "eme": "m", "ene": "n", "pe": "p", "cu": "q",
           "ache": "h", "ku": "q",
           "erre": "r", "ere": "r", "ese": "s", "te": "t", "uve": "v", "ve": "v",
           "equis": "x", "ye": "y", "zeta": "z"},
}
# Candidate settings tried in order while the budget allows.
CANDIDATE_PARAMS = [
    {"cfg_weight": 0.5, "exaggeration": 0.5, "temperature": 0.7},
    {"cfg_weight": 0.3, "exaggeration": 0.5, "temperature": 0.8},
    {"cfg_weight": 0.5, "exaggeration": 0.65, "temperature": 0.75},
]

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


# ASR homophones of the digit words (scoring only; the audio says the digit).
DIGIT_HEARD = {
    "en": {"for": "four", "fore": "four", "to": "two", "too": "two", "won": "one",
           "ate": "eight", "tree": "three", "free": "three", "sics": "six"},
    "es": {"sinco": "cinco", "cuatro": "cuatro"},
}


def norm_heard(w):
    """norm() for ASR output: letter names ("dee", "hache") count as the letter."""
    n = norm(w)
    lang = _LANG["cur"]
    n = DIGIT_HEARD.get(lang, {}).get(n, n)
    return LETTER_HEARD.get(lang, {}).get(n, n)


def spoken_text(words, lang):
    """Text for the TTS: hotkey characters by name, each as its own short sentence."""
    out = []
    for w in words:
        if len(w) == 1 and w.isalpha():
            out.append((LETTER_SAY[lang].get(w.upper(), w), True))
        elif len(w) == 1 and w.isdigit():
            out.append((NUM_WORDS[lang][int(w)], True))
        else:
            out.append((ES_FIX.get(w.lower(), w) if lang == "es" else w, False))
    parts = []
    for i, (tok, single) in enumerate(out):
        nxt_single = i + 1 < len(out) and out[i + 1][1]
        sep = "." if (single or nxt_single) else ","
        parts.append(tok.capitalize() if (i == 0 or parts and parts[-1].endswith(".")) else tok)
        parts[-1] += sep
    return " ".join(parts)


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
            # "5d", "123", "DHK": short runs of characters -> one token per character
            split = (raw.isdigit() and len(raw) > 1) or (
                1 < len(raw) <= 4 and raw.isalnum() and (raw.isupper() or any(c.isdigit() for c in raw))
                and norm_heard(raw) == norm(raw)
            ) or (
                # 2026-10-26: "hk", "dhk" - lowercase vowel-less runs are spelled letters
                2 <= len(raw) <= 4 and raw.isalpha()
                and not any(c in "aeiouyáéíóúü" for c in raw.lower())
            )
            if split:
                step = (float(w.end) - float(w.start)) / len(raw)
                for j, d in enumerate(raw):
                    out.append((norm(d), float(w.start) + j * step, float(w.start) + (j + 1) * step))
            else:
                out.append((norm_heard(w.word), float(w.start), float(w.end)))
    return [w for w in out if w[0]]


def conditioning_clip(ref, sr):
    """~COND_S of the reference's most speaker-typical speech, best chunks first.

    Chatterbox conditions on the first 6 s (T3 prompt) / 10 s (S3Gen) of the
    file it is given; feeding it the chunks closest to the speaker's ECAPA
    centroid keeps silence, noise and atypical phrases out of the identity.
    """
    import librosa
    import torch
    if COND_S <= 0:  # A/B switch: Chatterbox default (first 6 s / 10 s of the file)
        return ref
    iv = librosa.effects.split(ref, top_db=30)
    chunks = []
    for a, b in iv:
        seg = ref[a:b]
        step = int(2.5 * sr)
        for s in range(0, len(seg), step):
            c = seg[s:s + step]
            if len(c) >= int(0.8 * sr):
                chunks.append(c)
    if len(chunks) < 3:
        return ref
    enc = _M["ecapa"]
    embs = []
    with torch.no_grad():
        for c in chunks:
            c16 = librosa.resample(c, orig_sr=sr, target_sr=SR_OUT) if sr != SR_OUT else c
            e = enc.encode_batch(torch.from_numpy(c16.astype(np.float32)).unsqueeze(0)).squeeze()
            embs.append(torch.nn.functional.normalize(e, dim=0))
    E = torch.stack(embs)
    centroid = torch.nn.functional.normalize(E.mean(0), dim=0)
    order = torch.argsort(E @ centroid, descending=True).tolist()
    picked, total = [], 0
    gap = np.zeros(int(0.12 * sr), dtype=np.float32)
    for i in order:
        picked.append(chunks[i])
        picked.append(gap)
        total += len(chunks[i])
        if total >= COND_S * sr:
            break
    return np.concatenate(picked).astype(np.float32)


def match_channel(gen16, ref16):
    """Match long-term spectrum (+/-12 dB, smoothed) and speech loudness to the reference."""
    import librosa
    nfft, hop = 1024, 256

    def speech_ltas(x):
        S = np.abs(librosa.stft(x, n_fft=nfft, hop_length=hop)) ** 2
        e = S.sum(0)
        keep = e > np.percentile(e, 40)  # voiced/active frames only
        return S[:, keep].mean(1) + 1e-10

    g = speech_ltas(gen16)
    r = speech_ltas(ref16)
    gain_db = 10 * np.log10(r / g)
    k = np.ones(15) / 15
    gain_db = np.convolve(np.pad(gain_db, 7, mode="edge"), k, mode="valid")
    gain = 10 ** (np.clip(gain_db - np.median(gain_db), -12, 12) / 20)
    D = librosa.stft(gen16, n_fft=nfft, hop_length=hop)
    out = librosa.istft(D * gain[:, None], hop_length=hop, length=len(gen16)).astype(np.float32)

    def active_rms(x):
        fr = librosa.feature.rms(y=x, frame_length=1024, hop_length=256)[0]
        return float(np.sqrt(np.mean(fr[fr > np.percentile(fr, 50)] ** 2)) + 1e-9)

    out *= active_rms(ref16) / active_rms(out)
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out *= 0.98 / peak
    return out


def word_acc(hyp, target):
    tgt = [norm(t) for t in target]
    hyp = list(hyp)
    hit = 0
    for t in tgt:
        if t in hyp:
            hit += 1
            hyp.remove(t)
    return hit / max(1, len(tgt))


def ordered_acc(hyp, target):
    """Fraction of target tokens heard IN ORDER (longest common subsequence)."""
    tgt = [norm(t) for t in target]
    hyp = list(hyp)
    n, m = len(tgt), len(hyp)
    if not n:
        return 0.0
    prev = [0] * (m + 1)
    for i in range(n):
        cur = [0] * (m + 1)
        for j in range(m):
            cur[j + 1] = prev[j] + 1 if tgt[i] == hyp[j] else max(prev[j + 1], cur[j])
        prev = cur
    return prev[m] / n


def to_wav_bytes(wav16):
    import soundfile as sf
    peak = float(np.max(np.abs(wav16))) or 1.0
    if peak > 0.98:  # only prevent clipping; level was matched to the reference
        wav16 = wav16 / peak * 0.98
    wav16 = wav16.astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav16, SR_OUT, format="WAV", subtype="PCM_16")
    return buf.getvalue()


SIM_STOP = float(os.environ.get("MIID_VOICE_SIM_STOP", "0.70"))
SEG_GAP_S = float(os.environ.get("MIID_VOICE_SEG_GAP_S", "0.25"))
SEGMENTED = os.environ.get("MIID_VOICE_SEGMENTED", "1") not in ("0", "false", "no")
# 2026-10-29 whole-clip repair (requests with "fullfix": true). Since 10-26,
# 135 of 423 clips lost a token in the JOINED clip (es 42 %, en 21 %); 62 of
# them had every segment verified on its own. Re-check the joined clip, try
# wider pauses (no TTS), then re-roll the segment that lost tokens while the
# request budget allows. Never accept a repair below FIX_SIM_MIN similarity.
FIX_GAPS = [float(x) for x in os.environ.get("MIID_VOICE_FIX_GAPS", "0.45,0.7").split(",") if x.strip()]
FIX_MAX = int(os.environ.get("MIID_VOICE_FIX_MAX", "3"))
FIX_SIM_MIN = float(os.environ.get("MIID_VOICE_FIX_SIM_MIN", "0.62"))


def _segments(words):
    """Consecutive single-character tokens (hotkey chars) vs passcode words."""
    segs = []
    for w in words:
        is_char = len(w) == 1 and w.isalnum()
        if segs and segs[-1][1] == is_char:
            segs[-1][0].append(w)
        else:
            segs.append([[w], is_char])
    return [(toks, is_char) for toks, is_char in segs]


def _tts(text, lang, p, seed):
    import librosa
    import torch
    tts = _M["tts"]
    torch.manual_seed(seed)
    with torch.inference_mode():
        wav = tts.generate(text, language_id=lang, cfg_weight=p["cfg_weight"],
                           exaggeration=p["exaggeration"], temperature=p["temperature"])
    gen = wav.squeeze(0).cpu().numpy().astype(np.float32)
    gen16 = librosa.resample(gen, orig_sr=tts.sr, target_sr=SR_OUT)
    gen16, _ = librosa.effects.trim(gen16, top_db=40)
    return gen16


def generate(req):
    """Segmented clone (2026-10-26).

    235 of 648 live clones dropped at least one token and 271 of the misses
    were hotkey letters, which are the validator's per-miner identifier. The
    hotkey prefix, the passcode words and the hotkey suffix are synthesized as
    separate short utterances; each is verified by ORDERED ASR and only the
    segment that missed a token is regenerated. The pieces are joined with
    short pauses, then the SpeechBrain ECAPA check runs on the whole clip and
    the longest segment is re-rolled with other settings while sim < SIM_STOP.
    """
    if not SEGMENTED:
        return generate_legacy(req)
    import librosa
    import soundfile as sf
    t0 = time.time()
    deadline = t0 + float(req.get("budget_s", 150))
    # Optional work (extra candidates, similarity re-rolls, whole-clip repair)
    # stops at opt_deadline so queued clips keep their time (2026-10-29).
    opt_deadline = min(deadline, t0 + float(req.get("opt_budget_s", req.get("budget_s", 150))))
    lang = "es" if str(req.get("lang", "en")).lower().startswith("es") else "en"
    _LANG["cur"] = lang
    words = [w for w in (req.get("words") or []) if w] or str(req.get("text", "")).split()
    if not words:
        return {"ok": False, "error": "no words"}
    ref, rsr = load_ref(req["ref_path"])
    ref16 = librosa.resample(ref, orig_sr=rsr, target_sr=SR_OUT) if rsr != SR_OUT else ref
    tmp_ref = req["out_path"] + ".ref.wav"
    sf.write(tmp_ref, conditioning_clip(ref, rsr), rsr)
    _M["tts"].prepare_conditionals(tmp_ref, exaggeration=0.5)
    t_prep = time.time() - t0

    segs = _segments(words)
    n_params = len(CANDIDATE_PARAMS)
    rate = [None]  # TTS seconds per token, learned from the first call
    tries = []

    def have_time(n_tok):
        return time.time() + (rate[0] or 8.0) * n_tok * 1.3 <= opt_deadline

    def synth(toks, k, seed):
        tg = time.time()
        a = _tts(spoken_text(toks, lang), lang, CANDIDATE_PARAMS[k], seed)
        dt = time.time() - tg
        per = dt / max(1, len(toks))
        rate[0] = per if rate[0] is None else 0.7 * rate[0] + 0.3 * per
        hyp = [h[0] for h in asr_words(a, lang)]
        acc = ordered_acc(hyp, toks)
        tries.append({"seg": " ".join(toks)[:40], "k": k, "gen_s": round(dt, 1),
                      "acc": round(acc, 3), "hyp": " ".join(hyp)[:80]})
        return a, acc

    seg_audio, seg_acc, seg_k = [], [], []
    for si, (toks, is_char) in enumerate(segs):
        # The client stops waiting 15 s after the budget; finishing a clip
        # nobody collects only delays the next queued request.
        if si > 0 and time.time() > deadline + 15:
            return {"ok": False, "error": f"deadline passed after {si}/{len(segs)} segments",
                    "total_s": round(time.time() - t0, 1)}
        best = None
        for k in range(n_params):
            if k > 0 and (best[1] >= 0.99 or not have_time(len(toks))):
                break
            a, acc = synth(toks, k, 1234 + k + 97 * si)
            if best is None or acc > best[1]:
                best = (a, acc, k)
        seg_audio.append(best[0])
        seg_acc.append(best[1])
        seg_k.append(best[2])

    edge = np.zeros(int(EDGE_S * SR_OUT), dtype=np.float32)

    def assemble(parts, gap_s=SEG_GAP_S):
        gap = np.zeros(int(gap_s * SR_OUT), dtype=np.float32)
        out = [edge]
        for i, a in enumerate(parts):
            out.append(a)
            out.append(gap if i < len(parts) - 1 else edge)
        return np.concatenate(out).astype(np.float32)

    def score_full(parts, gap_s=SEG_GAP_S):
        g = assemble(parts, gap_s)
        raw = ecapa_sim(ref16, g)
        m = match_channel(g, ref16)
        return g, m, raw, ecapa_sim(ref16, m)

    def seg_spans(parts, gap_s):
        """(start_s, end_s) of each segment inside the assembled clip."""
        t, spans = EDGE_S, []
        for i, a in enumerate(parts):
            d = len(a) / SR_OUT
            spans.append((t, t + d))
            t += d + (gap_s if i < len(parts) - 1 else EDGE_S)
        return spans

    gen16, matched, raw_sim, eq_sim = score_full(seg_audio)
    sim = max(raw_sim, eq_sim)
    # Speaker floor: re-roll the longest word segment with the other settings
    # while the clip is below SIM_STOP; never trade heard words for similarity.
    longest = max(range(len(segs)), key=lambda i: (not segs[i][1], len(segs[i][0])))
    attempt = 0
    while sim < SIM_STOP and attempt < n_params - 1 and have_time(len(segs[longest][0])):
        k = (seg_k[longest] + 1 + attempt) % n_params
        attempt += 1
        a, acc = synth(segs[longest][0], k, 5000 + attempt)
        if acc < seg_acc[longest] - 0.05:
            continue
        trial = list(seg_audio)
        trial[longest] = a
        g2, m2, r2, e2 = score_full(trial)
        if max(r2, e2) > sim:
            seg_audio, seg_acc[longest], seg_k[longest] = trial, acc, k
            gen16, matched, raw_sim, eq_sim = g2, m2, r2, e2
            sim = max(r2, e2)
    use_eq = eq_sim > raw_sim
    out16 = matched if use_eq else gen16
    hyp_full = asr_words(out16, lang)
    hyp_all = [h[0] for h in hyp_full]
    acc_all = ordered_acc(hyp_all, words)
    acc_first, gap_used = acc_all, SEG_GAP_S
    fix_rounds = None
    if req.get("fullfix"):
        fix_rounds = 0

        def full_eval(parts, gap_s):
            g, m, r, e = score_full(parts, gap_s)
            ue = e > r
            o = m if ue else g
            hyp = asr_words(o, lang)
            return {"out": o, "eq": ue, "raw": r, "eqs": e, "sim": max(r, e), "hyp": hyp,
                    "acc": ordered_acc([h[0] for h in hyp], words), "parts": list(parts), "gap": gap_s}

        cur = {"out": out16, "eq": use_eq, "raw": raw_sim, "eqs": eq_sim, "sim": sim, "hyp": hyp_full,
               "acc": acc_all, "parts": list(seg_audio), "gap": SEG_GAP_S}
        # (a) Wider pauses between the hotkey letters and the passcode: no TTS.
        for g_s in FIX_GAPS:
            if cur["acc"] >= 0.999 or time.time() + 10 > opt_deadline:
                break
            t = full_eval(cur["parts"], g_s)
            if t["acc"] > cur["acc"] + 1e-6 and t["sim"] >= FIX_SIM_MIN:
                cur = t
        # (b) Re-roll the segment that lost the most tokens in the joined clip.
        while cur["acc"] < 0.999 and fix_rounds < FIX_MAX:
            sp = seg_spans(cur["parts"], cur["gap"])
            worst, worst_acc = None, 2.0
            for i, (toks, _c) in enumerate(segs):
                lo = sp[i][0] - cur["gap"] / 2 if i else -1.0
                hi = sp[i][1] + cur["gap"] / 2 if i < len(segs) - 1 else 1e9
                heard = [w for (w, a0, a1) in cur["hyp"] if lo <= (a0 + a1) / 2 <= hi]
                acc_i = ordered_acc(heard, toks)
                if acc_i < worst_acc:
                    worst, worst_acc = i, acc_i
            if worst is None or worst_acc >= 0.999 or not have_time(len(segs[worst][0])):
                break
            fix_rounds += 1
            k = (seg_k[worst] + fix_rounds) % n_params
            a, acc_seg = synth(segs[worst][0], k, 9000 + 37 * fix_rounds + worst)
            trial = list(cur["parts"])
            trial[worst] = a
            t = full_eval(trial, cur["gap"])
            if ((t["acc"] > cur["acc"] + 1e-6 and t["sim"] >= FIX_SIM_MIN)
                    or (abs(t["acc"] - cur["acc"]) < 1e-6 and t["sim"] > cur["sim"])):
                cur = t
                seg_acc[worst], seg_k[worst] = acc_seg, k
        out16, use_eq, raw_sim, eq_sim, sim = cur["out"], cur["eq"], cur["raw"], cur["eqs"], cur["sim"]
        seg_audio, gap_used = cur["parts"], cur["gap"]
        hyp_all = [h[0] for h in cur["hyp"]]
        acc_all = cur["acc"]
    data = to_wav_bytes(out16)
    with open(req["out_path"], "wb") as f:
        f.write(data)
    try:
        os.remove(tmp_ref)
    except OSError:
        pass
    k_main = seg_k[longest]
    best = {"k": k_main, "params": CANDIDATE_PARAMS[k_main],
            "gen_s": round(sum(t["gen_s"] for t in tries), 1),
            "sim": round(sim, 4), "sim_raw": round(raw_sim, 4), "eq": use_eq,
            "word_acc": round(acc_all, 3), "bag_acc": round(word_acc(hyp_all, words), 3),
            "window_acc": None, "layout": "segmented",
            "seg_acc": [round(x, 3) for x in seg_acc], "score": round(sim + 0.6 * acc_all, 4),
            "fullfix": fix_rounds, "acc_first": round(acc_first, 3), "gap_s": gap_used,
            "opt_budget_s": round(opt_deadline - t0),
            "hyp": " ".join(hyp_all)}
    return {"ok": True, "out_path": req["out_path"], "best": best, "tries": tries,
            "prep_s": round(t_prep, 1), "total_s": round(time.time() - t0, 1),
            "text": spoken_text(words, lang)}


def generate_legacy(req):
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
    text = spoken_text(words, lang)

    ref, rsr = load_ref(req["ref_path"])
    ref16 = librosa.resample(ref, orig_sr=rsr, target_sr=SR_OUT) if rsr != SR_OUT else ref
    tmp_ref = req["out_path"] + ".ref.wav"
    sf.write(tmp_ref, conditioning_clip(ref, rsr), rsr)
    tts = _M["tts"]
    tts.prepare_conditionals(tmp_ref, exaggeration=0.5)
    t_prep = time.time() - t0

    best = None
    tries = []
    edge = np.zeros(int(EDGE_S * SR_OUT), dtype=np.float32)
    n_cand = max(1, min(int(req.get("candidates", N_CAND)), len(CANDIDATE_PARAMS)))
    for k in range(n_cand):
        if k > 0 and (time.time() + (tries[-1]["gen_s"] * 1.3)) > deadline:
            break
        p = CANDIDATE_PARAMS[k]
        tg = time.time()
        torch.manual_seed(1234 + k)
        with torch.inference_mode():
            wav = tts.generate(text, language_id=lang, cfg_weight=p["cfg_weight"],
                               exaggeration=p["exaggeration"], temperature=p["temperature"])
        gen = wav.squeeze(0).cpu().numpy().astype(np.float32)
        gen16 = librosa.resample(gen, orig_sr=tts.sr, target_sr=SR_OUT)
        gen16, _ = librosa.effects.trim(gen16, top_db=40)
        gen_s = time.time() - tg
        hyp = asr_words(gen16, lang)
        acc = word_acc([h[0] for h in hyp], words)
        raw_sim = ecapa_sim(ref16, gen16)
        matched = match_channel(gen16, ref16)
        eq_sim = ecapa_sim(ref16, matched)
        use_eq = eq_sim > raw_sim
        out16 = np.concatenate([edge, matched if use_eq else gen16, edge])
        sim = max(raw_sim, eq_sim)
        score = sim + 0.6 * acc
        info = {"k": k, "params": p, "gen_s": round(gen_s, 1), "sim": round(sim, 4),
                "sim_raw": round(raw_sim, 4), "eq": use_eq, "word_acc": round(acc, 3),
                "window_acc": None, "layout": "natural", "score": round(score, 4),
                "hyp": " ".join(h[0] for h in hyp)}
        tries.append(info)
        if best is None or score > best[0]:
            best = (score, out16, info)
        if acc >= 0.99 and sim >= 0.62:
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


_GEN_LOCK = threading.Lock()  # generation is serial; pings are not


def _handle(conn):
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
                resp = {"ok": True, "pong": True, "pid": os.getpid(), "busy": _GEN_LOCK.locked()}
            else:
                with _GEN_LOCK:
                    resp = generate(req)
                log(f"done lang={req.get('lang')} total={resp.get('total_s')}s best={resp.get('best')}")
        except Exception as e:
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            log(traceback.format_exc())
        try:
            conn.sendall((json.dumps(resp) + "\n").encode())
        except OSError:
            pass


def serve():
    # Single instance. 2026-10-21: pings went unanswered while a long generation
    # ran, the miner took that as a dead worker and spawned another; each spawn
    # replaced the socket and orphaned the previous worker (13 workers x 4.7 GB,
    # RAM and swap exhausted). Now pings are answered on their own thread, and a
    # second worker exits immediately instead of stealing the socket.
    import fcntl
    lock_f = open(SOCK + ".lock", "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log("another voice worker holds the lock; exiting")
        return
    lock_f.write(str(os.getpid()))
    lock_f.flush()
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
        threading.Thread(target=_handle, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    serve()
