# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# TODO(developer): YANEZ - MIID Team
# Copyright © 2025 YANEZ

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""
Face Variation Miner Module

This module implements a Bittensor miner that generates face image variations
using a generative model (via FLUX). The miner receives image variation requests
from validators containing a base face image and variation parameters, generates
the requested variations, encrypts them with drand timelock, uploads to S3, and
returns S3 references back to the validator.

The miner pipeline:
1. Receive ImageRequest (base image + VariationRequest list — 6 synthetics)
2. Generate face variations using FLUX (background_in/out, combined edits,
   and synthetic screen_replay with device + visual cues; aim to break PL v3)
3. Validate face identity is preserved (AdaFace similarity check)
4. Encrypt each variation with drand timelock
5. Upload encrypted images to S3
6. Return S3Submission references to the validator

# PAUSED: real IOTD seeds + physical screen-replay (screen_replay.json path).
# Uncomment related blocks below and protocol fields to restore.
"""

# ---------------------------------------------------------------------------
# Settings source of truth: .miner_env_vars at the repo root.
#
# Loaded HERE, before any MIID module reads os.environ at import time, and the
# file OVERRIDES whatever the launching shell exported. Reason (2026-09-14):
# the miner is restarted by several operators and agents through PM2. Any
# `pm2 restart --update-env` issued from a shell that still exported old values
# silently replaced the tuned configuration. Six of seven restarts that day came
# back on sequential CPU offload + 12 steps, which measured a 607s mean response
# against 306s for the tuned config, and the dashboard's graded-sample count
# falls off a cliff above 300s. With this loader, whoever restarts the miner and
# however they do it, it runs what the file says.
#
# Set MIID_ENV_FILE to point elsewhere, or MIID_ENV_FILE=none to disable.
# ---------------------------------------------------------------------------
def _load_miner_env_file():
    import os as _os
    import re as _re
    import sys as _sys

    path = _os.environ.get("MIID_ENV_FILE", "").strip()
    if path.lower() == "none":
        return
    if not path:
        path = _os.path.join(
            _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
            ".miner_env_vars",
        )
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
    except OSError:
        return
    applied, changed = 0, []
    pattern = _re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = pattern.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        previous = _os.environ.get(key)
        if previous is not None and previous != value and "TOKEN" not in key:
            changed.append(f"{key}: {previous} -> {value}")
        _os.environ[key] = value
        applied += 1
    print(
        f"[miner-env] loaded {applied} settings from {path}"
        + (f"; overrode stale shell values: {', '.join(changed)}" if changed else ""),
        file=_sys.stderr,
        flush=True,
    )


_load_miner_env_file()

import asyncio
import hashlib
import json
import math
import traceback
import threading
import time
import typing
import io
import gc
import base64
import bittensor as bt
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image

from bittensor.core.errors import NotVerifiedException

# Protocol
from MIID.protocol import IdentitySynapse, S3Submission
# from MIID.protocol import ScreenReplayUAV  # PAUSED: real screen-replay UAV
from MIID.utils.media_paths import ensure_viable_media_path, sanitize_media_filename

# Base miner class
from MIID.base.miner import BaseMinerNeuron

# # --- PAUSED: real screen-replay paths (restore later) ---
# # screen_replay.json lives under MIID/miner/real_image_miner_guide/. Miners fill
# # it in (or run the helper submit_real_photo.py) to queue a real screen-replay
# # submission. See MIID/miner/real_image_miner_guide/README.md.
# SCREEN_REPLAY_JSON = os.path.join(
#     os.path.dirname(os.path.dirname(__file__)),
#     "MIID", "miner", "real_image_miner_guide", "screen_replay.json",
# )
#
# # Holds extra captures submitted (via submit_real_photo.py) while a previous
# # one was still pending, plus tomorrow-IOTD captures waiting for that UTC
# # day. FIFO: oldest due capture in the active slot goes out first.
# SCREEN_REPLAY_QUEUE_DIR = os.path.join(
#     os.path.dirname(os.path.dirname(__file__)),
#     "MIID", "miner", "real_image_miner_guide", "queue",
# )
#
# # Today's and tomorrow's IOTD, written each time a validator sends them so
# # miners can display the files for screen-replay captures.
# IOTD_SEEDS_DIR = os.path.join(
#     os.path.dirname(os.path.dirname(__file__)),
#     "MIID", "miner", "real_image_miner_guide", "seeds",
# )

# Stubs so paused helpers below still parse if left uncommented later.
SCREEN_REPLAY_JSON = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "MIID", "miner", "real_image_miner_guide", "screen_replay.json",
)
SCREEN_REPLAY_QUEUE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "MIID", "miner", "real_image_miner_guide", "queue",
)
IOTD_SEEDS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "MIID", "miner", "real_image_miner_guide", "seeds",
)

# Local plaintext archive of validator originals + miner variations (pre-encrypt).
# Off by default; set MIID_SAVE_DEBUG_IMAGES=1 to archive every request for review.
SAVE_DEBUG_IMAGES = os.environ.get("MIID_SAVE_DEBUG_IMAGES", "0").strip() not in (
    "0", "false", "False", "no", "NO", "",
)
IMAGE_SAVE_ROOT = Path(os.environ.get("MIID_IMAGE_SAVE_DIR", "/home/miner_image"))
# 2026-10-25: optional scope for the archive. Comma list of variation types
# (empty = all) and a cap on archived requests per process (0 = unlimited), so
# a short review sample stops by itself without another restart.
SAVE_DEBUG_TYPES = tuple(
    t.strip().lower()
    for t in os.environ.get("MIID_SAVE_DEBUG_TYPES", "").split(",")
    if t.strip()
)
SAVE_DEBUG_LIMIT = int(os.environ.get("MIID_SAVE_DEBUG_LIMIT", "0") or 0)
_SAVE_DEBUG_COUNT = 0
_IMAGE_SAVE_COUNTER_FILE = IMAGE_SAVE_ROOT / ".save_counter"
# Optional: save seed+failed variation pairs when gates reject (for AdaFace/geom QA).
SAVE_REJECTED = os.environ.get("MIID_SAVE_REJECTED", "0").strip() not in (
    "0", "false", "False", "no", "NO", "",
)
# How much worse a geom delta must get to count as "significantly worse" vs a prior candidate.
GEOM_WORSE_EPS = float(os.environ.get("MIID_GEOM_WORSE_EPS", "0.02"))

# Two budget-gated retries per variation: with tier-shift retries the second
# attempt corrects direction (gentler/stronger) and the third lands between —
# a single retry could only probe one direction. Every retry is still gated on
# remaining_s, so a saturated queue trims to first-pass-only exactly as before.
# Env MIID_MAX_RETRIES_PER_VAR must stay 2 (was 1 — PE IdentityBlock starved).
MAX_RETRIES_PER_VAR = max(0, min(4, int(os.environ.get("MIID_MAX_RETRIES_PER_VAR", "2"))))

# ---------------------------------------------------------------------------
# Per-type retry budget (2026-09-22)
# ---------------------------------------------------------------------------
# Measured over 3 days / 309 requests: 17.6 generations per request at 17.7s
# each = 312s of a 471s mean response. The dashboard's graded-sample band drops
# from ~0.82 below 300s to 0.725 above it, so generation time is the binding
# constraint on how many of the 12 sampled slots get graded at all.
#
# Retries are NOT equally productive per type. Over the same 3 days:
#   type                            retries   PASS   SUBMIT_BEST   LAST_RESORT
#   pose_edit+expression_edit          1157    107        82            70
#   background_out                      518    130        93             3
#   lighting_edit+pose_edit             304    219        24            42
#   lighting_edit+expression_edit       204    268         8            27
#   background_in                       209    202        51             1
# pose+expression and background_out burn 1,675 of 2,479 retries (68%) and
# still end in a fallback more often than in a PASS; the lighting combos convert
# retries into passes at 2-10x the fallback rate. Capping the two unproductive
# types at one retry removes ~2.7 generations per request (~48s) and leaves the
# productive retries untouched.
#
# This caps only gate-directed retries (PASS 2). The PASS 1 technical-retry loop
# still uses MAX_RETRIES_PER_VAR: it fires only on a generation exception or an
# invalid image (9 occurrences in 3 days), so it costs no measurable time, and
# trimming it could only turn a rare crash into an empty slot.
#
# MEASURED RESULT (2026-09-23, 60 requests under the cap vs 311 before):
#   elapsed_s mean 429 -> 363, under-300s 21% -> 47%, over-500s 26% -> 12%
#   BUT miss rate on the two capped types 17.8% -> 36.4% (Fisher p=0.0003),
#   uncapped types unchanged (7.7% -> 9.7%, p=0.49), mean filled slots
#   4.62 -> 4.32 of 5. The time was bought with zeros, so the flat cap is a net
#   loss: a ~3% gain from the faster-sample band against a ~7% loss in fill.
# The budget therefore YIELDS whenever a slot has no candidate at
# LAST_RESORT_ADAFACE_MIN, i.e. whenever stopping would guarantee a zero. It
# only trims retries for slots that already hold something submittable, which
# is where the wasted generations actually were.
#
# Set MIID_PER_TYPE_RETRY_BUDGET=0 to revert to the uniform budget without a
# code edit. MIID_RETRY_BUDGET overrides the table, e.g.
#   MIID_RETRY_BUDGET="pose_edit+expression_edit:1,background_out:1"
PER_TYPE_RETRY_BUDGET = os.environ.get(
    "MIID_PER_TYPE_RETRY_BUDGET", "1"
).strip().lower() not in ("0", "false", "no", "")

_DEFAULT_RETRY_BUDGET: Dict[str, int] = {
    "expression_edit+pose_edit": 1,   # stored with components sorted
    "background_out": 1,
}


def _retry_budget_key(vt: str) -> str:
    """Canonical key for a variation type: components lowercased and sorted.

    A challenge may name a combination in either order; keying on the raw
    string would silently miss half of them.
    """
    parts = [p.strip() for p in str(vt or "").lower().split("+") if p.strip()]
    return "+".join(sorted(parts))


def _load_retry_budget() -> Dict[str, int]:
    budget = dict(_DEFAULT_RETRY_BUDGET)
    raw = os.environ.get("MIID_RETRY_BUDGET", "").strip()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        vt, _, n = entry.rpartition(":")
        try:
            budget[_retry_budget_key(vt)] = max(0, min(4, int(n.strip())))
        except ValueError:
            continue
    return budget


RETRY_BUDGET_BY_TYPE: Dict[str, int] = _load_retry_budget()


def type_max_retries(vt: str) -> int:
    """Gate-directed retry allowance for one variation type.

    Never exceeds MAX_RETRIES_PER_VAR, so lowering the global budget still
    lowers every type.
    """
    if not PER_TYPE_RETRY_BUDGET:
        return MAX_RETRIES_PER_VAR
    return min(
        MAX_RETRIES_PER_VAR,
        RETRY_BUDGET_BY_TYPE.get(_retry_budget_key(vt), MAX_RETRIES_PER_VAR),
    )

ADAFACE_ABSOLUTE_MIN = 0.60  # validator identity floor; never SUBMIT_BEST below this
# Last-resort fill (restored 2026-09-14, now layered BEHIND required QA).
# An unfilled slot scores exactly zero at the validator and contributes nothing
# to the manually graded reputation pool. Network grading (1,316 samples): the
# 0.50-0.60 identity band scores +0.77 mean with 100% positive (n=62); below 0.50
# drops to +0.30 (n=6). Measured on UID 33 the same day, rescued fills graded
# +0.6, +0.6, +0.6 and -0.2 against a guaranteed 0.
# The sweep only runs after every normal attempt refused the slot, and it still
# requires face detection, identity >= this floor, AND the required QA block
# (dedupe, halo/ghost artifacts, accessory, background scene change). It skips
# only the identity-band and edit-strength gates.
LAST_RESORT_ADAFACE_MIN = float(os.environ.get("MIID_LAST_RESORT_ADAFACE_MIN", "0.60"))
# fix1006b: pose+expression / lighting+pose ONLY. When no candidate >= 0.60
# exists after retries, fill with the highest-identity visible-edit candidate
# >= this floor instead of an empty slot (field: combo id 0.50-0.60 graded
# +0.57..+0.64 on average vs 0 for an empty slot). Other types stay at 0.60.
COMBO_LAST_RESORT_MIN = float(os.environ.get("MIID_COMBO_LAST_RESORT_MIN", "0.50"))
LAST_RESORT_FILL = os.environ.get("MIID_LAST_RESORT_FILL", "1").strip().lower() not in (
    "0", "false", "no", "",
)


# Per-validator response deadlines (2026-10-28). Matched against dashboard
# challenge IDs since 10-21: Yuma (5GWzXSra) graded every answer returned
# within 641 s of receipt and none from 643 s on, although its synapse says
# timeout=1200 (17 of 199 Yuma rounds lost, 13 with no tunnel fault; 12 of
# those had waited 173-641 s for the GPU). Rizzo (5GQqAhLK) graded answers up
# to 872 s and lost two at 1089/1101 s. Cap the budget so the answer is back
# before the validator stops listening. Format "hotkey_prefix:seconds,...";
# set MIID_VALIDATOR_TIMEOUT_CAPS= (empty) to disable.
def _parse_validator_caps(raw: str) -> Dict[str, float]:
    caps: Dict[str, float] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if ":" not in part:
            continue
        key, val = part.split(":", 1)
        try:
            if key.strip() and float(val) > 0:
                caps[key.strip()] = float(val)
        except ValueError:
            continue
    return caps


VALIDATOR_TIMEOUT_CAPS = _parse_validator_caps(
    os.environ.get("MIID_VALIDATOR_TIMEOUT_CAPS", "5GWzXSra:590,5GQqAhLK:900")
)
# A request waiting for the GPU needs this much of its own budget for a full
# first pass (6 images: median ~175 s, p90 ~300 s on 10-28) plus uploads. The
# active request stops optional retries once any waiter would be left with
# less (10-27 12:4x: GPU waits of 742-924 s turned three challenges into 0/6
# answered after 1200 s). 0 disables the guard.
WAITER_RESERVE_S = float(os.environ.get("MIID_WAITER_RESERVE_S", "330"))


def _env_on(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "")


def _canary_arm(challenge_id, bit: int) -> int:
    """Live A/B arm from the challenge-id hash (bit 0 far pose, bit 1 light pose,
    bit 2 strict identity, bit 3 lighting ceiling, bit 4 voice whole-clip repair,
    bit 5 background seed-detail graft, bit 6 seed-face reference on pose/expression)."""
    h = hashlib.blake2b(str(challenge_id or "").encode(), digest_size=4).digest()
    return (int.from_bytes(h, "big") >> bit) & 1


# 2026-10-29 live A/B tests (owner-approved "go for" on the 10-29 review).
# Strict identity: since 10-28, 74 % of lighting+pose and 82 % of pose+expression
# finals ended below local 0.70; the dashboard marked 79-82 % of 0.60-0.70 images
# identity-preserved vs 95-100 % above 0.75. Arm 1 aims the identity-first retry
# at 0.76 for pose_edit and every combo, far combo tiers included.
ID_STRICT_CANARY = _env_on("MIID_ID_STRICT_CANARY", "1")
ID_STRICT_ALL = _env_on("MIID_ID_STRICT_ALL", "0")
ID_STRICT_TARGET = float(os.environ.get("MIID_ID_STRICT_TARGET", "0.76"))
# Lighting ceiling: single lighting_edit graded 0.50 (identity 0.931) vs the KAV
# top-10's 0.75 (identity 0.883) over 24 h. Arm 1 makes the CV relight PASS only
# at identity <= 0.88 instead of 0.94, so the light change is clearly visible.
LIGHT_CEIL_CANARY = _env_on("MIID_LIGHT_CEIL_CANARY", "1")
LIGHT_CEIL_ALL = _env_on("MIID_LIGHT_CEIL_ALL", "0")
LIGHTING_CV_TARGET_MAX_CANARY = float(os.environ.get("MIID_LIGHTING_CV_TARGET_MAX_CANARY", "0.88"))
# Voice: budget every clip against its request deadline (all requests), and
# arm 1 asks the worker to repair the joined clip (MIID/miner/voice_worker.py).
VOICE_DEADLINE = _env_on("MIID_VOICE_DEADLINE", "1")
VOICE_TAIL_S = float(os.environ.get("MIID_VOICE_TAIL_S", "45"))
VOICE_FULLFIX_CANARY = _env_on("MIID_VOICE_FULLFIX_CANARY", "1")
VOICE_FULLFIX_ALL = _env_on("MIID_VOICE_FULLFIX_ALL", "0")
# 2026-11-02 live A/B test (owner-approved). KAV pays only the global top 50 and
# grades tie, so identity decides the cut (line ~0.83 at the 11-02 snapshot) while
# our background_out median was 0.73. Arm 1 grafts aligned seed face detail onto
# backgrounds below the target, keeping the best version at or under the cap (grade
# drops at identity >= 0.95) and the generated image when none improves on it.
SEED_GRAFT_CANARY = _env_on("MIID_SEED_GRAFT_CANARY", "1")
SEED_GRAFT_ALL = _env_on("MIID_SEED_GRAFT_ALL", "0")
SEED_GRAFT_TARGET = float(os.environ.get("MIID_SEED_GRAFT_TARGET", "0.85"))
SEED_GRAFT_CAP = float(os.environ.get("MIID_SEED_GRAFT_CAP", "0.92"))
SEED_GRAFT_MIN_REMAINING_S = float(os.environ.get("MIID_SEED_GRAFT_MIN_REMAINING_S", "150"))
SEED_GRAFT_VARIANTS = ((1.0, 0.10), (1.0, 0.20), (0.8, 0.05))  # (strength, blur / face height)


def _validator_timeout_cap(hotkey) -> Optional[float]:
    hk = str(hotkey or "")
    for prefix, cap in VALIDATOR_TIMEOUT_CAPS.items():
        if hk.startswith(prefix):
            return cap
    return None
# Reward package 2026-09-07: prefer paid band 0.72–0.78 + edit>=0.08 over borderline 0.60–0.68.
# Never lower the absolute floor; this only ranks/aims retries.
# 2026-09-15 idrank: the validator pays per round only the TOP 50 miners by
# (validation_score + identity * 1e-5), and only if identity >= 0.60. In every
# validator pool on 2026-09-15, 104-174 samples scored a perfect 1.0, so identity
# decides who is paid. Rank-50 identity cutoffs were 0.67/0.72/0.79/0.81/0.82.
# UID 33's perfect scores at identity 0.61-0.77 ranked 81-145 and earned 0.
# Expected paid value E = P(val=1 | band) x P(top50 | band), network-wide:
#   background_in  0.70:0.37 0.75:0.45 0.80:0.84 0.85:0.51
#   LE             0.75:0.28 0.80:0.60 0.85:0.38
#   LP             0.65:0.32 0.70:0.49 0.75:0.50
#   PE             0.65:0.26 0.70:0.36 0.75:0.29 0.80:0.31
#   all types      below 0.60: P(val=1) = 0.00
# Targets below move each type toward its best band. Backups *.bak_20260915_idrank.
ADAFACE_PREF_MIN = 0.80
ADAFACE_PREF_MAX = 0.92
ADAFACE_RECOVER_TARGET = 0.74  # identity-fail / FailEditRecover aim (soft), floor stays 0.60
# 2026-09-08 drop: BG_out soft-fail band 0.58–0.599 empties (IdentityBlock) while
# milder outdoor retries crushed ada further (0.59→0.54→0.50). Soft band must
# identity-first recover toward >=0.65 BEFORE empty. Never lower ABSOLUTE_MIN.
BG_OUT_SOFT_MIN = 0.58
BG_OUT_SOFT_AIM = 0.72  # recover target for soft-band (env MIID_ADAFACE_MIN)
BG_OUT_SOFT_SCALE_FLOOR = 0.92  # do not crush scale on soft-band recover
# 2026-09-08 tank: overnight score 0.583→0.05. Board flooded with BG_* val≤0
# (BG_edit id~0.78 FAIL_EDIT ridge; BgHighAda "expect val~0"). Tops BG_edit
# val>0=100%. Tighten BG_edit target; never HighAda-submit BG_edit; soft-band
# PE/LE IdentityBlock 0.58–0.599 face-lock recover. Floor ABSOLUTE_MIN=0.60 sacred.
ADAFACE_TARGET_MAX_BG_EDIT = 0.93  # idceil 20261005 (was 0.86); escalate MORE scene before FAIL_EDIT ridge ~0.78
COMBO_SOFT_MIN = 0.52  # bgval 20260908: catch IdentityBlock ~0.52–0.55 (was 0.58)
COMBO_SOFT_AIM = 0.70  # PE/LE/LP soft-band recover target
COMBO_SOFT_SCALE_FLOOR = 0.94  # bgmid 20260908: stronger face-lock for IdentityBlock ~0.56–0.58
ACCESSORY_FLOOR = float(os.environ.get("MIID_ACCESSORY_FLOOR", "0.12"))
# A scored background_out retry preserved identity but replaced the requested
# turban with a knit cap at 0.6432.  Spend the bounded retry on exact headwear
# instead of accepting a related substitute for this failing type.
BACKGROUND_OUT_ACCESSORY_FLOOR = 0.70


def _accessory_floor(var_type: str) -> float:
    if str(var_type).strip().lower() == "background_out":
        return max(ACCESSORY_FLOOR, BACKGROUND_OUT_ACCESSORY_FLOOR)
    return ACCESSORY_FLOOR


def _accessory_passes(var_type, score, confirmed=False):
    """Keep the raw pixel metric; a scoped positive confirmation is separate."""
    try:
        value = float(score)
        return math.isfinite(value) and (
            value >= _accessory_floor(var_type)
            or (str(var_type).strip().lower() == "background_out"
                and confirmed is True and 0.50 <= value < _accessory_floor(var_type))
        )
    except (TypeError, ValueError, OverflowError):
        return False


# Upper identity bound. Above this the output is too close to the seed for the
# requested edit to be visible, and the validator grades it as "no edit applied".
# Retry ASKING FOR MORE rather than submitting a near-copy. Target accept band is
# ADAFACE_MIN..ADAFACE_MAX.
#
# Calibrated 2026-08-19 against per-variation validator grades for UID 33
# (miners-stats.yanezcompliance.net/miners/33, validator_variation_breakdown).
# Five graded samples, monotonic in identity:
#     identity 0.7386 -> validation +1.0
#     identity 0.7842 -> validation  0.0
#     identity 0.7951 -> validation -0.8
#     identity 0.8515 -> validation -0.8
#     identity 0.5405 -> validation -0.8   (below the 0.60 identity floor)
# The two background_edit samples that scored -0.8 had HIGHER identity than the
# one that scored +1.0, so -0.8 in that range is the "edit not applied" penalty
# rather than an identity penalty. The scoring ridge is narrow: fail the floor
# below ~0.60, get penalised for not editing above ~0.78, score full marks near
# 0.74. The previous 0.88 ceiling admitted both -0.8 cases.
ADAFACE_MAX = 0.95  # p5c1 20261020 (was 0.92): top miners val 1.0 on lighting/LE+LP at ada 0.91-0.95
# Pose+expression compounds identity drift; its requested acceptance band has
# a slightly tighter upper edge than the other combined edits.
ADAFACE_MIN_POSE_EXPR = 0.64
ADAFACE_MAX_POSE_EXPR = 0.88  # idceil 20261005 (was 0.80)
# Generic expression floors are intentionally permissive. Pose+expression needs
# both semantic edits to be unmistakable, so reject a marginal expression and
# spend the bounded retry on it instead of accepting a pose-only result.
POSE_EXPR_EXPRESSION_FLOOR = 0.40
# A second diffusion pass over a synthesized PE anchor failed the identity band
# on all 15 post-deploy attempts (AdaFace 0.1747-0.5772). Regenerate the compact
# full PE prompt from the original seed instead; the normal max-two retry loop
# and both-component gate remain unchanged.
FOCUSED_PE_ANCHOR_RETRY = False


def _pe_needs_edit_recovery(candidates):
    """Already safe fallbacks still need a retry if neither delivers both PE edits."""
    if not candidates:
        return False
    for ev in candidates:
        try:
            components = ev["component_edits"]
            if all(
                math.isfinite(float(components[name][key]))
                for name in ("pose_edit", "expression_edit")
                for key in ("score", "floor")
            ) and all(
                float(components[name]["floor"]) > 0
                and float(components[name]["score"]) >= float(components[name]["floor"])
                for name in ("pose_edit", "expression_edit")
            ):
                return False
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return True


def _pe_medium_reference_retry(var_type, raw_intensity, ev, retry_no):
    """Reference recovery, retained on retry two for still-low medium+light PE."""
    parts = str(var_type).lower().split("+")
    tiers = str(raw_intensity).lower().split("+")
    if (retry_no not in (1, 2) or len(parts) != 2
            or set(parts) != {"pose_edit", "expression_edit"}
            or len(tiers) != 2 or tiers[parts.index("pose_edit")] != "medium"):
        return False
    if retry_no == 2 and (
        tiers[parts.index("expression_edit")] != "light"
        or ev.get("pe_identity_reference") is not True
    ):
        return False
    try:
        score = float(ev.get("score"))
        edits = ev.get("component_edits") or {}
        return (
            math.isfinite(score) and 0 <= score < ADAFACE_ABSOLUTE_MIN
            and (ev.get("geom") or {}).get("detector_ok") is True
            and all(math.isfinite(float(edits[part][key]))
                    for part in parts for key in ("score", "floor"))
            and all(float(edits[part]["score"]) >= float(edits[part]["floor"])
                    for part in parts)
        )
    except (TypeError, ValueError, KeyError, OverflowError):
        return False
# Background edits change the SCENE, not the face, so a higher face similarity
# is fine there — the validator failed background at id 0.8919 for "no scene
# change", but the face itself may legitimately sit near 0.85 when the scene is
# clearly different. Per-task bands (2026-08-20 grades): combined edits accept
# 0.62-0.82; background targets 0.60-0.78 WITH a CLEAR scene change (not nuclear).
# Scene/accessory gate still mandatory. HARD 0.60-0.90; TARGET_MAX 0.78 retries
# TOO_SIMILAR for more scene change without first-pass DRAMATIC identity kill.
# SUBMIT_BEST still never goes below ADAFACE_ABSOLUTE_MIN 0.60.
# 2026-09-04 afternoon balance: morning DRAMATIC BG overshot AdaFace (id ~0.15–0.25).
# Accept band ~0.60–0.78 with CLEAR scene change; retry TOO_SIMILAR above 0.78.
# 2026-09-05: first-pass aim mid-band ~0.65–0.75. NEVER SUBMIT_BEST BG when
# ada > TARGET_MAX_BG 0.78 (RETRY_BG_TARGET_HIGH / TOO_SIMILAR) — escalate MORE
# edit or leave unfilled rather than FAIL_EDIT near-copy (214x today).
# 2026-09-05 ~18:40 ET reward: also NEVER SUBMIT_BEST LE ada>0.78 OR LE/BG/PE
# with edit_applied near-zero (~0.02–0.05 = FAIL_EDIT). Floor stays 0.60.
# Floor stays ADAFACE_ABSOLUTE_MIN 0.60 — never submit below.
ADAFACE_HARD_MIN_BG = 0.60
ADAFACE_HARD_MAX_BG = 0.94  # crash 20260907: clear-scene BG ada 0.90-0.93 was BgTooSimilarSkip empty
# p5c1 20261020: top miners val 1.0 on background_in at ada 0.91-0.95 (background_out
# stays at 0.94: tops score val 0 there at 0.92-0.95).
ADAFACE_HARD_MAX_BG_IN = 0.96
ADAFACE_TARGET_MIN_BG = 0.80  # idceil 20261005 (was 0.72)
ADAFACE_TARGET_MAX_BG = 0.93  # idceil 20261005 (was 0.86)
# Indoor scene edits may preserve high identity; scene/accessory/QA still gate.
ADAFACE_TARGET_MAX_BG_IN = 0.95  # p5c1 20261020 (was 0.93)
# Outdoor scene swaps also keep the face; avoid retrying a scene-valid .84 face.
ADAFACE_TARGET_MAX_BG_OUT = 0.93  # idceil 20261005 (was 0.87)
# Lighting near-copies share the same FAIL_EDIT ridge as BG (ada>~0.78 with
# invisible illumination change). Block SUBMIT_BEST the same way.
ADAFACE_TARGET_MAX_LE = 0.95  # p5c1 20261020 (was 0.92)
# 2026-10-24 tiered CV lighting: validator lighting grades with remote identity
# >= ~0.95 were -0.4/+0.2 for us and for top miners; +1.0 sat at 0.72-0.94.
# A single lighting_edit rendered by cv_relight_tiered must land at or below
# this before PASS; above it the retry raises CV amplitude (never diffusion).
LIGHTING_CV_TARGET_MAX = float(os.environ.get("MIID_LIGHTING_CV_TARGET_MAX", "0.94"))
LIGHTING_CV_SCALE_MAX = 1.98  # strength_scale 1.98 -> CV amplitude 2.2 (cap)
# 2026-10-26 identity target. The Phase 5 face UAV passes identity at ArcFace
# (InsightFace) >= 0.70; on 131 archived submissions ArcFace ~= 1.005*AdaFace
# - 0.011 (corr 0.90-0.95), so local AdaFace 0.71 is the proxy. A first pass
# that PASSES every gate but lands below it gets one identity-first retry at
# the requested tier (light/medium only: the validator relaxes the threshold
# for the max bin). The 0.60 floor and every gate are unchanged; the first pass
# stays in the candidate pool and still wins if the retry is worse.
ID_SOFT_TARGET = float(os.environ.get("MIID_ID_SOFT_TARGET", "0.71"))
ID_SOFT_MIN_REMAINING_S = float(os.environ.get("MIID_ID_SOFT_MIN_REMAINING_S", "480"))
ID_SOFT_ENABLED = os.environ.get("MIID_ID_SOFT_RETRY", "1").strip().lower() not in ("0", "false", "no")
# Reward 20260907: HighAda submit ceilings WITH strong edit (avoid empty→mid-band).
LE_WEAK_EDIT_ADA = float(os.environ.get("MIID_LE_WEAK_EDIT_ADA", "0.78"))  # fix1006
LE_WEAK_EDIT_MIN = float(os.environ.get("MIID_LE_WEAK_EDIT_MIN", "0.25"))  # fix1006
ADAFACE_HIGHADA_MAX_LE = 0.95  # p5c1 20261020 (was 0.93); LeHighAdaSubmit ceiling when edit>=SUBMIT_MIN
ADAFACE_HIGHADA_MAX_BG = ADAFACE_HARD_MAX_BG  # already 0.94; BgHighAda with clear scene
# Memory + live 18:36 ET: SUBMIT_BEST edit_applied ~0.02–0.05 (even 0.0132 after
# NO_EDIT_APPLIED) = validator FAIL_EDIT. Prefer empty slot over near-zero upload.
# 2026-09-05 fill: skips are correct vs FAIL_EDIT but starved nsub/score (0.15).
# On NO_EDIT / TOO_SIMILAR / ada>0.78 LE: escalate MORE edit into mid-band
# 0.60–0.78 BEFORE skip. Identity demote path for ada<0.60 unchanged.
EDIT_APPLIED_SUBMIT_MIN = 0.08
EDIT_APPLIED_SUBMIT_MIN_BG = 0.35  # below BG light floor 0.45
# 2026-09-06 recover: after escalate exhausted, mid-band ada + edit>=0.05 is
# better than empty slot (nsub/KAV crash). Still never submit edit~0.01–0.02
# or ada>0.78 near-copies. Preferred over blanket 0.08→0.06 soften.
EDIT_APPLIED_RECOVER_MIN = 0.05
# Absolute near-copy floor for LE/BG/PE after escalate: only skip edit below this
# (blocks ~0.01 copies). ada>0.78 still blocked by *TooSimilarSkip above.
EDIT_APPLIED_HARD_SKIP = 0.03
# PE/LE NO_EDIT escalate floor — demote crushed scale 0.12–0.31 never lands
# visible edit in-band; jump to mid-band strength on needs_stronger.
FACE_NO_EDIT_SCALE_FLOOR = 0.92
BG_OUT_ESCALATE_SCALE_CAP = 1.75
BACKGROUND_SCENE_MIN = 0.75
BACKGROUND_PIXEL_DELTA_MIN = 0.20
BACKGROUND_EDGE_DELTA_MIN = 0.018


def _background_scene_floor(scene):
    # Same-context light edits are measured by pixel change, not new geometry.
    # The composite scene score also rewards edges/structure, so requiring it
    # would silently reinstate the structural gate disabled below.
    return 0.0 if scene.get("context_edit_requested") is True else BACKGROUND_SCENE_MIN


def _background_edge_floor(scene):
    # Explicit same-context colour/blur edits need not introduce new edges.
    # Pixel-change, identity, accessory and artifact requirements still apply.
    return 0.0 if scene.get("context_edit_requested") is True else BACKGROUND_EDGE_DELTA_MIN

# Identity/geometry failures. These used to fall straight through to
# SUBMIT_BEST, so a variation the miner had already judged too far from the seed
# was uploaded unchanged — the single largest source of sub-threshold
# submissions, and the validator drops a miner whose average identity falls
# under its own floor. They retry like any other failure, but weaker rather than
# stronger: the edit overshot the person, so pushing harder cannot recover it.
_TIER_ORDER = ("light", "medium", "far")


def _shift_intensity_tiers(intensity: str, direction: int) -> str:
    """Shift every tier in an intensity string one step (far+far -> medium+medium).

    On the distilled Klein backend neither strength nor guidance reaches the
    sampler; the intensity WORDS in the prompt are the magnitude control. The
    RESTRAIN/ESCALATE sentences alone were measured to barely move identity on
    retry (0.458 -> 0.518 on a lighting+pose far+far), while attempt-0 results
    across tiers differ strongly — so on retry, move the requested tier itself:
    identity failure retries one tier gentler, too-similar retries one tier
    stronger.
    """
    if not intensity or direction == 0:
        return intensity
    parts = [t.strip() for t in str(intensity).split("+")]
    out = []
    for t in parts:
        if t in _TIER_ORDER:
            i = _TIER_ORDER.index(t) + direction
            out.append(_TIER_ORDER[max(0, min(len(_TIER_ORDER) - 1, i))])
        else:
            out.append(t)
    return "+".join(out)


def _shift_failed_component_tiers(
    var_type: str,
    intensity: str,
    component_edits: dict,
    direction: int,
) -> str:
    """Shift only combined-edit components that missed their local floor."""
    types = [part.strip().lower() for part in str(var_type).split("+")]
    tiers = [part.strip().lower() for part in str(intensity).split("+")]
    if len(types) != len(tiers) or direction == 0:
        return _shift_intensity_tiers(intensity, direction)

    shifted = list(tiers)
    changed = False
    saw_failed_component = False
    for idx, component in enumerate(types):
        result = next(
            (
                value for key, value in (component_edits or {}).items()
                if component in str(key).lower() or str(key).lower() in component
            ),
            None,
        )
        if not result:
            continue
        score = float(result.get("score") or 0.0)
        floor = float(result.get("floor") or 0.0)
        if score >= floor or tiers[idx] not in _TIER_ORDER:
            continue
        saw_failed_component = True
        tier_idx = _TIER_ORDER.index(tiers[idx]) + direction
        shifted[idx] = _TIER_ORDER[max(0, min(len(_TIER_ORDER) - 1, tier_idx))]
        changed = changed or shifted[idx] != tiers[idx]
    # A failed component already at the tier boundary cannot move farther. Keep
    # its successful companion at the validator-requested tier; retry strength
    # and the explicit escalation clause still change the failed component.
    if changed or saw_failed_component:
        return "+".join(shifted)
    return _shift_intensity_tiers(intensity, direction)


def _le_both_component_edits_visible(component_edits: dict) -> bool:
    """True when lighting+expression both cleared their local edit floors."""
    edits = component_edits or {}
    if len(edits) < 2:
        return False
    saw_lighting = saw_expression = False
    for key, result in edits.items():
        if not isinstance(result, dict):
            return False
        try:
            score = float(result.get("score"))
            floor = float(result.get("floor"))
        except (TypeError, ValueError, OverflowError):
            return False
        if not (math.isfinite(score) and math.isfinite(floor) and score >= floor):
            return False
        name = str(key).lower()
        if "lighting" in name:
            saw_lighting = True
        if "expression" in name:
            saw_expression = True
    return saw_lighting and saw_expression


def _pure_cv_lighting_visible(var_type, intensity, edit_score, edit_method, lighting_proof=None) -> bool:
    """Accept original light CV or independently measured directional medium CV.

    Identity, face detection, required QA and original intensity floors remain
    separate guards. Medium needs a measured spatial change without new clipping.
    """
    if str(var_type).strip().lower() not in {"lighting_edit", "lighting"}:
        return False
    tier = str(intensity).strip().lower()
    method = str(edit_method).strip().lower()
    light = tier == "light" and method == "cv_relight"
    medium = tier == "medium" and method == "cv_relight_medium_directional"
    if not (light or medium):
        return False
    try:
        edit = float(edit_score)
        floor = float(edit_applied_floor(var_type, intensity))
    except (TypeError, ValueError, OverflowError):
        return False
    if not (math.isfinite(edit) and math.isfinite(floor) and floor > 0 and edit >= floor):
        return False
    return light or _medium_lighting_proof_ok(lighting_proof)


def _tiered_lighting_visible(var_type, intensity, edit_score, lighting_proof=None) -> bool:
    """cv_relight_tiered: tier edit floor plus measured directional light field.

    Deliberately not part of _pure_cv_lighting_visible, so the normal lighting
    near-copy ceilings still apply to these candidates at submit time.
    """
    if str(var_type).strip().lower() not in {"lighting_edit", "lighting"}:
        return False
    tier = str(intensity).strip().lower()
    try:
        edit = float(edit_score)
        floor = float(edit_applied_floor(var_type, tier))
    except (TypeError, ValueError, OverflowError):
        return False
    if not (math.isfinite(edit) and math.isfinite(floor) and floor > 0 and edit >= floor):
        return False
    return bool(_tiered_lighting_proof_ok(lighting_proof or {}, tier))


def _lighting_tiered_cv_retry(var_type) -> bool:
    return bool(LIGHTING_TIERED) and str(var_type).strip().lower() in {"lighting_edit", "lighting"}


def _id_soft_strict_type(var_type) -> bool:
    vt = str(var_type).strip().lower()
    return "+" in vt or vt in ("pose_edit", "pose")


def _id_soft_target_for(var_type, strict: bool = False) -> float:
    return ID_STRICT_TARGET if (strict and _id_soft_strict_type(var_type)) else ID_SOFT_TARGET


def _id_soft_retry_wanted(var_type, raw_intensity, score, remaining_s, strict: bool = False) -> bool:
    """PASS below the validator identity target: worth one identity-first retry?

    strict (2026-10-29 A/B arm): pose_edit and combos aim at ID_STRICT_TARGET and
    far combo tiers are retried too (single far pose stays excluded).
    """
    if not ID_SOFT_ENABLED:
        return False
    vt = str(var_type).strip().lower()
    strict_type = bool(strict) and _id_soft_strict_type(vt)
    if "screen" in vt or is_pure_background(vt) or vt in ("lighting_edit", "lighting"):
        return False
    # Single expression: identity is already 0.80 median and the validator
    # grades near-copies -0.4 at identity >= 0.81; a "milder" retry hurts.
    if vt in ("expression_edit", "expression"):
        return False
    if not (is_face_changing_type(vt) or "+" in vt):
        return False
    tiers = [t.strip().lower() for t in str(raw_intensity).split("+") if t.strip()]
    if any(t == "far" for t in tiers) and not (strict_type and "+" in vt):
        return False
    try:
        s = float(score)
    except (TypeError, ValueError, OverflowError):
        return False
    target = ID_STRICT_TARGET if strict_type else ID_SOFT_TARGET
    return (
        math.isfinite(s)
        and ADAFACE_ABSOLUTE_MIN <= s < target
        and float(remaining_s) >= ID_SOFT_MIN_REMAINING_S
    )


def _lighting_expression_one_tier_first_retry(
    var_type: str,
    retry_no: int,
    score,
    component_edits: dict,
) -> bool:
    """High-id lighting+expression with both edits already visible: first retry +1.

    Live batches hopped light+light→far+far (+2) and crashed AdaFace
    0.896→0.690, including nine first-passes that already cleared both local
    edit floors and three retries below 0.60. Other types / later retries /
    missing-edit cases keep the +2 hop.
    """
    vt = str(var_type).lower()
    if (
        retry_no != 1
        or "lighting" not in vt
        or "expression" not in vt
    ):
        return False
    try:
        score_f = float(score)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(score_f) or score_f < ADAFACE_TARGET_MAX_LE:
        return False
    return _le_both_component_edits_visible(component_edits)


def _combo_stronger_shift(
    var_type: str,
    retry_no: int,
    score,
    component_edits: dict,
) -> int:
    """TOO_SIMILAR / NO_EDIT tier hop for face combos and lighting.

    Default +2 so a light+light NO_EDIT can still reach far. High-identity
    lighting+expression whose both components already passed uses +1 on the
    first retry only.
    """
    if _lighting_expression_one_tier_first_retry(
        var_type, retry_no, score, component_edits
    ):
        return 1
    return 2


def _expression_component_tier(var_type: str, intensity: str) -> str:
    """Return the expression component's intensity token, or empty."""
    types = [part.strip().lower() for part in str(var_type).split("+") if part.strip()]
    tiers = [part.strip().lower() for part in str(intensity).split("+") if part.strip()]
    for idx, component in enumerate(types):
        if "expression" in component and idx < len(tiers):
            return tiers[idx]
    return ""


def _shift_expression_component_tier(var_type: str, intensity: str, direction: int) -> str:
    """Shift only the expression component one intensity tier."""
    if not intensity or direction == 0:
        return intensity
    types = [part.strip().lower() for part in str(var_type).split("+") if part.strip()]
    tiers = [part.strip() for part in str(intensity).split("+")]
    if len(types) != len(tiers):
        return _shift_intensity_tiers(intensity, direction)
    out = list(tiers)
    changed = False
    for idx, component in enumerate(types):
        token = out[idx].strip().lower()
        if "expression" in component and token in _TIER_ORDER:
            i = _TIER_ORDER.index(token) + direction
            new_token = _TIER_ORDER[max(0, min(len(_TIER_ORDER) - 1, i))]
            if new_token != token:
                out[idx] = new_token
                changed = True
    return "+".join(out) if changed else intensity


def _focused_pose_expression_retry_component(
    var_type: str,
    raw_intensity: str,
    anchor_score: Optional[float],
    component_edits: Dict[str, Dict[str, float]],
) -> Optional[Tuple[str, str]]:
    """Return the original component/tier when exactly one PE gate missed."""
    components = [part.strip() for part in str(var_type).split("+") if part.strip()]
    tiers = [part.strip() for part in str(raw_intensity).split("+") if part.strip()]
    lowered = [component.lower() for component in components]
    if (
        len(components) != 2
        or len(tiers) != 2
        or not any("pose" in component for component in lowered)
        or not any("expression" in component for component in lowered)
        or len(component_edits or {}) != 2
    ):
        return None
    try:
        score_f = float(anchor_score)
    except (TypeError, ValueError):
        return None
    if not (ADAFACE_MIN_POSE_EXPR <= score_f < ADAFACE_MAX_POSE_EXPR):
        return None

    failed_indexes = []
    for index, component in enumerate(lowered):
        result = next(
            (
                value
                for key, value in component_edits.items()
                if component in str(key).lower() or str(key).lower() in component
            ),
            None,
        )
        if result is None:
            return None
        try:
            if float(result.get("score") or 0.0) < float(result.get("floor") or 0.0):
                failed_indexes.append(index)
        except (TypeError, ValueError):
            return None
    if len(failed_indexes) != 1:
        return None
    failed_index = failed_indexes[0]
    return components[failed_index], tiers[failed_index]


_IDENTITY_GATES = {
    "REJECT_ADAFACE", "REJECT_BOTH", "REJECT_GEOMETRY",
    "RETRY_BG_TARGET_LOW",
}

# Too close to the seed: retry with a LARGER edit, the opposite direction to
# _IDENTITY_GATES.
_TOO_SIMILAR_GATES = {
    "REJECT_TOO_SIMILAR",
    "RETRY_BG_TARGET_HIGH",
    "RETRY_LE_TARGET_HIGH",  # LE ada>0.78 must escalate before le_too_similar_skip
}



def _next_image_save_number() -> int:
    """Monotonic request number persisted across miner restarts."""
    IMAGE_SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    n = 0
    try:
        if _IMAGE_SAVE_COUNTER_FILE.exists():
            n = int(_IMAGE_SAVE_COUNTER_FILE.read_text().strip() or "0")
    except Exception:
        n = 0
    n += 1
    try:
        _IMAGE_SAVE_COUNTER_FILE.write_text(str(n))
    except Exception as e:
        bt.logging.warning(f"Could not persist image save counter: {e}")
    return n


def _save_debug_images(base_image: Image.Image, variations: List[Dict[str, Any]]) -> int:
    """Save original + pre-encryption variations under /home/miner_image/.

    Layout:
      original_{N}.png
      changed_{N}_{i}_{variation_type}.png
      side_by_side_{N}_{i}_{variation_type}.png
    """
    from MIID.miner.face_ops import side_by_side

    global _SAVE_DEBUG_COUNT
    if SAVE_DEBUG_TYPES:
        variations = [
            v for v in variations
            if str(v.get("variation_type", "")).strip().lower() in SAVE_DEBUG_TYPES
        ]
        if not variations:
            return -1
    if SAVE_DEBUG_LIMIT and _SAVE_DEBUG_COUNT >= SAVE_DEBUG_LIMIT:
        return -1
    _SAVE_DEBUG_COUNT += 1

    IMAGE_SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    n = _next_image_save_number()

    original_path = IMAGE_SAVE_ROOT / f"original_{n}.png"
    base_image.save(original_path, format="PNG")
    bt.logging.info(f"Saved original image: {original_path}")

    for i, var in enumerate(variations):
        safe_type = (
            str(var.get("variation_type", "unknown"))
            .replace("+", "_")
            .replace("/", "_")
            .replace(" ", "_")
        )
        changed_path = IMAGE_SAVE_ROOT / f"changed_{n}_{i}_{safe_type}.png"
        img = var.get("image")
        if img is not None:
            img.save(changed_path, format="PNG")
            try:
                pair = side_by_side(base_image, img)
                pair.save(
                    IMAGE_SAVE_ROOT / f"side_by_side_{n}_{i}_{safe_type}.png",
                    format="PNG",
                )
            except Exception:
                pass
        else:
            with open(changed_path, "wb") as f:
                f.write(var["image_bytes"])
        try:
            meta = {
                k: v for k, v in var.items()
                if isinstance(v, (str, int, float, bool)) or v is None
            }
            (IMAGE_SAVE_ROOT / f"changed_{n}_{i}_{safe_type}.json").write_text(
                json.dumps(meta, indent=1, default=str)
            )
        except Exception:
            pass
        bt.logging.info(f"Saved changed image: {changed_path}")

    return n


# Passive Liveness v3 self-check for synthetic screen replays (Phase 5 C1). The
# miner API rate-limits per hotkey (docs say 5 min; the server reported 60 s on
# 2026-10-20), shared by /is_live and /is_ai, so this samples at most one
# submitted replay per window and only logs the verdict for tuning; it never
# blocks or changes a submission.
PL_MIN_INTERVAL_S = float(os.environ.get("MIID_PL_MIN_INTERVAL_S", "65"))
PL_SELF_CHECK = os.environ.get("MIID_PL_SELF_CHECK", "1").strip() not in (
    "0", "false", "False", "no", "NO", "",
)
PL_API_BASE = os.environ.get("MIID_PL_API", "http://98.90.28.118:5001").rstrip("/")
_PL_LAST_CALL = [0.0]
_PL_LOCK = threading.Lock()


def _pl_self_check(wallet, image: Image.Image, meta: Optional[Dict[str, Any]], vt: str) -> None:
    """POST the face-centred crop (what the grader evaluates) to /is_live and log it."""
    with _PL_LOCK:
        if time.time() - _PL_LAST_CALL[0] < PL_MIN_INTERVAL_S:
            return
        _PL_LAST_CALL[0] = time.time()
    try:
        import requests
        from MIID.miner.face_ops import detect_face

        crop = image.convert("RGB")
        det = detect_face(crop)
        if det.get("ok"):
            x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
            half = max(x2 - x1, y2 - y1) * 1.6 / 2
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            crop = crop.crop((max(0, int(cx - half)), max(0, int(cy - half)),
                              min(crop.width, int(cx + half)), min(crop.height, int(cy + half))))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        ts = datetime.now()
        msg = f"<Bytes>On {ts} {ts.astimezone().tzname()} API Request</Bytes>"
        sig = wallet.hotkey.sign(data=msg).hex()
        signature = f"{msg}\n\tSigned by: {wallet.hotkey.ss58_address}\n\tSignature: {sig}"
        r = requests.post(
            f"{PL_API_BASE}/is_live",
            json={"image": base64.b64encode(buf.getvalue()).decode(), "signature": signature},
            timeout=30,
        )
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        bt.logging.info(
            f"Phase4ScreenPL | type={vt} http={r.status_code} "
            f"is_screen_replay={body.get('is_screen_replay')} "
            f"confidence={body.get('overall_confidence')} "
            f"device={(meta or {}).get('device')} cues={(meta or {}).get('cues')} "
            f"(PL v3 on face crop; False = replay breaks PL)"
        )
    except Exception as e:
        bt.logging.warning(f"Phase4ScreenPL | self-check failed: {type(e).__name__}: {e}")


# 2026-10-26: Phase 5 C1 counts a face variation only if BitMind classes it as
# not AI-generated. The miner API's /is_ai shares the per-hotkey rate window
# with /is_live, so requests alternate: even -> screen replay on /is_live, odd
# -> one submitted face variation (type rotates) on /is_ai. Logged only.
AI_SELF_CHECK = os.environ.get("MIID_AI_SELF_CHECK", "1").strip() not in (
    "0", "false", "False", "no", "NO", "",
)
_SELF_CHECK_SEQ = [0]


def _ai_self_check(wallet, image: Image.Image, vt: str, intensity: str, method: str) -> None:
    """POST a submitted face variation to /is_ai (BitMind) and log the verdict."""
    with _PL_LOCK:
        if time.time() - _PL_LAST_CALL[0] < PL_MIN_INTERVAL_S:
            return
        _PL_LAST_CALL[0] = time.time()
    try:
        import requests

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        ts = datetime.now()
        msg = f"<Bytes>On {ts} {ts.astimezone().tzname()} API Request</Bytes>"
        sig = wallet.hotkey.sign(data=msg).hex()
        signature = f"{msg}\n\tSigned by: {wallet.hotkey.ss58_address}\n\tSignature: {sig}"
        r = requests.post(
            f"{PL_API_BASE}/is_ai",
            json={"image": base64.b64encode(buf.getvalue()).decode(), "signature": signature},
            timeout=30,
        )
        body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        bt.logging.info(
            f"Phase4FaceAI | type={vt} intensity={intensity} method={method} "
            f"http={r.status_code} is_ai={body.get('is_ai')} "
            f"confidence={body.get('overall_confidence')} "
            "(BitMind; False = counts as not AI)"
        )
    except Exception as e:
        bt.logging.warning(f"Phase4FaceAI | self-check failed: {type(e).__name__}: {e}")


def _decision_label(gate: str) -> str:
    """Normalize internal gate tags to analyze-friendly decisions."""
    if gate == "PASS":
        return "PASS"
    if gate in ("REJECT_FACE_SIZE", "REJECT_GEOMETRY"):
        return "REJECT_GEOMETRY"
    if gate == "REJECT_ADAFACE":
        return "REJECT_ADAFACE"
    if gate == "REJECT_NO_FACE":
        return "REJECT_NO_FACE"
    if gate == "REJECT_BOTH":
        return "REJECT_BOTH"
    if gate in ("REJECT_NO_EDIT", "NO_EDIT_APPLIED"):
        return "NO_EDIT_APPLIED"
    if gate in ("REJECT_HALO", "REJECT_GHOST", "REJECT_QA"):
        return gate if gate.startswith("REJECT_") else "REJECT_QA"
    if gate == "REJECT_DUPLICATE":
        return "REJECT_DUPLICATE"
    if gate == "REJECT_ACCESSORY":
        return "REJECT_ACCESSORY"
    return gate or "REJECT"


def _geom_delta_tuple(geom: Optional[Dict[str, Any]]) -> tuple:
    """Return (width, height, aspect, size) deltas; None → +inf for comparisons."""
    g = geom or {}
    def _v(key):
        v = g.get(key)
        return float("inf") if v is None else float(v)
    return (
        _v("face_width_delta"),
        _v("face_height_delta"),
        _v("face_aspect_delta"),
        _v("face_size_delta"),
    )


def _geom_significantly_worse(
    new_g: Optional[Dict[str, Any]],
    old_g: Optional[Dict[str, Any]],
    *,
    eps: float = GEOM_WORSE_EPS,
) -> bool:
    """True if any face-bbox delta got worse by more than ``eps``."""
    if not new_g or not old_g:
        return False
    if not new_g.get("detector_ok"):
        return True
    for nv, ov in zip(_geom_delta_tuple(new_g), _geom_delta_tuple(old_g)):
        if nv > ov + eps:
            return True
    return False


def _geom_max_delta(geom: Optional[Dict[str, Any]]) -> float:
    """Worst (max) face-bbox relative delta — lower is better-balanced."""
    vals = [v for v in _geom_delta_tuple(geom) if v != float("inf")]
    return max(vals) if vals else float("inf")


def _save_rejected_debug_pair(
    base_image: Image.Image,
    cand: Dict[str, Any],
    *,
    challenge_id: str,
    var_type: str,
    intensity: str,
    attempt: int,
    score,
    geom: Dict[str, Any],
    decision: str,
    strength_scale: float,
    eff: float,
) -> None:
    """Optionally dump seed + rejected variation + JSON metrics for offline QA.

    Controlled by ``MIID_SAVE_REJECTED=1``. Does not affect S3 / encrypt flow.
    """
    if not SAVE_REJECTED:
        return
    try:
        reject_root = IMAGE_SAVE_ROOT / "rejected"
        reject_root.mkdir(parents=True, exist_ok=True)
        safe_type = (
            str(var_type).replace("+", "_").replace("/", "_").replace(" ", "_")
        )
        safe_chal = (
            str(challenge_id).replace("/", "_").replace(" ", "_")[:48] or "chal"
        )
        stamp = int(time.time())
        prefix = reject_root / f"{safe_chal}_{safe_type}_a{attempt}_{stamp}"
        seed_path = Path(str(prefix) + "_seed.png")
        fail_path = Path(str(prefix) + "_failed.png")
        meta_path = Path(str(prefix) + "_meta.json")

        base_image.save(seed_path, format="PNG")
        img = cand.get("image")
        if img is not None:
            img.save(fail_path, format="PNG")
        elif cand.get("image_bytes"):
            with open(fail_path, "wb") as f:
                f.write(cand["image_bytes"])

        meta = {
            "challenge_id": challenge_id,
            "variation_type": var_type,
            "intensity": intensity,
            "attempt": attempt,
            "adaface": None if score is None else float(score),
            "decision": decision,
            "strength_scale": float(strength_scale),
            "effective_strength": float(eff),
            "width_delta": geom.get("face_width_delta"),
            "height_delta": geom.get("face_height_delta"),
            "aspect_delta": geom.get("face_aspect_delta"),
            "size_delta": geom.get("face_size_delta"),
            "seed_wh": list(geom.get("seed_wh") or ()),
            "out_wh": list(geom.get("out_wh") or ()),
            "detector_ok": geom.get("detector_ok"),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        bt.logging.info(
            f"Phase4RejectSave | saved rejected pair → {fail_path.name} "
            f"decision={decision} ada={meta['adaface']}"
        )
    except Exception as e:
        bt.logging.warning(f"Phase4RejectSave failed: {e}")

_SCREEN_REPLAY_BLANK = {
    "ready": False,
    "photo_path": "",
    "photo_path_2": "",
    "seed_image": "",
    "date": "",
    "seed_slot": "",
    "camera_used": "",
    "device_photographed": "",
    "capture_variant": "",
    "moire_pixel_grid": False,
    "screen_glare_hotspots": False,
    "perspective_keystone_distortion": False,
    "gamma_contrast_shift": False,
    "edge_crop_cues": False,
}


def _utc_today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _free_gpu_memory(stage: str = "") -> None:
    """Release inter-request GPU memory and log resident VRAM."""
    try:
        gc.collect()
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
            try:
                _torch.cuda.ipc_collect()
            except Exception:
                pass
            free_b, total_b = _torch.cuda.mem_get_info(0)
            reserved_b = _torch.cuda.memory_reserved(0)
            allocated_b = _torch.cuda.memory_allocated(0)
            gib = 1024 ** 3
            bt.logging.info(
                f"GPU mem [{stage}]: "
                f"free={free_b / gib:.2f} GiB / total={total_b / gib:.2f} GiB, "
                f"torch_reserved={reserved_b / gib:.2f} GiB, "
                f"torch_allocated={allocated_b / gib:.2f} GiB"
            )
    except Exception as _e:
        bt.logging.debug(f"_free_gpu_memory({stage}) failed: {_e}")


# Phase 4 imports (optional — miner still registers without these)
try:
    from MIID.miner.image_generator import (
        calculate_image_hash,
        decode_base_image,
        encode_image_to_bytes,
        generate_one_variation,
        score_face_variation,
        score_variation_geometry,
        score_background_scene_change,
        regenerate_variation,
    )
    from MIID.miner.generate_variations import (
        _preserves_indoor_context,
        _canonical_background_type,
        _make_component_request,
        effective_strength,
        _infer_subject_gender,
        is_pose_expression_combo,
        is_lighting_pose_combo,
        is_lighting_expression_combo,
        has_expression,
        is_pure_background,
        get_selected_model_info,
        _medium_lighting_metrics,
        _medium_lighting_proof_ok,
        _tiered_lighting_proof_ok,
        LIGHTING_TIERED,
    )
    from MIID.miner.face_ops import (
        EDIT_APPLIED_GATE,
        NO_EDIT_ADAFACE,
        clear_bg_plates,
        edit_applied_floor,
        edit_applied_score,
        is_compositable_type,
        is_face_changing_type,
        near_duplicate,
        qa_halo_ghost,
        qa_passes,
        seed_detail_graft,
        side_by_side,
        accessory_present_score,
    )
    from MIID.miner.request_parse import (
        ACCESSORY_VERIFY,
        accessory_log_label,
        parse_variation_request,
    )
    from MIID.miner.drand_encrypt import encrypt_image_for_drand, is_timelock_available
    from MIID.miner.s3_upload import LOCAL_STORAGE_DIR, USE_S3, upload_to_s3
    PHASE4_AVAILABLE = True
except ImportError as _phase4_err:
    PHASE4_AVAILABLE = False

# Voice challenge (same encrypt/upload stack as Phase 4)
try:
    from MIID.miner.voice_generator import (
        decode_base_voice,
        generate_voice_clone,
        hash_voice_bytes,
    )
    from MIID.miner.speech_brain_compare import validate_voice_identity
    from MIID.miner.drand_encrypt import encrypt_image_for_drand, is_timelock_available
    from MIID.miner.s3_upload import upload_to_s3
    VOICE_AVAILABLE = True
except ImportError as _voice_err:
    VOICE_AVAILABLE = False


class Miner(BaseMinerNeuron):
    """
    Face Variation Miner Neuron.

    Receives image variation requests from validators and responds with
    encrypted image variations uploaded to S3.

    Configuration:
    - output_path: Directory for saving intermediate results (default: logging_dir/mining_results)
    """

    WHITELISTED_VALIDATORS = {
        "5Dvgtk1bqLycAyyc2VFKvAqmpvoQf5oWsD4qnu6vqbdWSL54": "RoundTable21",
        "5DUB7kNLvvx8Dj7D8tn54N1C7Xok6GodNPQE2WECCaL9Wgpr": "Yanez",
        "5GWzXSra6cBM337nuUU7YTjZQ6ewT2VakDpMj8Pw2i8v8PVs": "Yuma",
        "5HbUFHW4XVhbQvMbSy7WDjvhHb62nuYgP1XBsmmz9E2E2K6p": "OpenTensor",
        "5GQqAhLKVHRLpdTqRg1yc3xu7y47DicJykSpggE2GuDbfs54": "Rizzo",
        "5HK5tp6t2S59DywmHRWPBVJeJ86T61KjurYqeooqj8sREpeN": "Tensora",
        "5GMqiKcdq5WtHA4XaioRD29FL2UtJ8CW1MVQtYHyFsqzrrmM": "Kraken",
        "5GuPvuyKBJAWQbEGAkMbfRpG5qDqqhML8uDVSWoFjqcKKvDU": "Testnet_omar",
        "5CnkkjPdfsA6jJDHv2U6QuiKiivDuvQpECC13ffdmSDbkgtt": "Testnet_asem",
    }

    def run(self):
        """Keep chain maintenance alive after RPC outages; do not restart serving."""
        served = started = False
        force_sync = True
        failures = 0
        while not self.should_exit:
            previous_update = self.last_update
            try:
                if not force_sync and (
                    self.block - self.metagraph.last_update[self.uid]
                    < self.config.neuron.epoch_length
                ):
                    time.sleep(1)
                    continue
                self.sync()
                if self.should_exit:
                    break
                if not served:
                    self.axon.serve(netuid=self.config.netuid, subtensor=self.subtensor)
                    served = True
                if not started:
                    self.axon.start()
                    started = True
                    bt.logging.info("ChainSyncStarted | axon serving; maintenance retry enabled")
                if failures:
                    bt.logging.info(
                        f"ChainSyncRecovered | failures={failures} last_update={self.last_update}"
                    )
                elif force_sync or self.last_update != previous_update:
                    bt.logging.info(f"ChainSyncOK | last_update={self.last_update}")
                failures = 0
                force_sync = False
                self.step += 1
            except Exception as exc:
                # Base sync advances last_update BEFORE resync_metagraph. Do not
                # let a failed refresh suppress the next attempt for an epoch.
                self.last_update = previous_update
                force_sync = True
                failures += 1
                delay = min(60, 5 * 2 ** min(failures - 1, 4))
                bt.logging.error(
                    f"ChainSyncRetry | error={type(exc).__name__} failures={failures} "
                    f"retry_in_s={delay} serving={int(started)}"
                )
                # Preserve registration SystemExit / KeyboardInterrupt semantics;
                # neither is an Exception. Stop promptly during normal shutdown.
                for _ in range(delay):
                    if self.should_exit:
                        return
                    time.sleep(1)

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)

        # Serializes GPU generation across concurrently-arriving challenges.
        self._gpu_lock = threading.Lock()
        self._gpu_waiters_lock = threading.Lock()
        self._gpu_waiters = 0
        # Absolute wall-clock deadline of every request waiting for the GPU.
        self._gpu_waiter_deadlines: Dict[int, float] = {}

        self.output_path = os.path.join(self.config.logging.logging_dir, "mining_results")
        os.makedirs(self.output_path, exist_ok=True)
        bt.logging.info(f"Mining results will be saved to: {self.output_path}")
        if SAVE_DEBUG_IMAGES:
            try:
                IMAGE_SAVE_ROOT.mkdir(parents=True, exist_ok=True)
                bt.logging.info(
                    f"Plaintext originals/variations will be archived to: {IMAGE_SAVE_ROOT} "
                    f"(original_N.png / changed_N_i_type.png)"
                )
            except Exception as e:
                bt.logging.warning(f"Could not create image archive dir {IMAGE_SAVE_ROOT}: {e}")
        else:
            bt.logging.info("Plaintext image archive disabled (MIID_SAVE_DEBUG_IMAGES=0)")

        self.axon.verify_fns[IdentitySynapse.__name__] = self._verify_validator_request

        if PHASE4_AVAILABLE:
            bt.logging.info("Phase 4 image generation: ENABLED")

            # Resolve the real default rather than naming one: the identity-first
            # pick depends on whether Nunchaku is installed, and printing "pulid"
            # unconditionally is how a silent fallback to a different backend went
            # unnoticed.
            forced_model = os.environ.get("MIID_MODEL", "").strip()
            if not forced_model:
                try:
                    from MIID.miner.generate_variations import _select_model
                    forced_model = f"(unset -> {_select_model()})"
                except Exception:
                    forced_model = "(unset -> auto)"
            random_flag = os.environ.get("MIID_MODEL_RANDOM", "0").strip()
            inference_steps = os.environ.get("MIID_INFERENCE_STEPS", "12").strip()
            guidance_scale = os.environ.get("MIID_GUIDANCE_SCALE", "3.5").strip()
            flux_device = os.environ.get("FLUX_DEVICE", "(auto)").strip()
            enable_offload = os.environ.get("MIID_ENABLE_CPU_OFFLOAD", "(default)").strip()
            seq_offload = os.environ.get("MIID_SEQUENTIAL_CPU_OFFLOAD", "1").strip()
            alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(unset)").strip()
            bt.logging.info(
                f"Phase 4 env: MIID_MODEL={forced_model} MIID_MODEL_RANDOM={random_flag} "
                f"MIID_INFERENCE_STEPS={inference_steps} MIID_GUIDANCE_SCALE={guidance_scale} "
                f"FLUX_DEVICE={flux_device} MIID_ENABLE_CPU_OFFLOAD={enable_offload} "
                f"MIID_SEQUENTIAL_CPU_OFFLOAD={seq_offload} PYTORCH_CUDA_ALLOC_CONF={alloc_conf}"
            )

            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _props = _torch.cuda.get_device_properties(0)
                    bt.logging.info(
                        f"CUDA device: {_props.name} "
                        f"({_props.total_memory / 1024 ** 3:.2f} GiB total)"
                    )
                else:
                    bt.logging.info("CUDA device: (not available - using CPU/MPS)")
            except Exception as _e:
                bt.logging.debug(f"Could not query CUDA device info: {_e}")

            if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")):
                bt.logging.warning(
                    "Missing Hugging Face token. Set HF_TOKEN or HUGGINGFACE_TOKEN in your "
                    'environment, e.g. export HF_TOKEN="hf_..."'
                )
        if VOICE_AVAILABLE:
            bt.logging.info(
                "Voice challenge: enabled — Chatterbox CPU worker (MIID/miner/voice_worker.py)"
            )
            try:
                from MIID.miner.voice_generator import prewarm_async
                prewarm_async()
            except Exception as e:
                bt.logging.warning(f"Voice: prewarm failed: {e}")
        else:
            bt.logging.info(
                "Voice challenge: helpers unavailable — will return no voice submissions."
            )

        if not PHASE4_AVAILABLE:
            bt.logging.warning(
                "Phase 4 image generation: DISABLED (missing packages). "
                "Install with: pip install -r requirements-miner.txt  "
                "See docs/miner.md for the full setup."
            )

    async def _verify_validator_request(self, synapse: IdentitySynapse) -> None:
        """
        Rejects any RPC not cryptographically proven to come from a whitelisted validator.
        Raises NotVerifiedException (→ 401) if anything is missing or incorrect.
        """
        if synapse.dendrite is None:
            msg = "Rejecting request: missing dendrite terminal."
            bt.logging.warning(msg)
            raise NotVerifiedException("Missing dendrite terminal in request")

        hotkey    = synapse.dendrite.hotkey
        nonce     = synapse.dendrite.nonce
        uuid      = synapse.dendrite.uuid
        body_hash = synapse.computed_body_hash

        if hotkey not in self.WHITELISTED_VALIDATORS:
            msg = f"Rejecting request: validator hotkey not in WHITELISTED_VALIDATORS: {hotkey}"
            bt.logging.warning(msg)
            raise NotVerifiedException(f"{hotkey} is not a whitelisted validator")

        message = (
            f"nonce: {nonce}. "
            f"hotkey {hotkey}. "
            f"self hotkey {self.wallet.hotkey.ss58_address}. "
            f"uuid {uuid}. "
            f"body hash {body_hash} "
        )
        bt.logging.info(f"Verifying message: {message}")

        try:
            await self.axon.default_verify(synapse)
        except NotVerifiedException as e:
            bt.logging.warning(f"default_verify failed for whitelisted hotkey {hotkey}: {e}")
            raise

        bt.logging.info(f"Verified call from {self.WHITELISTED_VALIDATORS[hotkey]} ({hotkey})")

    def _gpu_waiter_count(self) -> int:
        """Return how many validator workers are blocked on the GPU lock."""
        with self._gpu_waiters_lock:
            return self._gpu_waiters

    def _gpu_waiter_slack(self) -> Optional[float]:
        """Seconds left in the tightest waiting request's budget (None if none wait)."""
        with self._gpu_waiters_lock:
            if not self._gpu_waiter_deadlines:
                return None
            return min(self._gpu_waiter_deadlines.values()) - time.time()

    async def forward(self, synapse: IdentitySynapse) -> IdentitySynapse:
        """
        Process image variation and/or voice clone requests.

        Generates face image variations and/or a voice-cloned WAV, encrypts
        with drand timelock, uploads to S3, and returns S3 submission refs.

        Args:
            synapse: IdentitySynapse containing image_request and/or voice_request

        Returns:
            The synapse with s3_submissions and/or voice_s3_submissions populated
        """
        run_id = int(time.time())
        timeout = getattr(synapse, 'timeout', 120.0)
        start_time = time.time()
        # True request age. forward() entry time is the WRONG zero for the
        # budget: this coroutine used to run generation directly on the axon
        # event loop, so a challenge could sit queued behind the previous one
        # for its whole 700-800s and the wait was invisible — the miner logged
        # "completed in 721s of 1200s" while the validator-side clock, started
        # at send, had already expired. (Overnight 2026-08-19/20: 65/65
        # challenges "complete" miner-side, num_submitted 0.182 validator-side;
        # every heartbeat probe was answered within ~20ms of a completion and
        # never during one — the signature of a blocked loop.) The dendrite
        # nonce is time_ns() at send and is what default_verify checks, so use
        # it as the zero when it is sane.
        sent_at = start_time
        try:
            nonce = float(getattr(synapse.dendrite, "nonce", 0) or 0) / 1e9
            if 0 < start_time - nonce < 6 * 3600:
                sent_at = nonce
        except Exception:
            pass
        queue_wait = start_time - sent_at
        cap_note = ""
        try:
            v_cap = _validator_timeout_cap(getattr(synapse.dendrite, "hotkey", None))
            if v_cap is not None and v_cap < float(timeout):
                cap_note = f" (validator cap {v_cap:.0f}s, synapse {float(timeout):.0f}s)"
                timeout = v_cap
        except Exception:
            pass
        bt.logging.info(
            f"Starting run {run_id}, timeout={timeout:.1f}s "
            f"queue_wait={queue_wait:.1f}s{cap_note}"
        )

        synapse.s3_submissions = []
        synapse.voice_s3_submissions = []

        if synapse.image_request is None and synapse.voice_request is None:
            bt.logging.warning(
                "Received synapse with no image_request and no voice_request; "
                "returning empty response."
            )
            return synapse

        # Voice runs on CPU in a separate worker process, so start it now in
        # parallel with the (GPU) image path instead of after it; the result
        # is collected below with a deadline that leaves the image budget intact.
        voice_future = None
        # 2026-10-29: the clip must be back VOICE_TAIL_S before this request's
        # (validator-capped) deadline, leaving time for encrypt + S3 + reply.
        voice_deadline = (sent_at + float(timeout) - VOICE_TAIL_S) if VOICE_DEADLINE else None
        voice_fix = False
        if synapse.voice_request is not None:
            voice_fix = bool(VOICE_FULLFIX_ALL or (
                VOICE_FULLFIX_CANARY
                and _canary_arm(getattr(synapse.voice_request, "challenge_id", None), 4) == 1
            ))

        def _voice_job():
            return self.process_voice_request(
                synapse, deadline_ts=voice_deadline, fullfix=voice_fix
            )

        if synapse.voice_request is not None and VOICE_AVAILABLE:
            try:
                voice_future = asyncio.get_running_loop().run_in_executor(None, _voice_job)
            except Exception as e:
                bt.logging.warning(f"Voice: could not start early: {e}")
                voice_future = None

        # --- Image path (tuned pipeline; unchanged when image_request present) ---
        if synapse.image_request is not None:
            req = synapse.image_request
            # # --- PAUSED upstream (Phase 5 Cycle 1): IOTD seed logging + persist ---
            # # ImageRequest no longer carries daily_seed_* / tomorrow_seed_* fields.
            # self._persist_iotd_seeds(req)
            bt.logging.info(
                f"Received image request: face='{req.image_filename}', "
                f"variations={len(req.variation_requests)}"
            )

            bt.logging.info("Processing image variation request")

            if not PHASE4_AVAILABLE:
                bt.logging.warning(
                    "Phase 4: Received image request but packages are not installed. "
                    "Install with: pip install -r requirements-miner.txt"
                )
            else:
                try:
                    # Off the event loop: the axon must keep answering other synapses
                    # (heartbeats, the next challenge) while this one generates. The
                    # GPU lock keeps generation serial — two interleaved challenges on
                    # one 16GB card would slow both past the deadline — and because
                    # the budget clock starts at `sent_at`, a challenge that waited in
                    # the lock queue sees its true remaining time and trims retries
                    # (or goes first-pass-only) instead of overshooting the validator.
                    loop = asyncio.get_running_loop()

                    # Register before submitting to the executor.  Registering inside the
                    # worker hid queued/cancelled workers from the active request, so it
                    # kept spending its full retry budget while the next validator timed
                    # out before ever reaching generation.
                    waiter_state = {"counted": True}
                    waiter_key = id(waiter_state)
                    with self._gpu_waiters_lock:
                        self._gpu_waiters += 1
                        self._gpu_waiter_deadlines[waiter_key] = sent_at + float(timeout)

                    def _clear_waiter():
                        with self._gpu_waiters_lock:
                            if waiter_state["counted"]:
                                waiter_state["counted"] = False
                                self._gpu_waiters -= 1
                                self._gpu_waiter_deadlines.pop(waiter_key, None)

                    def _locked_process():
                        try:
                            self._gpu_lock.acquire()
                        finally:
                            _clear_waiter()
                        try:
                            waited = time.time() - start_time
                            remaining = timeout - (time.time() - sent_at)
                            if waited > 1.0:
                                bt.logging.info(
                                    f"Run {run_id}: GPU lock acquired after {waited:.0f}s; "
                                    f"remaining={remaining:.0f}s"
                                )
                            # Drop challenges that already burned most of the validator
                            # budget in the lock queue so the next waiter can start.
                            if remaining < 120.0:
                                bt.logging.warning(
                                    f"Run {run_id}: skip generation, remaining={remaining:.0f}s "
                                    "after GPU wait (<120s)"
                                )
                                return []
                            return self.process_image_request(
                                synapse, sent_at=sent_at, timeout_s=float(timeout)
                            )
                        finally:
                            self._gpu_lock.release()

                    try:
                        s3_submissions = await loop.run_in_executor(None, _locked_process)
                    finally:
                        # Also clear when the awaiting request is cancelled before its
                        # executor worker starts.  _clear_waiter() is idempotent.
                        _clear_waiter()
                    bt.logging.info(f"Phase 4: Generated {len(s3_submissions)} S3 submissions")
                except Exception as e:
                    bt.logging.error(f"Phase 4: Failed to process image request: {e}")
                    s3_submissions = []

                # # --- PAUSED upstream: real screen-replay submission (restore later) ---
                # # ScreenReplayUAV / *_angle2 fields are commented out of the protocol.
                # sr_sub = await loop.run_in_executor(
                #     None, self._try_screen_replay_submission, req
                # )
                # if sr_sub is not None:
                #     s3_submissions.append(sr_sub)

                synapse.s3_submissions = s3_submissions

        # --- Voice path ---
        # Runs after the image path so it can never delay or break image
        # submissions. Off the event loop; any failure -> empty voice list.
        if synapse.voice_request is not None:
            try:
                bt.logging.info(
                    f"Received voice request: file='{synapse.voice_request.voice_filename}', "
                    f"lang={synapse.voice_request.language}, "
                    f"text={getattr(synapse.voice_request, 'target_text', '')!r}"
                )
                if not VOICE_AVAILABLE:
                    bt.logging.info(
                        "Voice: helper modules unavailable — returning no voice submission."
                    )
                else:
                    loop = asyncio.get_running_loop()
                    if voice_future is None:
                        voice_future = loop.run_in_executor(None, _voice_job)
                    _voice_left = max(5.0, float(timeout) - (time.time() - sent_at) - 25.0)
                    try:
                        voice_subs = await asyncio.wait_for(
                            asyncio.shield(voice_future), timeout=_voice_left
                        )
                    except asyncio.TimeoutError:
                        bt.logging.warning(
                            f"Voice: not ready within {_voice_left:.0f}s budget — skipping voice"
                        )
                        voice_subs = []
                    if voice_subs:
                        bt.logging.info(f"Voice: Generated {len(voice_subs)} S3 submissions")
                    else:
                        bt.logging.info(
                            "Voice: no submission (clone failed, gated or timed out)."
                        )
                    synapse.voice_s3_submissions = voice_subs or []
            except Exception as e:
                bt.logging.error(f"Voice: Failed to process voice request: {e}")
                synapse.voice_s3_submissions = []

        total_time = time.time() - start_time
        bt.logging.info(f"Request completed in {total_time:.2f}s of {timeout:.1f}s allowed.")

        return synapse

    def _persist_iotd_seeds(self, image_request) -> None:
        """Write today's and tomorrow's IOTD to disk for screen-replay captures.

        Files land in MIID/miner/real_image_miner_guide/seeds/ as
        today_<filename> and tomorrow_<filename>, plus a seeds.json index
        that submit_real_photo.py reads.
        """
        slots = [
            ("today", image_request.daily_seed_image, image_request.daily_seed_filename, image_request.daily_seed_date),
            ("tomorrow", image_request.tomorrow_seed_image, image_request.tomorrow_seed_filename, image_request.tomorrow_seed_date),
        ]
        if not any(b64 for _, b64, _, _ in slots):
            return

        os.makedirs(IOTD_SEEDS_DIR, exist_ok=True)
        meta = {}
        for slot, b64, filename, seed_date in slots:
            if not b64 or not filename:
                continue
            try:
                raw = base64.b64decode(b64)
            except Exception as e:
                bt.logging.warning(f"Could not decode {slot} IOTD: {e}")
                continue
            ext = os.path.splitext(filename)[1] or ".png"
            saved_name = f"{slot}_{filename}" if not filename.startswith(f"{slot}_") else filename
            if os.path.splitext(saved_name)[1] == "":
                saved_name = f"{saved_name}{ext}"
            path = os.path.join(IOTD_SEEDS_DIR, saved_name)
            try:
                with open(path, "wb") as f:
                    f.write(raw)
            except Exception as e:
                bt.logging.warning(f"Could not save {slot} IOTD to {path}: {e}")
                continue
            meta[slot] = {
                "filename": filename,
                "seed_date": seed_date,
                "path": path,
            }
            bt.logging.info(
                f"Saved {slot} IOTD: {filename} ({len(raw)} bytes) -> {path}"
            )

        # Drop stale files only for slots we just rewrote (don't wipe tomorrow
        # just because this validator only sent today).
        keep = {os.path.basename(info["path"]) for info in meta.values()}
        written_slots = set(meta.keys())
        try:
            for name in os.listdir(IOTD_SEEDS_DIR):
                if name in ("seeds.json", ".gitkeep") or name in keep:
                    continue
                slot_prefix = name.split("_", 1)[0]
                if slot_prefix in written_slots:
                    try:
                        os.remove(os.path.join(IOTD_SEEDS_DIR, name))
                    except Exception:
                        pass
        except Exception:
            pass

        meta_path = os.path.join(IOTD_SEEDS_DIR, "seeds.json")
        existing = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    existing = json.load(f) or {}
            except Exception:
                existing = {}
        existing.update(meta)
        try:
            with open(meta_path, "w") as f:
                json.dump(existing, f, indent=2)
        except Exception as e:
            bt.logging.warning(f"Could not write seeds.json: {e}")

    def is_valid_image_bytes(self, image_bytes: bytes) -> bool:
        """Validate whether raw bytes represent a valid image."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.verify()
            return True
        except Exception:
            return False

    def is_valid_video_bytes(self, video_bytes: bytes, suffix: str = "") -> bool:
        """Lightweight check that bytes look like a short screen-replay video."""
        if not video_bytes or len(video_bytes) < 32:
            return False
        head = video_bytes[:64]
        ext = (suffix or "").lower()
        if ext in (".mp4", ".mov", ".m4v"):
            return b"ftyp" in head
        if ext == ".webm":
            return head.startswith(b"\x1a\x45\xdf\xa3")
        return b"ftyp" in head or head.startswith(b"\x1a\x45\xdf\xa3")

    def process_image_request(
        self,
        synapse: IdentitySynapse,
        sent_at: Optional[float] = None,
        timeout_s: Optional[float] = None,
    ) -> List[S3Submission]:
        """
        Process an image variation request end-to-end.

        Generates image variations via FLUX, validates face identity,
        encrypts with drand timelock, uploads to S3, and returns
        S3 submission objects.

        Args:
            synapse: IdentitySynapse with image_request

        Returns:
            List of S3Submission objects
        """
        image_request = synapse.image_request
        if not image_request:
            return []

        _free_gpu_memory("before_request")

        # Full request wall-clock; reserve tail for encrypt+S3 of remaining items.
        # Do NOT use a hard 55%/75% cutoff that blocks retries while time remains.
        request_timeout = float(
            getattr(synapse, "timeout", None)
            or os.environ.get("MIID_REQUEST_TIMEOUT", "120")
        )
        # forward() passes the per-validator capped budget (VALIDATOR_TIMEOUT_CAPS).
        if timeout_s:
            request_timeout = min(request_timeout, float(timeout_s))
        # Zero the budget at the validator's send time (dendrite nonce), not at
        # local processing start — any queue wait has already been spent.
        request_started = time.monotonic()
        if sent_at is not None:
            already_spent = max(0.0, time.time() - float(sent_at))
            request_started -= already_spent
        encrypt_reserve = float(os.environ.get("MIID_ENCRYPT_RESERVE_SECONDS", "105"))
        est_gen_seconds = float(os.environ.get("MIID_EST_GEN_SECONDS", "40"))
        subject_gender = _infer_subject_gender(image_request.image_filename)
        archive_vars: List[Dict[str, Any]] = []
        variations = archive_vars  # alias for finally cleanup
        # Keep completed references even if a later slot raises.  The old outer
        # exception path returned [] and discarded uploads that had already
        # succeeded, turning one bad item into an incomplete whole request.
        s3_submissions: List[S3Submission] = []
        # 2026-10-29 A/B arms, set once the challenge id is known (Phase4Canary).
        canary = {"id_strict": False, "light_ceiling": LIGHTING_CV_TARGET_MAX, "seed_graft": False}

        def _remaining_s() -> float:
            return (request_started + request_timeout) - time.monotonic()

        def _elapsed_s() -> float:
            return time.monotonic() - request_started

        def _fmt(score):
            return f"{score:.4f}" if score is not None else "None"

        def _log_adaface(
            *,
            var_type: str,
            raw_intensity: str,
            resolved_intensity: str,
            strength_scale: float,
            eff: float,
            score,
            best,
            branch: str,
            attempt: int,
            geom: Optional[Dict[str, Any]] = None,
            gate: str = "",
            decision: str = "",
            note: str = "",
            edit_applied: Optional[float] = None,
            qa: Optional[Dict[str, float]] = None,
            accessory_score: Optional[float] = None,
        ) -> None:
            """One clear, grep-friendly line per generation attempt."""
            g = geom or {}
            def _r(v, n=4):
                return "None" if v is None else f"{float(v):.{n}f}"

            dec = decision or _decision_label(gate)
            # Structured line — easy to parse later (split on " | ").
            bt.logging.info(
                "Phase4Eval"
                f" | type={var_type}"
                f" | intensity={raw_intensity}->{resolved_intensity}"
                f" | attempt={attempt}"
                f" | adaface={_fmt(score)}"
                f" | edit_applied={_r(edit_applied)}"
                f" | accessory={_r(accessory_score)}"
                f" | width_delta={_r(g.get('face_width_delta'))}"
                f" | height_delta={_r(g.get('face_height_delta'))}"
                f" | aspect_delta={_r(g.get('face_aspect_delta'))}"
                f" | size_delta={_r(g.get('face_size_delta'))}"
                f" | strength_scale={strength_scale:.3f}"
                f" | effective_strength={float(eff):.4f}"
                f" | decision={dec}"
                f" | best_ada={_fmt(best)}"
                f" | branch={branch}"
                f" | gender={subject_gender}"
                f" | elapsed_s={_elapsed_s():.0f}"
                f" | remaining_s={_remaining_s():.0f}"
                + (f" | note={note}" if note else "")
            )
            if qa is not None:
                bt.logging.info(
                    "Phase4QA"
                    f" | type={var_type}"
                    f" | halo={_r(qa.get('halo'))}"
                    f" | ghost={_r(qa.get('ghost'))}"
                    f" | ghost_double={_r(qa.get('ghost_double'))}"
                    f" | edit_applied={_r(edit_applied)}"
                    f" | accessory={_r(accessory_score)}"
                    f" | adaface={_fmt(score)}"
                    f" | decision={dec}"
                )

        def _full_gate(
            score,
            geom: dict,
            min_sim: float,
            *,
            var_type: str = "",
            intensity: str = "medium",
            edit_score: Optional[float] = None,
            qa: Optional[Dict[str, float]] = None,
            accessory_score: Optional[float] = None,
            accessory_required: bool = False,
            edit_method: str = "",
            component_edits: Optional[Dict[str, Dict[str, float]]] = None,
            scene_metrics: Optional[Dict[str, float]] = None,
            accessory_confirmed: bool = False,
            lighting_proof: Optional[dict] = None,
        ):
            """Identity + edit-applied, with structural/accessory safety checks.

            Identity must be inside the per-type band and every requested edit
            component must be independently visible.
            """
            ada_ok = score is not None and score >= min_sim

            # Synthetic screen replay: the screen SHOWS the seed photo, so identity
            # near 1.0 is expected (the validator asks for "high similarity"). The
            # edit is the device + cues drawn by the composer, not a face change,
            # so the too-similar / edit-strength gates do not apply.
            _vtl = str(var_type).lower()
            visible_cv_lighting = _pure_cv_lighting_visible(
                var_type, intensity, edit_score, edit_method, lighting_proof,
            ) and score is not None and math.isfinite(float(score))
            if "screen" in _vtl and "+" not in _vtl:
                if not ada_ok:
                    return False, "REJECT_ADAFACE"
                if not geom.get("detector_ok"):
                    return False, "REJECT_NO_FACE"
                return True, "PASS"

            # A hard identity miss wins over edit/accessory failures because
            # strengthening an already-drifted face moves it in the wrong direction.
            if is_pure_background(var_type) and score is not None:
                score_f = float(score)
                if score_f < ADAFACE_HARD_MIN_BG:
                    return False, "REJECT_ADAFACE"
                _bg_hard_max = (
                    ADAFACE_HARD_MAX_BG_IN
                    if str(var_type).strip().lower() == "background_in"
                    else ADAFACE_HARD_MAX_BG
                )
                if score_f >= _bg_hard_max:
                    return False, "REJECT_TOO_SIMILAR"

            if not ada_ok:
                return False, "REJECT_ADAFACE"

            if (str(edit_method) == "cv_relight_medium_directional"
                    and not visible_cv_lighting):
                return False, "NO_EDIT_APPLIED"

            if str(edit_method) == "cv_relight_tiered":
                if not _tiered_lighting_visible(
                    var_type, intensity, edit_score, lighting_proof,
                ):
                    return False, "NO_EDIT_APPLIED"
                if float(score) > canary["light_ceiling"]:
                    return False, "RETRY_LE_TARGET_HIGH"

            if accessory_required and accessory_score is not None:
                if not _accessory_passes(var_type, accessory_score, accessory_confirmed):
                    return False, "REJECT_ACCESSORY"

            if is_pure_background(var_type):
                scene = scene_metrics or {}
                if (
                    float(scene.get("scene_score", 0.0)) < _background_scene_floor(scene)
                    or float(scene.get("pixel_delta", 0.0))
                    < BACKGROUND_PIXEL_DELTA_MIN
                    or float(scene.get("edge_delta", 0.0))
                    < _background_edge_floor(scene)
                ):
                    return False, "REJECT_ENV"

                if score is not None:
                    score_f = float(score)
                    if score_f < ADAFACE_TARGET_MIN_BG:
                        return False, "RETRY_BG_TARGET_LOW"
                    # tank 20260908: BG_edit FAIL_EDIT ridge ~0.78 (val≤0); escalate earlier
                    _bg_tmax = (
                        ADAFACE_TARGET_MAX_BG_EDIT
                        if str(var_type).strip().lower() == "background_edit"
                        else ADAFACE_TARGET_MAX_BG
                    )
                    if str(var_type).strip().lower() == "background_in":
                        _bg_tmax = ADAFACE_TARGET_MAX_BG_IN
                    elif str(var_type).strip().lower() == "background_out":
                        _bg_tmax = ADAFACE_TARGET_MAX_BG_OUT
                    if score_f > _bg_tmax:
                        return False, "RETRY_BG_TARGET_HIGH"

            # Lighting ridge hole (2026-09-05 fill): ADAFACE_MAX=0.82 let LE
            # ada 0.79–0.81 PASS the gate, then _do_submit hit le_too_similar_skip
            # (TARGET_MAX_LE=0.78) → empty slot. Escalate MORE lighting/expression
            # before skip, same pattern as RETRY_BG_TARGET_HIGH.
            if (
                "lighting" in str(var_type).lower()
                and score is not None
                and float(score) > ADAFACE_TARGET_MAX_LE
                and not visible_cv_lighting
            ):
                return False, "RETRY_LE_TARGET_HIGH"
            # fix1006: lighting+expression at high identity with a weak edit was
            # graded -0.2/-0.4 (5DUB id .81, 5GQq id .75). Local LE finals with
            # ada>=.78 had edit_applied median .199 vs .279 below. Spend the
            # retry on a stronger edit; SUBMIT_BEST/last-resort still fill.
            if (
                "lighting" in str(var_type).lower()
                and "expression" in str(var_type).lower()
                and score is not None
                and edit_score is not None
                and float(score) >= LE_WEAK_EDIT_ADA
                and float(edit_score) < LE_WEAK_EDIT_MIN
            ):
                return False, "RETRY_LE_TARGET_HIGH"

            # Too similar to the seed => the requested edit is not visible.
            # Applies to every type that must show a change, not just face-changing
            # ones: a background_edit scoring 0.91 identity graded -0.8 because the
            # scene had barely moved.
            if is_pure_background(var_type):
                _ada_ceiling = (
                    ADAFACE_HARD_MAX_BG_IN
                    if str(var_type).strip().lower() == "background_in"
                    else ADAFACE_HARD_MAX_BG
                )
            elif is_pose_expression_combo(var_type):
                _ada_ceiling = ADAFACE_MAX_POSE_EXPR
            else:
                _ada_ceiling = ADAFACE_MAX
            if (
                score is not None
                and float(score) >= _ada_ceiling
                and str(var_type)
                and not visible_cv_lighting
            ):
                return False, "REJECT_TOO_SIMILAR"
            if (
                is_face_changing_type(var_type)
                and score is not None
                and float(score) >= NO_EDIT_ADAFACE
            ):
                return False, "NO_EDIT_APPLIED"

            if component_edits:
                for component, result in component_edits.items():
                    if float(result["score"]) < float(result["floor"]):
                        return False, "NO_EDIT_APPLIED"
            elif (
                EDIT_APPLIED_GATE
                and edit_score is not None
                and not is_pure_background(var_type)
            ):
                floor = edit_applied_floor(var_type, intensity)
                if float(edit_score) < floor:
                    return False, "NO_EDIT_APPLIED"

            if qa is not None:
                qa_ok, qa_label = qa_passes(qa, var_type, edit_method)
                if not qa_ok:
                    return False, qa_label

            if not geom.get("detector_ok"):
                return False, "REJECT_NO_FACE"
            # The requested QA is deliberately two-gate: identity plus visible
            # edit.  Face-size/aspect deltas remain diagnostic, but must not turn
            # a valid pose (whose projected bbox naturally changes) into a third
            # rejection gate and waste the bounded retry budget.
            return True, "PASS"

        try:
            bt.logging.info(f"Phase 4: Decoding base image: {image_request.image_filename}")
            base_image = decode_base_image(image_request.base_image)
            try:
                from MIID.miner.ada_face_compare import face_wh_ratio as _face_wh_ratio
                _seed_r = _face_wh_ratio(base_image)
                bt.logging.info(
                    f"Phase 4: Seed decoded seed_wh={base_image.size} "
                    f"seed_face_ratio="
                    f"{None if _seed_r is None else round(_seed_r, 4)} "
                    f"(no stretch on decode)"
                )
            except Exception as _e:
                bt.logging.debug(f"Phase 4: seed face ratio log skipped: {_e}")

            seed_image_name = image_request.image_filename
            for ext in ('.png', '.jpg', '.jpeg'):
                if seed_image_name.endswith(ext):
                    seed_image_name = seed_image_name[:-len(ext)]
                    break

            model_info = get_selected_model_info()
            requests = list(image_request.variation_requests or [])

            def _req_type(r) -> str:
                return str(
                    getattr(r, "type", None)
                    or (r.get("type") if isinstance(r, dict) else "unknown")
                )

            def _req_intensity(r) -> str:
                return str(
                    getattr(r, "intensity", None)
                    or (r.get("intensity") if isinstance(r, dict) else "medium")
                )

            def _req_semantics(r) -> str:
                parts = []
                for field in ("description", "detail"):
                    value = getattr(r, field, None)
                    if value is None and isinstance(r, dict):
                        value = r.get(field)
                    value = " ".join(str(value or "").split())
                    if value and value not in parts:
                        parts.append(value)
                return " | ".join(parts)[:320] or "none"

            def _difficulty_key(r) -> tuple:
                """Lower = easier / higher-yield — bank submissions early."""
                vt = _req_type(r).lower()
                inten = _req_intensity(r).lower()
                score = 50
                # Lighting+pose is the top-10 separator and must be attempted
                # before any lower-value slot if a request arrived already late.
                if is_lighting_pose_combo(vt):
                    score = 0
                elif "background" in vt and "+" not in vt:
                    score = 10
                elif "screen" in vt and "+" not in vt:
                    score = 15
                elif "lighting" in vt and "+" not in vt:
                    score = 20
                elif "pose" in vt and "+" not in vt and "expression" not in vt:
                    score = 30
                elif "expression" in vt and "+" not in vt:
                    score = 40
                elif "+" in vt:
                    score = 60
                    if "expression" in vt:
                        score = 80
                if "far" in inten:
                    score += 5
                return (score, vt)

            # High-yield first: lighting+pose, then background and cheaper edits.
            ordered = sorted(
                enumerate(requests),
                key=lambda it: _difficulty_key(it[1]),
                reverse=False,
            )
            requests = [r for _, r in ordered]
            # Fixed task bands: stale environment tuning must not reopen the
            # identity/no-edit failures this request is correcting.
            min_sim = 0.60
            min_sim_combo = 0.62
            # 2026-10-26: alternate the rate-limited miner-API self-checks per
            # request (see _ai_self_check); the probed face type rotates.
            _SELF_CHECK_SEQ[0] += 1
            _face_types = [
                str(getattr(r, "type", "") or "") for r in requests
                if "screen" not in str(getattr(r, "type", "") or "").lower()
            ]
            self_check_kind = (
                "ai" if (AI_SELF_CHECK and _face_types and _SELF_CHECK_SEQ[0] % 2 == 1)
                else "pl"
            )
            ai_target_vt = _face_types[(_SELF_CHECK_SEQ[0] // 2) % len(_face_types)] if _face_types else ""
            ai_checked = [False]
            bt.logging.info(
                "Phase 4: generate (priority-first, first-pass-all=True) "
                f"{len(requests)} request(s) with {model_info['key']} "
                f"(timeout={request_timeout:.0f}s, encrypt_reserve={encrypt_reserve:.0f}s, "
                f"max_retries={MAX_RETRIES_PER_VAR}, adaface_min={min_sim:.2f}, "
                f"submit_best=1); "
                f"order: {[f'{v.type}({v.intensity})' for v in requests]}"
            )

            target_round = image_request.target_drand_round
            challenge_id = image_request.challenge_id or "sandbox_test"
            canary["id_strict"] = bool(
                ID_STRICT_ALL or (ID_STRICT_CANARY and _canary_arm(challenge_id, 2) == 1)
            )
            if LIGHT_CEIL_ALL or (LIGHT_CEIL_CANARY and _canary_arm(challenge_id, 3) == 1):
                canary["light_ceiling"] = min(LIGHTING_CV_TARGET_MAX, LIGHTING_CV_TARGET_MAX_CANARY)
            canary["seed_graft"] = bool(
                SEED_GRAFT_ALL or (SEED_GRAFT_CANARY and _canary_arm(challenge_id, 5) == 1)
            )
            bt.logging.info(
                f"Phase4Canary | challenge={challenge_id} id_strict={int(canary['id_strict'])} "
                f"light_ceiling={canary['light_ceiling']:.2f} seed_graft={int(canary['seed_graft'])} "
                f"face_ref_arm={_canary_arm(challenge_id, 6)}"
            )
            try:
                clear_bg_plates(challenge_id)
            except Exception:
                pass

            path_message = f"{challenge_id}:{self.wallet.hotkey.ss58_address}"
            path_signature = self.wallet.hotkey.sign(path_message.encode()).hex()[:16]
            bt.logging.debug(f"Phase 4: Generated path_signature: {path_signature}")

            n_req = len(requests)
            max_retries = MAX_RETRIES_PER_VAR
            pending_retry: List[Dict[str, Any]] = []
            # Keep type/hash with each accepted image. A studio-background
            # heuristic can call two visibly different edit types duplicates;
            # near-duplicate rejection is meaningful only within the same type.
            submitted_imgs: List[Tuple[str, str, Image.Image]] = []
            best_by_slot: Dict[int, Dict[str, Any]] = {}
            pool_by_slot: Dict[int, List[Dict[str, Any]]] = {}  # fix1006b
            failure_by_slot: Dict[int, str] = {}
            timed_out_slots: set = set()
            # Keyed by REQUEST SLOT, not by variation type. A challenge routinely
            # asks for the same type twice (two background_edits at different
            # intensities/accessories). Keying by type made the second one a
            # silent no-op, so the miner generated it, graded it, and threw it
            # away — leaving that slot empty. The validator samples ONE slot per
            # challenge and scores a missing slot as zero, so an unfilled slot is
            # a zero no matter how good the image would have been.
            submitted_slots: set = set()

            def _type_min(vt: str) -> float:
                if is_pure_background(vt):
                    return max(min_sim, ADAFACE_HARD_MIN_BG)
                if is_pose_expression_combo(vt):
                    return ADAFACE_MIN_POSE_EXPR
                return min_sim_combo if "+" in str(vt) else min_sim

            def _est_cost(vt: str) -> float:
                # CV/composite paths are cheap; diffusion (+sequential) is expensive.
                vtl = str(vt).lower()
                if "lighting" in vtl and "+" not in vtl:
                    return max(8.0, est_gen_seconds * 0.15)
                if ("screen" in vtl) and "+" not in vtl:
                    return max(8.0, est_gen_seconds * 0.15)
                if is_pure_background(vtl):
                    return est_gen_seconds * 1.05  # accessory+bg diffusion
                if "+" in vtl:
                    # Active combo routes are one diffusion pass (lighting is
                    # the cheap CV post-step), not the historical two passes.
                    return est_gen_seconds
                return est_gen_seconds

            # Submission happens immediately after each accepted/best candidate,
            # so reserve one bounded encrypt/upload tail for the current item.
            # This avoids starting work that cannot reach the response while also
            # avoiding the old all-remaining-items reserve that starved the batch.
            submit_margin = min(
                20.0, max(8.0, encrypt_reserve / max(1, n_req))
            )

            observed_attempt_seconds = 0.0

            def _record_attempt_cost(started: float) -> None:
                nonlocal observed_attempt_seconds
                duration = time.monotonic() - started
                if math.isfinite(duration) and duration > observed_attempt_seconds:
                    observed_attempt_seconds = duration
                    bt.logging.info(
                        f"Phase4AttemptBudget | observed_s={duration:.1f} "
                        f"required_s={max(120.0, duration * 1.10 + submit_margin):.1f}"
                    )

            def _required_attempt_seconds(vt: str) -> float:
                # Include measured generation + QA cost, not queue wait or upload.
                # Reset per request so a past I/O stall cannot poison future batches.
                return max(120.0, _est_cost(vt) + submit_margin,
                           observed_attempt_seconds * 1.10 + submit_margin)

            def _seed_graft(cand, vt, score):
                """Swap in the best seed-detail graft; every gate in _eval then judges it."""
                if (
                    not canary["seed_graft"]
                    or not is_pure_background(vt)
                    or score is None
                    or float(score) >= SEED_GRAFT_TARGET
                    or _remaining_s() < SEED_GRAFT_MIN_REMAINING_S
                ):
                    return score
                best_img, best_score, best_variant = None, float(score), None
                try:
                    for variant in SEED_GRAFT_VARIANTS:
                        img = seed_detail_graft(
                            cand["image"], base_image,
                            strength=variant[0], sigma_k=variant[1],
                        )
                        if img is None:
                            break
                        grafted = score_face_variation({"image": img}, base_image)
                        if grafted is not None and best_score < float(grafted) <= SEED_GRAFT_CAP:
                            best_img, best_score, best_variant = img, float(grafted), variant
                        if best_score >= SEED_GRAFT_TARGET:
                            break
                except Exception as e:
                    bt.logging.warning(f"Phase4SeedGraft failed type={vt}: {e}")
                    return score
                bt.logging.info(
                    f"Phase4SeedGraft | type={vt} before={float(score):.4f} "
                    f"after={best_score:.4f} variant={best_variant}"
                )
                if best_img is None:
                    return score
                cand["image"] = best_img
                cand["image_bytes"] = encode_image_to_bytes(best_img)
                cand["image_hash"] = calculate_image_hash(cand["image_bytes"])
                cand["edit_method"] = f"{cand.get('edit_method') or ''}+seedgraft"
                return best_score

            def _eval(cand, vt, raw_i, resolved_i, scale, attempt_i, branch_name, type_min, best_so_far=None, parsed=None):
                if cand["image"].size != base_image.size:
                    bt.logging.warning(
                        f"Phase 4: canvas size differs {vt} "
                        f"out_wh={cand['image'].size} seed_wh={base_image.size}"
                    )
                score = _seed_graft(cand, vt, score_face_variation(cand, base_image))
                geom = score_variation_geometry(cand, base_image)
                inten = str(
                    cand.get("resolved_intensity") or cand.get("intensity") or resolved_i
                )
                requested_intensity = str(
                    raw_i or cand.get("raw_intensity") or inten
                )
                try:
                    edit_score = float(
                        edit_applied_score(base_image, cand["image"], vt, inten)
                    )
                except Exception as e:
                    bt.logging.debug(f"edit_applied_score failed: {e}")
                    edit_score = 1.0 if not EDIT_APPLIED_GATE else 0.0

                lighting_proof = None
                if str(cand.get("edit_method") or "") in (
                    "cv_relight_medium_directional", "cv_relight_tiered",
                ):
                    lighting_proof = _medium_lighting_metrics(base_image, cand["image"])
                    bt.logging.info(
                        "Phase4LightingProof | " + json.dumps({
                            "challenge_id": str(challenge_id),
                            "variation_type": str(vt),
                            "requested_intensity": requested_intensity,
                            "image_hash": str(cand.get("image_hash") or ""),
                            "metrics": lighting_proof,
                        }, separators=(",", ":"), sort_keys=True)
                    )

                # A combined edit is only valid when BOTH requested attributes
                # clear their own visibility floors.  Passing the whole combo to
                # one aggregate metric hid missing lighting/pose/expression
                # components behind whichever attribute changed most.
                component_edits: Dict[str, Dict[str, float]] = {}
                if "+" in str(vt):
                    component_types = [
                        part.strip() for part in str(vt).split("+") if part.strip()
                    ]
                    # A retry may shift generation strength (for example,
                    # far->medium) to recover identity. It must still be judged
                    # against the validator's ORIGINAL per-component tiers.
                    raw_component_intensity = requested_intensity
                    component_intensities = [
                        part.strip()
                        for part in raw_component_intensity.split("+")
                        if part.strip()
                    ]
                    for component_idx, component_type in enumerate(component_types):
                        component_intensity = (
                            component_intensities[component_idx]
                            if component_idx < len(component_intensities)
                            else inten
                        )
                        try:
                            component_score = float(
                                edit_applied_score(
                                    base_image,
                                    cand["image"],
                                    component_type,
                                    component_intensity,
                                )
                            )
                        except Exception as e:
                            bt.logging.debug(
                                f"component edit score failed "
                                f"{component_type}: {e}"
                            )
                            component_score = 0.0
                        component_floor = float(
                            edit_applied_floor(component_type, component_intensity)
                        )
                        if (
                            is_pose_expression_combo(vt)
                            and "expression" in component_type.lower()
                        ):
                            component_floor = max(
                                component_floor,
                                POSE_EXPR_EXPRESSION_FLOOR,
                            )
                        if (
                            (
                                is_pose_expression_combo(vt)
                                or is_lighting_pose_combo(vt)
                            )
                            and "pose" in component_type.lower()
                            and component_intensity.strip().lower() == "far"
                        ):
                            component_floor = max(component_floor, 0.45)
                        component_edits[component_type] = {
                            "score": component_score,
                            "floor": component_floor,
                        }
                    if component_edits:
                        edit_score = min(
                            result["score"] for result in component_edits.values()
                        )
                        bt.logging.info(
                            "Phase4EditGate"
                            f" | type={vt}"
                            " | components="
                            + ",".join(
                                f"{component}:{result['score']:.4f}/"
                                f"{result['floor']:.4f}"
                                for component, result in component_edits.items()
                            )
                        )
                try:
                    qa = qa_halo_ghost(base_image, cand["image"])
                except Exception as e:
                    bt.logging.debug(f"qa_halo_ghost failed: {e}")
                    qa = {"halo": 0.0, "ghost": 0.0}

                parsed = parsed or {}
                scene_metrics: Dict[str, float] = {}
                if is_pure_background(vt):
                    try:
                        scene_metrics = score_background_scene_change(
                            base_image, cand["image"]
                        )
                        scene_metrics["context_edit_requested"] = _preserves_indoor_context(parsed)
                    except Exception as e:
                        bt.logging.debug(f"background scene gate failed: {e}")
                    bt.logging.info(
                        "Phase4SceneGate"
                        f" | type={vt}"
                        f" | target_env={parsed.get('env') or 'unspecified'}"
                        f" | scene_score={scene_metrics.get('scene_score', 0.0):.4f}"
                        f" | pixel_delta={scene_metrics.get('pixel_delta', 0.0):.4f}"
                        f" | edge_delta={scene_metrics.get('edge_delta', 0.0):.4f}"
                        f" | structure={scene_metrics.get('candidate_structure', 0.0):.4f}"
                        f" | context_edit_requested={scene_metrics.get('context_edit_requested', False)}"
                        f" | scene_floor={_background_scene_floor(scene_metrics):.2f}"
                    )
                acc_key = parsed.get("accessory_key") or cand.get("accessory_key")
                accessory_required = bool(ACCESSORY_VERIFY and acc_key and is_pure_background(vt))
                acc_score = None
                if accessory_required:
                    try:
                        acc_score = float(
                            accessory_present_score(base_image, cand["image"], acc_key)
                        )
                    except Exception as e:
                        bt.logging.debug(f"accessory_present_score failed: {e}")
                        acc_score = 0.0

                # Optional positive evidence; unknown keeps the pixel gate.
                acc_confirmed = False
                if (str(vt).strip().lower() == "background_out" and accessory_required
                        and acc_score is not None and math.isfinite(acc_score)
                        and 0.50 <= acc_score < _accessory_floor(vt)
                        and score is not None and math.isfinite(float(score))
                        and ADAFACE_ABSOLUTE_MIN <= float(score) < ADAFACE_HARD_MAX_BG
                        and geom.get("detector_ok") is True
                        and _remaining_s() > 120
                        and all(math.isfinite(float(scene_metrics.get(k, 0)))
                                and float(scene_metrics.get(k, 0)) >= floor
                                for k, floor in (("scene_score", BACKGROUND_SCENE_MIN),
                                                 ("pixel_delta", BACKGROUND_PIXEL_DELTA_MIN),
                                                 ("edge_delta", BACKGROUND_EDGE_DELTA_MIN)))):
                    from MIID.miner.image_generator import confirm_requested_headscarf
                    confirmation = confirm_requested_headscarf(cand["image"], parsed)
                    acc_confirmed = confirmation.get("confirmed") is True
                    bt.logging.info(
                        f"Phase4AccessoryConfirm | type={vt} pixel_score={acc_score:.4f} "
                        f"confirmed={acc_confirmed} reason={confirmation.get('reason')} "
                        f"winner={confirmation.get('winner')} margin={confirmation.get('margin')}"
                    )

                # Dedupe against already-accepted submissions for this request.
                dup = False
                cand_hash = str(cand.get("image_hash") or "")
                for prev_type, prev_hash, prev in submitted_imgs:
                    if cand_hash and cand_hash == prev_hash:
                        dup = True
                        break
                    if str(prev_type) == str(vt) and near_duplicate(prev, cand["image"]):
                        dup = True
                        break

                ok, gate = _full_gate(
                    score, geom, type_min,
                    var_type=str(vt), intensity=requested_intensity,
                    edit_score=edit_score, qa=qa,
                    accessory_score=acc_score,
                    accessory_required=accessory_required,
                    edit_method=str(cand.get("edit_method") or ""),
                    component_edits=component_edits,
                    scene_metrics=scene_metrics,
                    accessory_confirmed=acc_confirmed,
                    lighting_proof=lighting_proof,
                )
                if ok and dup:
                    ok, gate = False, "REJECT_DUPLICATE"

                decision = _decision_label(gate)
                cand_eff = cand.get("effective_strength")
                if cand_eff is None:
                    cand_eff = effective_strength(resolved_i, vt) * scale
                _log_adaface(
                    var_type=vt,
                    raw_intensity=str(cand.get("raw_intensity") or raw_i),
                    resolved_intensity=inten,
                    strength_scale=float(scale),
                    eff=float(cand_eff),
                    score=score,
                    best=best_so_far if best_so_far is not None else score,
                    branch=branch_name,
                    attempt=attempt_i,
                    geom=geom,
                    gate=gate,
                    decision=decision,
                    edit_applied=edit_score,
                    qa=qa,
                    accessory_score=acc_score,
                )
                if decision != "PASS":
                    _save_rejected_debug_pair(
                        base_image, cand,
                        challenge_id=challenge_id, var_type=str(vt),
                        intensity=str(cand.get("raw_intensity") or raw_i),
                        attempt=attempt_i, score=score, geom=geom,
                        decision=decision, strength_scale=float(scale),
                        eff=float(cand_eff),
                    )
                return {
                    "var": cand, "score": score, "geom": geom,
                    "ok": ok, "gate": gate, "decision": decision,
                    "eff": float(cand_eff), "strength_scale": float(scale),
                    "edit_applied": edit_score, "qa": qa,
                    "requested_intensity": requested_intensity,
                    "lighting_proof": lighting_proof,
                    "accessory_score": acc_score,
                    "accessory_required": accessory_required,
                    "accessory_confirmed": acc_confirmed,
                    "duplicate": dup,
                    "component_edits": component_edits,
                    "scene_metrics": scene_metrics,
                }

            def _submit(var, vt, request):
                """Encrypt + S3 upload one variation; return its reference on success."""
                # Submit under the type the validator requested. Relabelling
                # background_edit to background_in/out left validator 5HbU's
                # grader with no background_edit submission from us (2026-10-01).
                submission_type = str(vt)
                message = f"challenge:{challenge_id}:hash:{var['image_hash']}"
                signature = self.wallet.hotkey.sign(message.encode()).hex()
                if is_timelock_available():
                    encrypted_data = encrypt_image_for_drand(var["image_bytes"], target_round)
                    if encrypted_data is None:
                        bt.logging.warning(f"Phase 4: Encryption failed for {vt}")
                        return None
                else:
                    bt.logging.warning(
                        "Phase 4: Timelock not available, using raw bytes (SANDBOX ONLY)"
                    )
                    encrypted_data = var["image_bytes"]
                s3_key = upload_to_s3(
                    encrypted_data=encrypted_data,
                    miner_hotkey=self.wallet.hotkey.ss58_address,
                    signature=signature,
                    image_hash=var["image_hash"],
                    target_round=target_round,
                    challenge_id=challenge_id,
                    variation_type=submission_type,
                    path_signature=path_signature,
                    seed_image_name=seed_image_name,
                )
                if not s3_key or (
                    USE_S3 and (LOCAL_STORAGE_DIR / str(s3_key)).exists()
                ):
                    if s3_key:
                        bt.logging.warning(
                            f"Phase 4: remote upload failed for {vt}; "
                            "local fallback is not a validator-reachable submission"
                        )
                    return None
                submission = S3Submission(
                    s3_key=s3_key,
                    image_hash=var["image_hash"],
                    signature=signature,
                    variation_type=submission_type,
                    path_signature=path_signature,
                )
                bt.logging.info(
                    f"Phase4Submit | type={vt} hash={var['image_hash'][:12]} "
                    f"submission_type={submission_type}"
                )
                return submission

            def _emit(ev, vt, note: str, slot: int, key) -> bool:
                """Upload one gated candidate and commit its slot bookkeeping."""
                var = ev["var"]
                try:
                    submission = _submit(var, vt, requests[slot])
                except Exception as e:
                    failure_by_slot[slot] = f"submit_error:{type(e).__name__}"
                    bt.logging.error(
                        f"Phase4Submit | type={vt} slot={slot} failed: {e}"
                    )
                    return False
                if submission is not None:
                    # Commit response + slot state together only after the remote
                    # upload returned a reference; final recovery cannot duplicate
                    # a slot whose response object was already appended.
                    s3_submissions.append(submission)
                    submitted_slots.add(key)
                    archive_vars.append(dict(
                        var,
                        archive_note=str(note),
                        archive_slot=int(slot),
                        archive_ada=ev.get("score"),
                        archive_edit=ev.get("edit_applied"),
                        archive_challenge=str(challenge_id),
                        archive_request_intensity=str(ev.get("requested_intensity") or ""),
                    ))
                    try:
                        submitted_imgs.append(
                            (str(vt), str(var.get("image_hash") or ""), var["image"])
                        )
                    except Exception:
                        pass
                    failure_by_slot.pop(slot, None)
                    bt.logging.info(
                        f"Phase4Final | type={vt} decision={note} "
                        f"adaface={_fmt(ev.get('score'))} "
                        f"edit_applied={_fmt(ev.get('edit_applied'))} "
                        f"accessory={_fmt(ev.get('accessory_score'))} "
                        f"method={var.get('edit_method')}"
                    )
                    bt.logging.info(
                        "Phase4CommitTrace | " + json.dumps({
                            "challenge_id": str(challenge_id),
                            "slot": int(slot),
                            "variation_type": str(vt),
                            "requested_intensity": ev.get("requested_intensity"),
                            "image_hash": str(var.get("image_hash") or ""),
                            "decision": str(note),
                            "method": str(var.get("edit_method") or ""),
                        }, separators=(",", ":"), sort_keys=True)
                    )
                    _vtl = str(vt).lower()
                    _is_screen = "screen" in _vtl and "+" not in _vtl
                    if PL_SELF_CHECK and _is_screen and self_check_kind == "pl":
                        threading.Thread(
                            target=_pl_self_check,
                            args=(self.wallet, var["image"], var.get("screen_replay"), vt),
                            daemon=True,
                        ).start()
                    elif (
                        AI_SELF_CHECK and not _is_screen and self_check_kind == "ai"
                        and not ai_checked[0] and str(vt) == ai_target_vt
                    ):
                        ai_checked[0] = True
                        threading.Thread(
                            target=_ai_self_check,
                            args=(
                                self.wallet, var["image"], str(vt),
                                str(ev.get("requested_intensity") or ""),
                                str(var.get("edit_method") or ""),
                            ),
                            daemon=True,
                        ).start()
                    return True
                return False

            def _required_qa_ok(ev, vt) -> bool:
                """Dedupe, artifact, accessory and scene-change checks that every
                submit path must pass. Shared by _do_submit and the retry budget,
                so the budget never stops retrying on a candidate the submit step
                will refuse (2026-09-26: 18 empty slots since 09-23, 17 of them
                background_out, e.g. ada=0.805 with accessory=0.53)."""
                try:
                    qa = ev["qa"]
                    ok = (
                        not ev["duplicate"]
                        and all(math.isfinite(float(qa[k])) for k in ("halo", "ghost"))
                        and qa_passes(qa, vt, str(ev["var"].get("edit_method") or ""))[0]
                        and math.isfinite(float(ev["edit_applied"]))
                    )
                    if str(ev["var"].get("edit_method") or "") == "cv_relight_medium_directional":
                        ok = ok and _pure_cv_lighting_visible(
                            vt, ev.get("requested_intensity"), ev.get("edit_applied"),
                            "cv_relight_medium_directional", ev.get("lighting_proof"),
                        )
                    if str(ev["var"].get("edit_method") or "") == "cv_relight_tiered":
                        ok = ok and _tiered_lighting_visible(
                            vt, ev.get("requested_intensity"), ev.get("edit_applied"),
                            ev.get("lighting_proof"),
                        )
                    if ev["accessory_required"]:
                        accessory = float(ev["accessory_score"])
                        ok = ok and _accessory_passes(vt, accessory, ev.get("accessory_confirmed"))
                    if is_pure_background(vt):
                        scene = ev["scene_metrics"]
                        ok = ok and all(
                            math.isfinite(float(scene[k])) and float(scene[k]) >= floor
                            for k, floor in (
                                ("scene_score", _background_scene_floor(scene)),
                                ("pixel_delta", BACKGROUND_PIXEL_DELTA_MIN),
                                ("edge_delta", _background_edge_floor(scene)),
                            )
                        )
                    return bool(ok)
                except (KeyError, TypeError, ValueError, OverflowError):
                    return False

            def _do_submit(
                ev, vt, note: str, slot: int = -1, last_resort: bool = False,
                floor_override: Optional[float] = None,
            ) -> bool:
                """Submit one candidate per slot; fallbacks cannot bypass required QA.

                ``last_resort`` is passed only by the end-of-request sweep. It lowers
                the identity floor to LAST_RESORT_ADAFACE_MIN and skips the
                identity-band / edit-strength gates, but NOT face detection and NOT
                the required QA block (dedupe, artifacts, accessory, scene change).
                """
                key = (slot, str(vt))
                if key in submitted_slots:
                    return True
                score = ev.get("score")
                try:
                    score_f = float(score)
                except (TypeError, ValueError, OverflowError):
                    score_f = float("nan")
                detector_ok = bool((ev.get("geom") or {}).get("detector_ok"))
                identity_floor = (
                    LAST_RESORT_ADAFACE_MIN if last_resort else ADAFACE_ABSOLUTE_MIN
                )
                if last_resort and floor_override is not None:
                    identity_floor = float(floor_override)
                identity_floor = max(ADAFACE_ABSOLUTE_MIN, identity_floor)
                prior_reason = failure_by_slot.get(slot, "none")
                if (
                    not math.isfinite(score_f)
                    or score_f < identity_floor
                    or not detector_ok
                ):
                    failure_by_slot[slot] = "below_adaface_min"
                    bt.logging.warning(
                        f"Phase4IdentityBlock | type={vt} slot={slot} "
                        f"adaface={_fmt(score)} detector_ok={detector_ok} "
                        f"min={identity_floor:.2f} last_resort={int(last_resort)}; "
                        "not submitting below AdaFace min / ungradeable face"
                    )
                    return False
                # Evaluation may stop at an identity-band retry before reaching
                # structural QA. Recheck it even for SUBMIT_BEST / upload retries.
                required_ok = _required_qa_ok(ev, vt)
                if not required_ok:
                    failure_by_slot[slot] = "required_qa_failed"
                    bt.logging.warning(
                        f"Phase4RequiredQABlock | type={vt} slot={slot} note={note}; "
                        "scene/accessory/artifact/dedupe checks must pass"
                    )
                    return False
                if last_resort:
                    # Face detected, identity above the last-resort floor, and the
                    # required QA block passed. Only the band/edit-strength gates
                    # refused this slot; a gradeable image beats a certain zero.
                    bt.logging.warning(
                        f"Phase4LastResortFill | type={vt} slot={slot} "
                        f"adaface={_fmt(score)} "
                        f"edit_applied={_fmt(ev.get('edit_applied'))} "
                        f"prior_reason={prior_reason}; identity-band/edit gates "
                        "bypassed, required QA passed"
                    )
                    return _emit(ev, vt, note, slot, key)
                # LE fallbacks must meet each original component floor, not only
                # the weaker aggregate SUBMIT_MIN (far lighting needs 0.18).
                if {part.strip().lower() for part in str(vt).split("+")} == {"lighting_edit", "expression_edit"}:
                    components = ev.get("component_edits") or {}
                    try:
                        le_edits_ok = all(
                            math.isfinite(float(components[name]["score"]))
                            and math.isfinite(float(components[name]["floor"]))
                            and float(components[name]["floor"]) > 0
                            and float(components[name]["score"]) >= float(components[name]["floor"])
                            for name in ("lighting_edit", "expression_edit")
                        )
                    except (KeyError, TypeError, ValueError, OverflowError):
                        le_edits_ok = False
                    if not le_edits_ok:
                        failure_by_slot[slot] = "fail_edit_skip"
                        bt.logging.warning(
                            f"Phase4LeEditBlock | type={vt} slot={slot} adaface={_fmt(score)} "
                            f"note={note}; both original requested component floors must pass"
                        )
                        return False
                # PE/LP fallbacks must not bypass the original two-component gate.
                # A strong expression cannot compensate for a missing head turn.
                if is_pose_expression_combo(vt) or is_lighting_pose_combo(vt):
                    components = ev.get("component_edits") or {}
                    required_components = (
                        ("pose_edit", "expression_edit") if is_pose_expression_combo(vt)
                        else ("lighting_edit", "pose_edit")
                    )
                    try:
                        pe_edits_ok = all(
                            math.isfinite(float(components[name]["score"]))
                            and math.isfinite(float(components[name]["floor"]))
                            and float(components[name]["floor"]) > 0
                            and float(components[name]["score"]) >= float(components[name]["floor"])
                            for name in required_components
                        )
                    except (KeyError, TypeError, ValueError, OverflowError):
                        pe_edits_ok = False
                    if not pe_edits_ok:
                        failure_by_slot[slot] = "fail_edit_skip"
                        bt.logging.warning(
                            f"Phase4{'Pe' if is_pose_expression_combo(vt) else 'Lp'}EditBlock | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} note={note}; "
                            "both original requested component floors must pass"
                        )
                        return False
                # 2026-09-06 plan: top-reward miners SUBMIT BG_in/out at ada
                # 0.85–0.92 with CLEAR scene (edit high) and get val=0 — not empty.
                # Only skip when ada>0.78 AND edit is weak (true near-copy).
                # Strong scene (edit>=SUBMIT_MIN_BG) may submit up to HARD_MAX_BG.
                vt_l = str(vt).lower()
                is_le_type = "lighting" in vt_l
                visible_cv_lighting = (
                    0 <= slot < len(requests)
                    and _pure_cv_lighting_visible(
                        vt, ev.get("requested_intensity"), ev.get("edit_applied"),
                        str((ev.get("var") or {}).get("edit_method") or ""),
                        ev.get("lighting_proof"),
                    )
                )
                try:
                    _edit_pre = float(ev.get("edit_applied"))
                except (TypeError, ValueError, OverflowError):
                    _edit_pre = float("nan")
                # The retry loop already aims background_in at ADAFACE_TARGET_MAX_BG_IN
                # (0.90) because an indoor scene swap legitimately leaves the face
                # untouched, but this submit gate used the generic 0.78 ceiling and
                # threw those results away. Network grading for background_in peaks
                # exactly where the retry loop aims: the 0.85-0.90 band scores 0.64
                # mean over 127 samples, against 0.20 at 0.75-0.80. Align the gate
                # with the target so a high-identity indoor swap can actually ship.
                bg_submit_max = (
                    ADAFACE_TARGET_MAX_BG_IN
                    if str(vt).strip().lower() == "background_in"
                    else ADAFACE_TARGET_MAX_BG
                )
                if (
                    is_pure_background(vt)
                    and math.isfinite(score_f)
                    and score_f > bg_submit_max
                ):
                    # tank 20260908: BG_edit HighAda id~0.7864 landed board val=0/-0.2
                    # and diluted score to 0.05. Tops BG_edit val>0=100% at mid-band.
                    # Never HighAda-submit BG_edit — empty > FAIL_EDIT ridge.
                    if str(vt).strip().lower() == "background_edit":
                        failure_by_slot[slot] = "bg_too_similar_skip"
                        bt.logging.warning(
                            f"Phase4BgTooSimilarSkip | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} edit_applied={_fmt(_edit_pre)} "
                            f"note={note} > TARGET_MAX_BG={bg_submit_max:.2f}; "
                            "BG_edit HighAda blocked (FAIL_EDIT ridge destroys score)"
                        )
                        return False
                    bg_clear = (
                        math.isfinite(_edit_pre)
                        and _edit_pre >= EDIT_APPLIED_SUBMIT_MIN_BG
                        and score_f <= ADAFACE_HIGHADA_MAX_BG
                    )
                    if bg_clear:
                        bt.logging.warning(
                            f"Phase4BgHighAdaSubmit | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} edit_applied={_fmt(_edit_pre)} "
                            f"note={note} > TARGET_MAX_BG={bg_submit_max:.2f} "
                            f"but scene clear (edit>={EDIT_APPLIED_SUBMIT_MIN_BG:.2f}); "
                            "BG_in/out HighAda keep nsub/id (industry val~0)"
                        )
                    else:
                        failure_by_slot[slot] = "bg_too_similar_skip"
                        bt.logging.warning(
                            f"Phase4BgTooSimilarSkip | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} edit_applied={_fmt(_edit_pre)} "
                            f"note={note} > TARGET_MAX_BG={bg_submit_max:.2f}; "
                            "leaving unfilled rather than FAIL_EDIT near-copy"
                        )
                        return False
                # LE: tops score val>0 with id often 0.74–0.87 when lighting visible.
                # Skip only when ada>0.78 AND edit weak (<SUBMIT_MIN).
                if (
                    is_le_type
                    and math.isfinite(score_f)
                    and score_f > ADAFACE_TARGET_MAX_LE
                    and not visible_cv_lighting
                ):
                    # reward 20260907: allow HighAda ~0.82–0.86 WITH strong edit>=0.08
                    # so LE isn't forced empty then mid-band (tops pattern).
                    le_clear = (
                        math.isfinite(_edit_pre)
                        and _edit_pre >= EDIT_APPLIED_SUBMIT_MIN
                        and score_f <= ADAFACE_HIGHADA_MAX_LE
                    )
                    if le_clear:
                        bt.logging.warning(
                            f"Phase4LeHighAdaSubmit | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} edit_applied={_fmt(_edit_pre)} "
                            f"note={note} > TARGET_MAX_LE={ADAFACE_TARGET_MAX_LE:.2f} "
                            f"but lighting/edit visible (edit>={EDIT_APPLIED_SUBMIT_MIN:.2f}); "
                            f"submit HighAda<= {ADAFACE_HIGHADA_MAX_LE:.2f} to keep nsub/id"
                        )
                    else:
                        failure_by_slot[slot] = "le_too_similar_skip"
                        bt.logging.warning(
                            f"Phase4LeTooSimilarSkip | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} edit_applied={_fmt(_edit_pre)} "
                            f"note={note} > TARGET_MAX_LE={ADAFACE_TARGET_MAX_LE:.2f}; "
                            "leaving unfilled rather than FAIL_EDIT near-copy"
                        )
                        return False
                # Near-zero edit_applied SUBMIT_BEST = FAIL_EDIT. Close the hole
                # for LE/BG and PE/LP (live 18:36: PE SUBMIT_BEST edit=0.0132
                # after NO_EDIT_APPLIED). Prefer unfilled over val<=0 upload.
                try:
                    edit_f = float(ev.get("edit_applied"))
                except (TypeError, ValueError, OverflowError):
                    edit_f = float("nan")
                is_pe_lp = (
                    is_pose_expression_combo(vt)
                    or is_lighting_pose_combo(vt)
                    or is_lighting_expression_combo(vt)
                )
                edit_min = (
                    EDIT_APPLIED_SUBMIT_MIN_BG
                    if is_pure_background(vt)
                    else EDIT_APPLIED_SUBMIT_MIN
                )
                if (
                    (is_pure_background(vt) or is_le_type or is_pe_lp)
                    and math.isfinite(edit_f)
                    and edit_f < edit_min
                    and not visible_cv_lighting
                ):
                    # Recover fill (2026-09-06): after escalate exhausted
                    # (SUBMIT_BEST), mid-band ada [0.60,0.78] should SUBMIT
                    # rather than *TooSimilarSkip/fail_edit empty.
                    # LE/BG: only skip if ada>0.78 (handled above) OR edit<HARD_SKIP.
                    # PE/combos: require edit>=RECOVER_MIN (0.05). Never submit ~0.01.
                    mid_band = (
                        math.isfinite(score_f)
                        and ADAFACE_ABSOLUTE_MIN <= score_f <= ADAFACE_TARGET_MAX_LE
                    )
                    is_submit_best = str(note) in (
                        "SUBMIT_BEST",
                        "SUBMIT_BEST_MIDBAND_FALLBACK",
                    )
                    if edit_f < EDIT_APPLIED_HARD_SKIP:
                        failure_by_slot[slot] = "fail_edit_skip"
                        bt.logging.warning(
                            f"Phase4FailEditSkip | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} edit_applied={_fmt(edit_f)} "
                            f"note={note} < HARD_SKIP={EDIT_APPLIED_HARD_SKIP:.2f}; "
                            "leaving unfilled rather than FAIL_EDIT near-copy"
                        )
                        return False
                    le_bg = is_pure_background(vt) or is_le_type
                    # reward 20260907: kill fail_edit_skip empties on PE/LE —
                    # recover visible edit>=0.08 while aiming ada 0.65–0.72 (pref 0.70).
                    # Still never submit ~0.01; HARD_SKIP remains absolute near-copy floor.
                    pe_mid_fill = (
                        is_pe_lp
                        and math.isfinite(score_f)
                        and score_f >= 0.65
                        and score_f <= ADAFACE_TARGET_MAX_LE
                        and edit_f >= EDIT_APPLIED_SUBMIT_MIN
                    )
                    # SUBMIT_BEST escalate-exhausted: allow edit>=RECOVER if mid-band,
                    # but prefer SUBMIT_MIN when available (pe_mid_fill / le_bg+0.08).
                    # bgval 20260908: PE ada 0.6346 edit 0.0646 was fail_edit empty
                    # (needed ada>=0.65). Soften recover aim to >=0.62 with edit>=0.05
                    # on SUBMIT_BEST; retries still target edit>=0.08 / ada>=0.65.
                    # HARD_SKIP 0.03 unchanged (blocks ~0.01 copies).
                    # bgmid 20260908: LE edit 0.0544 skipped (needed ada>=0.65). Align
                    # LE FailEditRecover with PE: ada>=0.62 + edit>=0.05 on SUBMIT_BEST.
                    # HARD_SKIP 0.03 unchanged. Prefer edit>=0.08 when available.
                    recover_ok = (
                        is_submit_best
                        and mid_band
                        and (
                            pe_mid_fill
                            or (le_bg and edit_f >= EDIT_APPLIED_SUBMIT_MIN)
                            or (
                                le_bg
                                and edit_f >= EDIT_APPLIED_RECOVER_MIN
                                and score_f >= 0.62
                            )
                            or ((not le_bg) and edit_f >= EDIT_APPLIED_SUBMIT_MIN)
                            or (
                                (not le_bg)
                                and edit_f >= EDIT_APPLIED_RECOVER_MIN
                                and score_f >= 0.62
                            )
                        )
                    )
                    if recover_ok:
                        bt.logging.warning(
                            f"Phase4FailEditRecover | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} edit_applied={_fmt(edit_f)} "
                            f"note={note} < SUBMIT_MIN={edit_min:.2f} but "
                            f"escalate-exhausted mid-band; submitting to "
                            "avoid empty-slot nsub crash"
                        )
                    else:
                        failure_by_slot[slot] = "fail_edit_skip"
                        bt.logging.warning(
                            f"Phase4FailEditSkip | type={vt} slot={slot} "
                            f"adaface={_fmt(score)} edit_applied={_fmt(edit_f)} "
                            f"note={note} < SUBMIT_MIN={edit_min:.2f}; "
                            "leaving unfilled rather than FAIL_EDIT near-zero edit"
                        )
                        return False
                return _emit(ev, vt, note, slot, key)

            def _qa_pair(cand, vt, label):
                # PNG diagnostics are useful for opt-in rejection analysis, but
                # encoding them between generation slots steals deadline from
                # requested submissions in production.
                if not SAVE_REJECTED:
                    return
                try:
                    pair = side_by_side(base_image, cand["image"])
                    safe = str(vt).replace("+", "_").replace("/", "_").replace(" ", "_")
                    out = IMAGE_SAVE_ROOT / f"qa_{challenge_id[:24]}_{safe}_{label}.png"
                    IMAGE_SAVE_ROOT.mkdir(parents=True, exist_ok=True)
                    pair.save(out, format="PNG")
                except Exception as e:
                    bt.logging.debug(f"QA side-by-side skipped: {e}")

            # ========== PASS 1: one attempt per type (easy-first), NO retries ==========
            _budget_note = ", ".join(
                f"{vt}:{type_max_retries(vt)}"
                for vt in dict.fromkeys(_req_type(r) for r in requests)
            )
            bt.logging.info(
                f"Phase4Pass1 | first attempt for all {n_req} variation(s); "
                f"retries deferred (max_retries={max_retries}, "
                f"per_type={_budget_note})"
            )
            for idx, req in enumerate(requests):
                var_type = "unknown"
                try:
                    var_type = _req_type(req)
                    is_combined = "+" in str(var_type)
                    type_min_sim = _type_min(var_type)
                    # Gate-directed retries are budgeted per type: see
                    # type_max_retries(). The technical-retry loop below keeps
                    # the global allowance.
                    slot_max_retries = type_max_retries(var_type)
                except Exception as e:
                    failure_by_slot[idx] = f"request_error:{type(e).__name__}"
                    bt.logging.error(
                        f"Phase4Pass1 | invalid request slot={idx}: {e}; "
                        "continuing batch"
                    )
                    continue
                # Phase 5 C1 (2026-10-19): real screen captures are retired; the
                # validator requests a SYNTHETIC screen_replay (device + >=2 cues)
                # that must fool PL v3. Reputation = (face + screen)/2, and an
                # empty slot is identity 0 in KAV, so this slot is generated
                # like any other (MIID/miner/screen_replay.py composer).
                try:
                    rem = _remaining_s()
                    required = _required_attempt_seconds(var_type)
                    # Never break the batch here: a later CV item may still fit.
                    # Name only this slot as timed out if generation plus its own
                    # submission tail cannot safely finish before the deadline.
                    if rem < required:
                        timed_out_slots.add(idx)
                        failure_by_slot[idx] = "timeout_before_generation"
                        bt.logging.warning(
                            f"Phase4Timeout | slot={idx} type={var_type} "
                            f"remaining_s={rem:.0f} required_s={required:.0f}; "
                            "continuing to later cheaper slots"
                        )
                        continue

                    is_bg = is_pure_background(var_type)
                    try:
                        parsed = parse_variation_request(
                            req, subject_gender, challenge_id=challenge_id,
                        )
                    except Exception as e:
                        parsed = {}
                        bt.logging.warning(
                            f"Phase4Req | metadata parse failed type={var_type}: {e}; "
                            "generation will retry from the raw request"
                        )
                    bt.logging.info(
                        "Phase4Req"
                        f" | type={var_type}"
                        f" | intensity={_req_intensity(req)}"
                        f" | accessory={accessory_log_label(parsed)}"
                        f" | env={parsed.get('env') or 'unspecified'}"
                        f" | spec={_req_semantics(req)}"
                    )
                    ev = None
                    fallback_ev = None
                    retries_used = 0
                    # Technical failures (generation, encoding, or grading) must
                    # not silently lose a request slot. They consume the same
                    # strict two-retry allowance as gate-directed retries.
                    for attempt_no in range(0, max_retries + 1):
                        if attempt_no > 0:
                            rem = _remaining_s()
                            required = _required_attempt_seconds(var_type)
                            if rem < required:
                                timed_out_slots.add(idx)
                                failure_by_slot[idx] = "timeout_during_generation_retries"
                                bt.logging.warning(
                                    f"Phase4Timeout | slot={idx} type={var_type} "
                                    f"technical_retry={attempt_no}/{max_retries} "
                                    f"remaining_s={rem:.0f} required_s={required:.0f}"
                                )
                                break
                            bt.logging.info(
                                f"Phase4Retry | type={var_type} "
                                f"technical_retry={attempt_no}/{max_retries}"
                            )
                        attempt_started = time.monotonic()
                        try:
                            var = generate_one_variation(
                                base_image, req,
                                seed_filename=image_request.image_filename,
                                identity_boost=(not is_bg) or is_combined,
                                geometry_lock=is_combined or is_bg,
                                sequential_combo=True if is_combined else False,
                                edit_method="auto",
                                challenge_id=challenge_id,
                            )
                            if not self.is_valid_image_bytes(var["image_bytes"]):
                                failure_by_slot[idx] = f"invalid_image_{attempt_no}"
                                bt.logging.warning(
                                    f"Phase4Pass1 | invalid image type={var_type} "
                                    f"attempt={attempt_no}/{max_retries}"
                                )
                                continue

                            raw_intensity = str(var.get("raw_intensity") or "medium")
                            resolved_intensity = str(
                                var.get("resolved_intensity")
                                or var.get("intensity")
                                or "medium"
                            )
                            strength_scale = float(var.get("strength_scale", 1.0))
                            # Preserve a valid generated image even if local scoring
                            # fails; completeness still requires the best available
                            # attempt after the bounded retries.
                            fallback_ev = {
                                "var": var,
                                "score": None,
                                "geom": {},
                                "ok": False,
                                "gate": "EVAL_ERROR",
                                "decision": "REJECT_EVAL_ERROR",
                                "eff": float(var.get("effective_strength") or 0.0),
                                "strength_scale": strength_scale,
                                "edit_applied": 0.0,
                                "qa": {},
                                "accessory_score": None,
                            }
                            best_by_slot[idx] = fallback_ev
                            ev = _eval(
                                var, var_type, raw_intensity, resolved_intensity,
                                strength_scale, attempt_no,
                                "pass1" if attempt_no == 0 else f"technical_retry{attempt_no}",
                                type_min_sim, parsed=parsed,
                            )
                            retries_used = attempt_no
                            best_by_slot[idx] = ev
                            _qa_pair(
                                var, var_type,
                                "pass1" if attempt_no == 0 else f"technical_retry{attempt_no}",
                            )
                            break
                        except Exception as e:
                            failure_by_slot[idx] = (
                                f"generation_error:{type(e).__name__}"
                            )
                            bt.logging.error(
                                f"Phase4Pass1 | error type={var_type} "
                                f"attempt={attempt_no}/{max_retries}: {e}"
                            )
                            # 2026-09-24: 712 "Cannot copy out of meta tensor" errors were
                            # logged here as one line with no origin; the traceback is what
                            # would have named the caller in one look.
                            bt.logging.debug(
                                f"Phase4Pass1 | traceback type={var_type}:\n{traceback.format_exc()}"
                            )
                        finally:
                            _record_attempt_cost(attempt_started)

                    if ev is None:
                        if fallback_ev is not None:
                            if _remaining_s() < submit_margin:
                                timed_out_slots.add(idx)
                                failure_by_slot[idx] = "timeout_before_unscored_submit"
                            elif not _do_submit(
                                fallback_ev, var_type,
                                "SUBMIT_BEST_UNSCORED", idx,
                            ):
                                failure_by_slot.setdefault(idx, "upload_failed")
                        continue

                    soft_pass = bool(
                        ev["ok"] and retries_used < max_retries
                        and _id_soft_retry_wanted(
                            var_type, raw_intensity, ev.get("score"), _remaining_s(),
                            strict=canary["id_strict"],
                        )
                    )
                    if soft_pass:
                        bt.logging.info(
                            f"Phase4IdSoft | type={var_type} slot={idx} "
                            f"ada={_fmt(ev['score'])} < target "
                            f"{_id_soft_target_for(var_type, canary['id_strict']):.2f}; "
                            "identity-first retry queued, first pass kept as fallback"
                        )
                    if ev["ok"] and not soft_pass:
                        if _remaining_s() < submit_margin:
                            timed_out_slots.add(idx)
                            failure_by_slot[idx] = "timeout_before_pass_submit"
                        elif not _do_submit(ev, var_type, "PASS_SUBMIT", idx):
                            failure_by_slot.setdefault(idx, "upload_failed")
                    elif retries_used < max_retries:
                        pending_retry.append({
                            "req": req,
                            "slot": idx,
                            "var_type": var_type,
                            "raw_intensity": raw_intensity,
                            "resolved_intensity": resolved_intensity,
                            "first_var": var,
                            "first_ev": ev,
                            "type_min_sim": type_min_sim,
                            "strength_scale": strength_scale,
                            "parsed": parsed,
                            "retries_used": retries_used,
                            "max_retries": slot_max_retries,
                            "soft_pass": soft_pass,
                        })
                        bt.logging.info(
                            f"Phase4Pass1 | type={var_type} decision={ev['decision']} "
                            f"ada={_fmt(ev['score'])} → queued for retry"
                        )
                    else:
                        if _remaining_s() < submit_margin:
                            timed_out_slots.add(idx)
                            failure_by_slot[idx] = "timeout_before_submit_best"
                        elif not _do_submit(ev, var_type, "SUBMIT_BEST", idx):
                            failure_by_slot.setdefault(idx, "upload_failed")
                except Exception as e:
                    bt.logging.error(f"Phase4Pass1 | error {var_type}: {e}")
                    failure_by_slot[idx] = f"generation_error:{type(e).__name__}"
                    continue

            # ========== PASS 2: per-slot retries (at most max_retries) ==========
            if max_retries > 0 and pending_retry:
                # Retry the highest-value slot first: the board's top-10 average
                # +0.98 on lighting_edit+pose_edit — the single largest scoring
                # type — so its retries must never be the ones a shrinking
                # budget trims away. Other combos next; singles last (their
                # first-pass acceptance is already high).
                def _retry_priority(it):
                    vt = str(it.get("var_type", "")).lower()
                    first_ev = it.get("first_ev") or {}
                    score = first_ev.get("score")
                    score_f = float(score) if score is not None else -1.0
                    identity_below = (
                        score is None or score_f < float(min_sim)
                    )
                    components = first_ev.get("component_edits") or {}
                    is_combo = "+" in vt
                    missing_component = bool(
                        is_combo
                        and (
                            not components
                            or any(
                                float(result.get("score") or 0.0)
                                < float(result.get("floor") or 0.0)
                                for result in components.values()
                            )
                        )
                    )
                    # A missing/non-finite embedding or a score below the hard
                    # identity floor becomes validator id=0/FAIL_ID. Recover it
                    # before spending a backlog-limited retry on softer misses.
                    if not math.isfinite(score_f) or score_f < ADAFACE_ABSOLUTE_MIN:
                        return (-1, score_f if math.isfinite(score_f) else -1.0)
                    # Lighting+pose is the top-10 separator, so its recovery
                    # remains first even when a validator is queued.
                    if "lighting" in vt and "pose" in vt:
                        return (0, 0.0)
                    # Under one queued validator, two scene-valid backgrounds at
                    # .6769/.6132 lost the sole retry to PE and were submitted
                    # outside the background hard identity band. Recover the
                    # closest hard-band background miss before lower-priority
                    # combined edits; LP remains first.
                    if (
                        is_pure_background(vt)
                        and score is not None
                        and (
                            score_f < float(ADAFACE_HARD_MIN_BG)
                            or score_f >= float(ADAFACE_HARD_MAX_BG)
                        )
                    ):
                        hard_gap = (
                            float(ADAFACE_HARD_MIN_BG) - score_f
                            if score_f < float(ADAFACE_HARD_MIN_BG)
                            else score_f - float(ADAFACE_HARD_MAX_BG)
                        )
                        return (1, hard_gap)
                    # Other combined semantic misses or sub-validator identity
                    # are certain failures. Retry them before validator-band BG.
                    if is_combo and (missing_component or identity_below):
                        return (2, score_f)
                    if is_pure_background(vt) and identity_below:
                        return (3, score_f)
                    if is_pure_background(vt):
                        return (4, score_f)
                    if is_combo:
                        return (5, score_f)
                    return (6, score_f)
                pending_retry.sort(key=_retry_priority)
                bt.logging.info(
                    f"Phase4Pass2 | {len(pending_retry)} candidate(s) for compliance retry "
                    f"(remaining_s={_remaining_s():.0f})"
                )

            def _candidate_rank(ev, vt, type_min):
                """Prefer a true two-gate PASS, then the closest useful fallback."""
                score = ev.get("score")
                score_f = float(score) if score is not None else -1.0
                if is_pure_background(vt):
                    target = (
                        score is not None
                        and ADAFACE_TARGET_MIN_BG <= score_f <= ADAFACE_TARGET_MAX_BG
                    )
                    hard_ok = (
                        score is not None
                        and ADAFACE_HARD_MIN_BG <= score_f < ADAFACE_HARD_MAX_BG
                    )
                    if score is None:
                        target_distance = 10.0
                    elif score_f < ADAFACE_TARGET_MIN_BG:
                        target_distance = ADAFACE_TARGET_MIN_BG - score_f
                    elif score_f > ADAFACE_TARGET_MAX_BG:
                        target_distance = score_f - ADAFACE_TARGET_MAX_BG
                    else:
                        target_distance = 0.0
                    scene = ev.get("scene_metrics") or {}
                    scene_ok = (
                        float(scene.get("scene_score", 0.0)) >= _background_scene_floor(scene)
                        and float(scene.get("pixel_delta", 0.0))
                        >= BACKGROUND_PIXEL_DELTA_MIN
                        and float(scene.get("edge_delta", 0.0))
                        >= _background_edge_floor(scene)
                    )
                    detector_ok = bool((ev.get("geom") or {}).get("detector_ok"))
                    accessory_required = bool(ev.get("accessory_required"))
                    accessory_score = ev.get("accessory_score")
                    accessory_ok = (
                        not accessory_required
                        or (
                            accessory_score is not None
                            and _accessory_passes(vt, accessory_score, ev.get("accessory_confirmed"))
                        )
                    )
                    try:
                        qa_ok, _ = qa_passes(
                            ev.get("qa") or {},
                            vt,
                            str((ev.get("var") or {}).get("edit_method") or ""),
                        )
                    except Exception:
                        qa_ok = False
                    duplicate_ok = not bool(ev.get("duplicate"))
                    edit_compliance_ok = (
                        scene_ok
                        and detector_ok
                        and accessory_ok
                        and qa_ok
                        and duplicate_ok
                    )
                    core_ok = edit_compliance_ok and hard_ok
                    # After retries are exhausted, retain a scene-valid candidate
                    # that still clears the validator's 0.60 identity floor over a
                    # locally prettier face whose scene/accessory gate failed. It is
                    # still rejected locally (ok=False); this only defines SUBMIT_BEST.
                    # Cap at TARGET_MAX_BG: ada>0.78 near-copies are FAIL_EDIT, not
                    # "viable" — _do_submit will skip them rather than upload.
                    validator_viable = (
                        edit_compliance_ok
                        and score is not None
                        and score_f >= min_sim
                        and score_f <= ADAFACE_TARGET_MAX_BG
                    )
                    return (
                        int(bool(ev.get("ok"))),
                        int(core_ok),
                        int(validator_viable),
                        int(hard_ok),
                        int(edit_compliance_ok),
                        int(scene_ok),
                        int(detector_ok),
                        int(accessory_ok),
                        int(qa_ok),
                        int(duplicate_ok),
                        int(target),
                        -target_distance,
                        float(scene.get("scene_score", 0.0)),
                        float(ev.get("edit_applied") or 0.0),
                        -_geom_max_delta(ev.get("geom")),
                    )
                elif is_pose_expression_combo(vt):
                    upper = ADAFACE_MAX_POSE_EXPR
                else:
                    upper = ADAFACE_MAX
                in_band = score is not None and type_min <= score_f < upper
                if score is None:
                    band_distance = 10.0
                elif score_f < type_min:
                    band_distance = type_min - score_f
                elif score_f >= upper:
                    band_distance = score_f - upper
                else:
                    band_distance = 0.0
                edit = float(ev.get("edit_applied") or 0.0)
                accessory = float(ev.get("accessory_score") or 0.0)
                detector = bool((ev.get("geom") or {}).get("detector_ok"))
                components = ev.get("component_edits") or {}
                component_margins = [
                    float(result.get("score") or 0.0)
                    / max(float(result.get("floor") or 0.0), 1e-6)
                    for result in components.values()
                ]
                weakest_component = min(component_margins) if component_margins else edit
                components_ok = not component_margins or weakest_component >= 1.0
                validator_viable = score is not None and score_f >= min_sim
                under_upper = score is not None and score_f < upper
                semantic_viable = bool(validator_viable and under_upper)
                above_upper = bool(validator_viable and not under_upper)
                # Absolute floor is sacred: never prefer a below-0.60 candidate
                # that merely has components over a retry that cleared 0.60
                # (2026-09-05 dual: PE IdentityBlock kept 0.5090 over 0.6204).
                hard_identity_viable = (
                    score is not None and score_f >= ADAFACE_ABSOLUTE_MIN
                )
                # Prefer candidates that would actually SUBMIT (not *Skip):
                # 2026-09-08 pe: mid-band PE/LE with edit>=0.08 outranks near-copy
                # high-ada (edit 0.014 HARD_SKIP empties / FAIL_EDIT). HARD_SKIP
                # stays 0.03 — never rank below it as fillable.
                edit_hard_ok = edit >= EDIT_APPLIED_HARD_SKIP
                edit_submit_ok = edit >= EDIT_APPLIED_RECOVER_MIN
                edit_strong_ok = edit >= EDIT_APPLIED_SUBMIT_MIN
                le_mid_ok = True
                if "lighting" in str(vt).lower():
                    le_mid_ok = score_f <= ADAFACE_TARGET_MAX_LE
                if is_pure_background(vt):
                    # tank: BG_edit mid-band ends at 0.74 (avoid FAIL_EDIT ridge)
                    if str(vt).strip().lower() == "background_edit":
                        le_mid_ok = score_f <= ADAFACE_TARGET_MAX_BG_EDIT
                    else:
                        le_mid_ok = score_f <= ADAFACE_TARGET_MAX_BG
                # PE/LE/LP: require edit>=0.08 for fill_viable (kill near-copy rank wins).
                _face_combo = (
                    is_pose_expression_combo(vt)
                    or is_lighting_expression_combo(vt)
                    or is_lighting_pose_combo(vt)
                    or "lighting" in str(vt).lower()
                )
                fill_edit_ok = edit_strong_ok if _face_combo else edit_submit_ok
                fill_viable = bool(
                    hard_identity_viable
                    and fill_edit_ok
                    and le_mid_ok
                    and under_upper
                )
                submit_safe = bool(
                    hard_identity_viable and edit_hard_ok and le_mid_ok and under_upper
                )
                # Prefer paid mid-band (0.72–0.78) with visible edit over borderline
                # 0.60–0.68 PASS that drag paid_id / board id_avg.
                pref_band = bool(
                    hard_identity_viable
                    and edit_strong_ok
                    and le_mid_ok
                    and ADAFACE_PREF_MIN <= score_f <= ADAFACE_PREF_MAX
                )
                semantic_hard_viable = bool(
                    hard_identity_viable and component_margins and components_ok
                )
                # A live lighting+pose far retry made both edits unmistakable but
                # dropped identity to .5340/.5253.  Keep its identity-safe .7031
                # near-gate first pass ahead of those validator-inviable retries.
                # Other combined types retain their existing semantic-first fallback.
                fallback_viable = (
                    semantic_viable
                    if is_lighting_pose_combo(vt)
                    else semantic_hard_viable
                )
                return (
                    int(bool(ev.get("ok"))),
                    # 2026-10-26: validator identity >= 0.70 (ArcFace) ~ local 0.71.
                    int(bool(ev.get("ok")) and score_f >= _id_soft_target_for(vt, canary["id_strict"])),
                    # Among passing candidates prefer the higher identity in 0.05
                    # bins before edit strength (live 00:10-05:54: a 0.697 pass
                    # lost to a 0.607 retry, 0.689 lost to 0.650). Both already
                    # cleared the edit floor; the validator pays identity.
                    (int(score_f * 20) if bool(ev.get("ok")) else 0),
                    # Mid-band fill (ada+edit>=0.08 PE/LE) beats near-copy / no-edit.
                    int(fill_viable),
                    # Reward 2026-09-07: prefer 0.72–0.78 + edit>=0.08 over 0.60–0.68.
                    int(pref_band),
                    # 2026-09-08 pe: edit>=HARD_SKIP submit-safe before bare high-ada.
                    int(submit_safe),
                    # LP keeps validator-floor identity; other exhausted combined
                    # edits retain both attributes above the 0.40 hard-fail floor.
                    int(fallback_viable),
                    int(validator_viable),
                    # Never let a very high-identity near-copy outrank an
                    # otherwise viable candidate below the task's upper band.
                    int(under_upper) if validator_viable else 0,
                    int(hard_identity_viable),
                    int(components_ok) if semantic_viable else 0,
                    # idceil 20261005: PE/LP with both edits visible -> fill with
                    # the highest-identity candidate (>=0.60, under upper band).
                    (score_f if (semantic_viable and components_ok and (
                        is_pose_expression_combo(vt) or is_lighting_pose_combo(vt)
                    )) else 0.0),
                    # Once identity clears the validator's 0.60 floor, retain
                    # the candidate that best satisfies the requested edits.
                    # A marginal move into our tighter local band must not beat
                    # a much more visible two-component attempt.
                    weakest_component if semantic_viable else 0.0,
                    # If every viable fallback is still above the upper band,
                    # prefer a real two-component edit, then select the one
                    # closest to it instead of rewarding an identity near-copy.
                    int(components_ok) if above_upper else 0,
                    -band_distance if above_upper else 0.0,
                    int(in_band) if validator_viable else 0,
                    # If every attempt missed validator identity but still
                    # clears its 0.40 hard-fail floor, retain both requested
                    # attributes before optimizing the remaining identity gap.
                    int(components_ok) if hard_identity_viable else 0,
                    -band_distance,
                    weakest_component if hard_identity_viable else 0.0,
                    int(components_ok),
                    weakest_component,
                    int(detector),
                    edit,
                    accessory,
                    -_geom_max_delta(ev.get("geom")),
                )

            def _backlog_fallback_safe(ev, vt):
                # Only the two audited fallback routes; keep PE/LP recovery intact.
                if vt not in ("lighting_edit+expression_edit", "background_in"):
                    return False
                try:
                    score = float(ev["score"])
                    edit = float(ev["edit_applied"])
                    if not (math.isfinite(score) and math.isfinite(edit)):
                        return False
                    if score < ADAFACE_ABSOLUTE_MIN or not ev["geom"]["detector_ok"]:
                        return False
                    if ev["duplicate"] or ev.get("gate") not in (
                        "PASS", "RETRY_LE_TARGET_HIGH", "RETRY_BG_TARGET_HIGH",
                    ):
                        return False
                    qa = ev["qa"]
                    if not all(math.isfinite(float(qa[k])) for k in ("halo", "ghost", "ghost_double")):
                        return False
                    method = ev["var"]["edit_method"]
                    if not method or not qa_passes(qa, vt, method)[0]:
                        return False
                    if ev["accessory_required"]:
                        accessory = float(ev["accessory_score"])
                        if not _accessory_passes(vt, accessory, ev.get("accessory_confirmed")):
                            return False
                    if vt == "lighting_edit+expression_edit":
                        components = ev["component_edits"]
                        return score <= ADAFACE_HIGHADA_MAX_LE and edit >= EDIT_APPLIED_SUBMIT_MIN and all(
                            math.isfinite(float(components[k]["score"]))
                            and math.isfinite(float(components[k]["floor"]))
                            and float(components[k]["floor"]) > 0
                            and float(components[k]["score"]) >= float(components[k]["floor"])
                            for k in ("lighting_edit", "expression_edit")
                        )
                    scene = ev["scene_metrics"]
                    return score < ADAFACE_HARD_MAX_BG and edit >= EDIT_APPLIED_SUBMIT_MIN_BG and all(
                        math.isfinite(float(scene[k])) and float(scene[k]) >= floor
                        for k, floor in (
                            ("scene_score", _background_scene_floor(scene)),
                            ("pixel_delta", BACKGROUND_PIXEL_DELTA_MIN),
                            ("edge_delta", _background_edge_floor(scene)),
                        )
                    )
                except (KeyError, TypeError, ValueError, OverflowError):
                    return False

            # Light queue (waiters 1..3): honor max_retries per failed slot when
            # rem covers the attempt. A single shared backlog_retry_used starved
            # PE attempt2 + LP/BG with rem=761/752 (2026-09-05 12:48/12:52 → 2/5).
            # Heavy queue (waiters>=4): one shared priority retry only.
            # Never lower ADAFACE_ABSOLUTE_MIN 0.60.
            backlog_retries_used = 0
            BACKLOG_HEAVY_SHARED_CAP = 1
            for item in pending_retry:
                var_type = item["var_type"]
                slot = int(item.get("slot", -1))
                type_min_sim = item["type_min_sim"]
                first_ev = item["first_ev"]
                first_score = first_ev["score"]
                parsed = item.get("parsed") or {}
                candidates = [first_ev]
                current_ev = first_ev
                current_req = item["req"]
                soft_pass = bool(item.get("soft_pass"))

                retries_used = int(item.get("retries_used", 0))
                # Per-type gate-directed budget (see type_max_retries).
                _item_budget = item.get("max_retries")
                slot_budget = (
                    max_retries if _item_budget is None else int(_item_budget)
                )
                if slot_budget < max_retries:
                    bt.logging.info(
                        f"Phase4RetryBudget | type={var_type} slot={slot} "
                        f"budget={slot_budget}/{max_retries} used={retries_used}"
                    )
                for retry_no in range(retries_used + 1, max_retries + 1):
                    # Measured 2026-09-22 16:06 -> 2026-09-23 03:40 (60 requests):
                    # a flat per-type cap bought 66s of response time and paid for
                    # it with zeros. Miss rate on the two capped types went
                    # 17.8% -> 36.4% (Fisher p=0.0003) while uncapped types did
                    # not move (7.7% -> 9.7%, p=0.49), and mean filled slots fell
                    # 4.62 -> 4.32 of 5. An unfilled slot scores exactly 0, so the
                    # budget now yields whenever the slot has no candidate that
                    # could still be filled: the last-resort sweep needs one at
                    # LAST_RESORT_ADAFACE_MIN, so with nothing at that floor the
                    # slot is a guaranteed zero and the retry is free of downside.
                    if retry_no > slot_budget:
                        # "Submittable" must mean what _do_submit accepts: identity
                        # at the floor, a detected face, AND the required QA block.
                        rescuable_candidates = [
                            ev for ev in candidates
                            if ev.get("score") is not None
                            and float(ev["score"]) >= LAST_RESORT_ADAFACE_MIN
                            and bool((ev.get("geom") or {}).get("detector_ok"))
                            and _required_qa_ok(ev, var_type)
                        ]
                        if rescuable_candidates:
                            # One additional PE attempt may repair a missing edit.
                            # Keep the existing fallback and all deadline/queue guards.
                            pe_edit_recovery = (
                                is_pose_expression_combo(var_type)
                                and retry_no == slot_budget + 1
                                and self._gpu_waiter_count() == 0
                                and _pe_needs_edit_recovery(rescuable_candidates)
                            )
                            if not pe_edit_recovery:
                                bt.logging.info(
                                    f"Phase4RetryBudget | type={var_type} slot={slot} "
                                    f"stop at budget={slot_budget}/{max_retries}; "
                                    "a submittable candidate already exists"
                                )
                                break
                            bt.logging.info(
                                f"Phase4PEEditRecovery | slot={slot} retry={retry_no} "
                                f"beyond budget={slot_budget}/{max_retries}; "
                                "safe fallback retained but both edits are not visible"
                            )
                        else:
                            bt.logging.info(
                                f"Phase4RetryRescue | type={var_type} slot={slot} "
                                f"retry={retry_no} beyond budget={slot_budget}; "
                                f"no candidate >= {LAST_RESORT_ADAFACE_MIN:.2f} "
                                "that passes required QA, slot would score zero"
                            )
                    waiters = self._gpu_waiter_count()
                    rem = _remaining_s()
                    required = _required_attempt_seconds(var_type)
                    elapsed_ok = _elapsed_s() < min(900.0, request_timeout * 0.75)
                    if waiters and retry_no > 1 and rem >= submit_margin:
                        fallback = max(
                            (ev for ev in candidates if _backlog_fallback_safe(ev, var_type)),
                            key=lambda ev: _candidate_rank(ev, var_type, type_min_sim),
                            default=None,
                        )
                        if fallback is not None and _do_submit(
                            fallback, var_type, "SUBMIT_BEST", slot
                        ):
                            bt.logging.info(
                                f"Phase4BacklogFallback | type={var_type} slot={slot} "
                                f"waiters={waiters} skipped_retry={retry_no} "
                                "accepted fallback uploaded; preserving queue time"
                            )
                            break
                        # A failed upload may have consumed the remaining budget.
                        rem = _remaining_s()
                        required = _required_attempt_seconds(var_type)
                        elapsed_ok = _elapsed_s() < min(900.0, request_timeout * 0.75)
                    # BG ada>0.78 / RETRY_BG_TARGET_HIGH: guarantee ONE escalate
                    # even under waiters 1..3 before Phase4BgTooSimilarSkip
                    # (elapsed gate alone was skipping escalate → empty slot).
                    first_gate = str(
                        (item.get("first_ev") or {}).get("gate")
                        or (item.get("first_ev") or {}).get("decision")
                        or ""
                    )
                    try:
                        first_score_f = float((item.get("first_ev") or {}).get("score"))
                    except (TypeError, ValueError, OverflowError):
                        first_score_f = float("nan")
                    try:
                        first_edit_f = float(
                            (item.get("first_ev") or {}).get("edit_applied")
                        )
                    except (TypeError, ValueError, OverflowError):
                        first_edit_f = float("nan")
                    vt_l_first = str(var_type).lower()
                    is_le_face = "lighting" in vt_l_first
                    is_pe_lp_face = (
                        is_pose_expression_combo(var_type)
                        or is_lighting_pose_combo(var_type)
                        or is_lighting_expression_combo(var_type)
                    )
                    # bgval 20260908: BG_edit TARGET_MAX is 0.74 — force escalate
                    # before HighAda empty even when ada is 0.75–0.78 (not only >0.78).
                    _bg_force_tmax = (
                        ADAFACE_TARGET_MAX_BG_EDIT
                        if str(var_type).strip().lower() == "background_edit"
                        else ADAFACE_TARGET_MAX_BG
                    )
                    bg_force_one_escalate = (
                        is_pure_background(var_type)
                        and retries_used == 0
                        and retry_no == 1
                        and rem >= required
                        and (
                            first_gate in _TOO_SIMILAR_GATES
                            or (
                                math.isfinite(first_score_f)
                                and first_score_f > _bg_force_tmax
                            )
                        )
                    )
                    # 2026-09-06 bgout: force ONE identity recover on BG below_min.
                    # BG_out always fires on identity gate / ada<0.60 / score missing
                    # (F1–F2 IdentityBlock ~0.47–0.54). Other pure BG keep <0.58.
                    _vt_force = str(var_type).strip().lower()
                    _bg_out_below = _vt_force == "background_out" and (
                        first_gate in _IDENTITY_GATES
                        or not math.isfinite(first_score_f)
                        or first_score_f < ADAFACE_ABSOLUTE_MIN
                    )
                    _bg_low = is_pure_background(var_type) and (
                        first_gate in _IDENTITY_GATES
                        or (
                            math.isfinite(first_score_f)
                            and first_score_f < ADAFACE_ABSOLUTE_MIN
                        )
                    )
                    bg_force_one_identity = (
                        retries_used == 0
                        and retry_no == 1
                        and rem >= required
                        and (_bg_out_below or _bg_low)
                    )
                    # PE/LE: guarantee ONE stronger-edit escalate on NO_EDIT /
                    # TOO_SIMILAR / LE ada>0.78 before fail_edit_skip /
                    # le_too_similar_skip empties the slot.
                    # Also force on PE/LP identity_fail / below_min so closed-mouth
                    # + small pose retry runs (aim ada>=0.65 edit>=0.08).
                    face_force_one_escalate = (
                        (is_le_face or is_pe_lp_face)
                        and retries_used == 0
                        and retry_no == 1
                        and rem >= required
                        and (
                            first_gate in _TOO_SIMILAR_GATES
                            or "NO_EDIT" in first_gate
                            or first_gate in _IDENTITY_GATES
                            or (
                                is_le_face
                                and math.isfinite(first_score_f)
                                and first_score_f > ADAFACE_TARGET_MAX_LE
                            )
                            or (
                                is_pe_lp_face
                                and math.isfinite(first_edit_f)
                                and first_edit_f < EDIT_APPLIED_SUBMIT_MIN
                                and math.isfinite(first_score_f)
                                and first_score_f >= ADAFACE_ABSOLUTE_MIN
                            )
                            or (
                                is_pe_lp_face
                                and math.isfinite(first_score_f)
                                and first_score_f < ADAFACE_ABSOLUTE_MIN
                            )
                        )
                    )
                    force_one_escalate = (
                        bg_force_one_escalate
                        or bg_force_one_identity
                        or face_force_one_escalate
                    )
                    if waiters >= 4:
                        allow_backlog_retry = (
                            backlog_retries_used < BACKLOG_HEAVY_SHARED_CAP
                            and rem >= required
                            and elapsed_ok
                        )
                        # Heavy queue: still allow the one escalate if rem ok.
                        if not allow_backlog_retry and force_one_escalate:
                            allow_backlog_retry = (
                                backlog_retries_used < BACKLOG_HEAVY_SHARED_CAP
                            )
                    elif waiters >= 1:
                        # light queue: per-slot retries; force escalate even if
                        # elapsed past 75% when rem still covers.
                        allow_backlog_retry = rem >= required and (
                            elapsed_ok or force_one_escalate
                        )
                    else:
                        allow_backlog_retry = True
                    # A waiting challenge is worth more than one optional retry
                    # here: if this retry would leave any waiter with less than
                    # WAITER_RESERVE_S for its own first pass, stop now.
                    waiter_slack = self._gpu_waiter_slack() if waiters else None
                    if (
                        allow_backlog_retry
                        and WAITER_RESERVE_S > 0
                        and waiter_slack is not None
                        and waiter_slack - required < WAITER_RESERVE_S
                    ):
                        allow_backlog_retry = False
                        bt.logging.info(
                            f"Phase4WaiterDeadline | waiters={waiters} type={var_type} "
                            f"attempt={retry_no}/{slot_budget} "
                            f"waiter_slack={waiter_slack:.0f}s required={required:.0f}s "
                            f"reserve={WAITER_RESERVE_S:.0f}s; stop retries so the "
                            "waiting challenge can finish"
                        )
                    if waiters and not allow_backlog_retry:
                        bt.logging.info(
                            f"Phase4Backlog | waiters={waiters} type={var_type} "
                            f"attempt={retry_no}/{slot_budget} rem={rem:.0f} "
                            f"required={required:.0f}; submit first-pass best"
                        )
                        break
                    if force_one_escalate and waiters and not elapsed_ok:
                        why = (
                            "BG TARGET_HIGH"
                            if bg_force_one_escalate
                            else (
                                "BG TARGET_LOW/identity"
                                if bg_force_one_identity
                                else "PE/LE NO_EDIT|TOO_SIMILAR|identity"
                            )
                        )
                        bt.logging.info(
                            f"Phase4Backlog | waiters={waiters} type={var_type} "
                            f"attempt={retry_no}/{slot_budget} rem={rem:.0f} "
                            f"{why} forced one escalate before *Skip"
                        )
                    if rem < required:
                        failure_by_slot[slot] = "retry_budget_exhausted"
                        timed_out_slots.add(slot)
                        bt.logging.warning(
                            f"Phase4Pass2 | stop retries type={var_type} "
                            f"attempt={retry_no}/{slot_budget} remaining_s={rem:.0f} "
                            f"required_s={required:.0f}"
                        )
                        break
                    if waiters:
                        if waiters >= 4:
                            backlog_retries_used += 1
                        bt.logging.info(
                            f"Phase4Backlog | waiters={waiters} type={var_type} "
                            f"attempt={retry_no}/{slot_budget}; allowing "
                            f"{'shared' if waiters >= 4 else 'per-slot'} "
                            "priority retry (time budget ok)"
                        )

                    attempt_started = time.monotonic()
                    try:
                        gate = str(
                            current_ev.get("gate")
                            or current_ev.get("decision")
                            or ""
                        )
                        identity_fail = gate in _IDENTITY_GATES
                        too_similar = gate in _TOO_SIMILAR_GATES
                        needs_stronger = (
                            too_similar
                            or "NO_EDIT" in gate
                            or gate in {"REJECT_ENV", "REJECT_ACCESSORY"}
                        )
                        # Klein responds to prompt wording, not numeric strength.
                        # Tier demotion alone recovered 0/5 recent sub-.60
                        # backgrounds, so spend only the first retry on a
                        # background-specific identity lead clause. Target-low
                        # backgrounds and retry 2 retain the existing tier-only
                        # behavior to avoid overshooting the <.90 ceiling.
                        current_score = current_ev.get("score")
                        # 2026-09-06 stabilize: BOTH adaptive paths must run.
                        # ada<0.58 / identity_fail -> edit_boost=-1 (milder scene +
                        # stronger face lock via innerface_bg_id).
                        # ada>0.78 / TOO_SIMILAR -> edit_boost=+1 (MORE scene).
                        try:
                            _cur_ada = float(current_score) if current_score is not None else float("nan")
                        except (TypeError, ValueError, OverflowError):
                            _cur_ada = float("nan")
                        bg_ada_low = (
                            is_pure_background(var_type)
                            and identity_fail
                            and (
                                (current_score is not None and float(current_score) < min_sim)
                                or (
                                    _cur_ada == _cur_ada
                                    and _cur_ada < ADAFACE_ABSOLUTE_MIN
                                )
                            )
                        )
                        if identity_fail:
                            edit_boost = -1 if (not is_pure_background(var_type) or bg_ada_low) else 0
                            # Pure BG identity fail always demotes (was retry_no==1 only).
                            if is_pure_background(var_type) and identity_fail:
                                edit_boost = -1
                        else:
                            edit_boost = 1 if needs_stronger else 0
                        current_scale = float(
                            current_ev.get("strength_scale")
                            or item["strength_scale"]
                        )
                        le_one_tier = (
                            needs_stronger
                            and _lighting_expression_one_tier_first_retry(
                                var_type,
                                retry_no,
                                current_ev.get("score"),
                                current_ev.get("component_edits") or {},
                            )
                        )
                        if needs_stronger:
                            edit_method = "diffusion"
                            # Backgrounds: push a bit harder on TOO_SIMILAR / high-id
                            # so the stronger REPLACE-scene prompt has room (pulid
                            # still ignores numeric strength; prompt is the lever).
                            if le_one_tier:
                                # Paired eval: +1 intensity at retry scale 1.312
                                # still landed ada 0.556 < 0.60. Keep first-pass
                                # magnitude; only the one-tier wording changes.
                                retry_scale = float(current_scale)
                            elif is_pure_background(var_type):
                                # Stronger CLEAR escalate on TOO_SIMILAR / high-id
                                # (aim mid-band ~0.65–0.75; never submit >0.78).
                                # background_in: prior 1.40 nudge kept face-copy
                                # (0.80→0.79→0.84); push harder + prompt dest swap.
                                # background_out/edit: live 20:49 escalate 1.40 still
                                # left ada 0.82 → skip; push harder.
                                _vt_bg = str(var_type).strip().lower()
                                if _vt_bg == "background_in":
                                    retry_scale = min(1.70, current_scale * 1.55)
                                elif _vt_bg == "background_edit":
                                    # bgmid 20260908: nuclear 1.50–1.75 + dest swap
                                    # bipolar-crashed ada (0.55→0.00). Medium escalate
                                    # + paste 0.55 aims mid not empty.
                                    retry_scale = min(
                                        1.30,
                                        max(1.12, current_scale * 1.22),
                                    )
                                elif _vt_bg == "background_out":
                                    retry_scale = min(
                                        BG_OUT_ESCALATE_SCALE_CAP,
                                        max(1.50, current_scale * 1.55),
                                    )
                                else:
                                    retry_scale = min(1.55, current_scale * 1.40)
                            elif (
                                is_pose_expression_combo(var_type)
                                or is_lighting_expression_combo(var_type)
                                or is_lighting_pose_combo(var_type)
                                or "lighting" in str(var_type).lower()
                            ):
                                # After identity demote, scale is crushed (0.12–0.31);
                                # 1.25x still NO_EDIT. Jump to mid-band floor so
                                # retry forces visible expression/lighting into
                                # ada 0.60–0.78 before fail_edit / le_too_similar skip.
                                retry_scale = min(
                                    1.50,
                                    max(FACE_NO_EDIT_SCALE_FLOOR, current_scale * 1.60),
                                )
                            else:
                                retry_scale = min(1.35, current_scale * 1.25)
                        elif identity_fail:
                            edit_method = "diffusion"
                            # 2026-09-08 pe: prior max(0.55,*0.82) → light+light NO_EDIT
                            # edit~0.014 < HARD_SKIP → FailEditSkip empties. Hold scale
                            # high (face-lock recover) so closed-mouth+mild pose clear
                            # edit>=0.08 while aiming ada>=0.65. HARD_SKIP stays 0.03.
                            if is_pose_expression_combo(var_type) or is_lighting_expression_combo(
                                var_type
                            ) or is_lighting_pose_combo(var_type):
                                retry_scale = max(
                                    COMBO_SOFT_SCALE_FLOOR,
                                    float(current_scale) * (0.95 if retry_no == 1 else 0.90),
                                )
                            else:
                                retry_scale = min(
                                    current_scale, max(0.28, current_scale * 0.78)
                                )
                        elif is_pure_background(var_type):
                            edit_method = "diffusion"
                            retry_scale = min(1.25, current_scale * 1.15)
                        elif is_compositable_type(var_type):
                            edit_method = "composite"
                            retry_scale = current_scale
                        else:
                            edit_method = "diffusion"
                            retry_scale = min(1.20, current_scale * 1.10)

                        # 2026-10-24: single lighting retries stay on the tiered
                        # CV relight at the requested tier. Diffusion retries
                        # returned ada 0.50-0.78 with edit ~0.02-0.11 and were
                        # graded Misleading; CV keeps geometry and only the light
                        # field amplitude moves (0.9 -> amp 1.0, cap amp 2.2).
                        lighting_cv_ladder = _lighting_tiered_cv_retry(var_type)
                        if lighting_cv_ladder:
                            edit_method = "cv"
                            if needs_stronger:
                                retry_scale = min(
                                    LIGHTING_CV_SCALE_MAX, float(current_scale) * 1.55
                                )
                            elif identity_fail:
                                retry_scale = max(0.45, float(current_scale) * 0.70)
                            else:
                                retry_scale = float(current_scale)
                            bt.logging.info(
                                f"Phase4LightingLadder | type={var_type} "
                                f"attempt={retry_no}/{slot_budget} gate={gate} "
                                f"scale={float(current_scale):.3f}->{retry_scale:.3f}"
                            )
                        # 2026-10-26: a passing first pass below the validator
                        # identity target retries identity-first at the SAME
                        # requested tier (no demotion, no escalation).
                        if soft_pass and not (identity_fail or needs_stronger):
                            edit_boost = -1
                            edit_method = "diffusion"
                            retry_scale = float(current_scale) * 0.92
                            bt.logging.info(
                                f"Phase4IdSoft | type={var_type} "
                                f"attempt={retry_no}/{slot_budget} "
                                f"ada={_fmt(current_ev.get('score'))} identity-first "
                                f"retry at requested tier scale={float(current_scale):.3f}"
                                f"->{retry_scale:.3f}"
                            )

                        combined_face_edit = (
                            "+" in str(var_type)
                            and any(
                                part in str(var_type).lower()
                                for part in ("pose", "expression")
                            )
                        )
                        # Combo identity fail: demote ONE intensity tier (not -2).
                        # 2026-09-08 pe: shift=-2 → light+light NO_EDIT edit~0.014
                        # < HARD_SKIP empties. One-tier demote + high scale floor
                        # lands ada>=0.65 with edit>=0.08. Never submit <0.60.
                        if identity_fail and (
                            is_pose_expression_combo(var_type)
                            or is_lighting_expression_combo(var_type)
                            or is_lighting_pose_combo(var_type)
                        ):
                            shift = -1
                        elif identity_fail:
                            shift = -1
                        elif needs_stronger and (
                            is_pose_expression_combo(var_type)
                            or is_lighting_expression_combo(var_type)
                            or is_lighting_pose_combo(var_type)
                            or "lighting" in str(var_type).lower()
                        ):
                            # After demote left light+light NO_EDIT, +1→medium still
                            # often invisible; hop +2 toward far for CLEAR edit.
                            # 2026-09-19 LE: high-id first retry with BOTH edits
                            # already visible: +2 light+light→far+far crashed
                            # identity 0.896→0.690 (3 below 0.60). One-tier only.
                            shift = 1 if le_one_tier else 2
                            if le_one_tier:
                                bt.logging.info(
                                    f"Phase4Retry | type={var_type} "
                                    f"attempt={retry_no}/{slot_budget} "
                                    "LE high-id both-edits-visible: one-tier first retry "
                                    f"(shift=1 scale={current_scale:.3f} not *1.60)"
                                )
                        else:
                            shift = 1 if needs_stronger else 0
                        if lighting_cv_ladder:
                            shift = 0  # amplitude ladder, requested tier kept
                        retry_req = current_req
                        old_intensity = getattr(retry_req, "intensity", "")
                        expr_before = _expression_component_tier(var_type, old_intensity)
                        if shift:
                            try:
                                # Even when identity is above the local upper band,
                                # preserve any component that already passed its
                                # visibility floor. If every component passed, the
                                # helper deliberately falls back to shifting all
                                # tiers; otherwise it strengthens only the miss.
                                if shift > 0 and combined_face_edit:
                                    shifted = _shift_failed_component_tiers(
                                        var_type,
                                        old_intensity,
                                        current_ev.get("component_edits") or {},
                                        shift,
                                    )
                                else:
                                    shifted = _shift_intensity_tiers(old_intensity, shift)
                                if shifted and shifted != old_intensity:
                                    retry_req = retry_req.model_copy(
                                        update={"intensity": shifted}
                                    )
                                    bt.logging.info(
                                        f"Phase4Retry | type={var_type} "
                                        f"attempt={retry_no}/{slot_budget} intensity="
                                        f"{old_intensity}->{shifted} "
                                        f"({'gentler' if shift < 0 else 'stronger'})"
                                    )
                            except Exception as e:
                                bt.logging.warning(f"Phase4Retry tier shift failed: {e}")
                        # pulid_flux2 ignores numeric strength; prompt wording is
                        # the lever. On LE/PE identity fail, demote expression
                        # wording one tier if the generic shifter did not already.
                        if identity_fail and (
                            is_lighting_expression_combo(var_type)
                            or is_pose_expression_combo(var_type)
                        ):
                            expr_after = _expression_component_tier(
                                var_type, getattr(retry_req, "intensity", "")
                            )
                            # Aggressive: keep demoting expression toward light
                            # (extra wording soften; pose stays soft 14–20 / demote
                            # 10–14 — never restore strong pose).
                            demote_steps = 0
                            while (
                                expr_after
                                and expr_after != "light"
                                and demote_steps < 2
                            ):
                                try:
                                    cur_int = (
                                        getattr(retry_req, "intensity", "")
                                        or old_intensity
                                    )
                                    shifted_expr = _shift_expression_component_tier(
                                        var_type, cur_int, -1
                                    )
                                    if not shifted_expr or shifted_expr == cur_int:
                                        break
                                    retry_req = retry_req.model_copy(
                                        update={"intensity": shifted_expr}
                                    )
                                    expr_after = _expression_component_tier(
                                        var_type, shifted_expr
                                    )
                                    demote_steps += 1
                                    bt.logging.info(
                                        f"Phase4Retry | type={var_type} "
                                        f"attempt={retry_no}/{slot_budget} "
                                        "LE/PE expression-only tier "
                                        f"{expr_before}->{expr_after}"
                                    )
                                except Exception as e:
                                    bt.logging.warning(
                                        f"Phase4Retry LE/PE expression demote failed: {e}"
                                    )
                                    break
                            bt.logging.info(
                                f"Phase4Retry | type={var_type} "
                                f"attempt={retry_no}/{slot_budget} "
                                "LE/PE identity fail: aggressive expression demote "
                                f"(expr {expr_before}->{expr_after} "
                                f"steps={demote_steps} edit_boost={edit_boost} "
                                f"retry_scale={retry_scale:.3f} shift={shift})"
                            )

                        # background_in TOO_SIMILAR: force a DIFFERENT indoor
                        # room/building into detail so escalate is not a slight nudge.
                        if (
                            needs_stronger
                            and str(var_type).strip().lower() == "background_in"
                        ):
                            try:
                                from MIID.miner.generate_variations import (
                                    _BG_IN_ESCALATE_DESTINATIONS,
                                )
                                import random as _rnd_bgin
                                dest = _rnd_bgin.choice(_BG_IN_ESCALATE_DESTINATIONS)
                                old_detail = str(getattr(retry_req, "detail", "") or "")
                                forced = (
                                    f"FULL INDOOR SCENE REPLACE to {dest}. "
                                    "Opaque walls, new architecture, furniture, and depth; "
                                    "seed interior must be unrecognizable. Still fully indoors."
                                )
                                retry_req = retry_req.model_copy(
                                    update={"detail": forced}
                                )
                                bt.logging.info(
                                    f"Phase4Retry | type=background_in "
                                    f"attempt={retry_no}/{slot_budget} "
                                    f"BG_IN dest swap → {dest[:60]}"
                                )
                            except Exception as e:
                                bt.logging.warning(
                                    f"Phase4Retry background_in dest swap failed: {e}"
                                )

                        # 2026-09-07 board + 2026-09-08 tank: combo IdentityBlock
                        # ~0.55–0.60 emptied PE/LE overnight (16 blocks). Soft-band
                        # 0.58–0.599: FACE-LOCK recover aim >=0.65, keep scale high
                        # (do not crush). Hard-low: identity-safe VISIBLE edit>=0.08.
                        if identity_fail and (
                            is_pose_expression_combo(var_type)
                            or is_lighting_pose_combo(var_type)
                            or is_lighting_expression_combo(var_type)
                        ):
                            try:
                                if is_pose_expression_combo(var_type):
                                    soft_edit = (
                                        "a tiny but visible ~4–8° three-quarter head turn "
                                        "AND a clear closed-mouth milder smile; keep lighting unchanged"
                                    )
                                    visible_edit = (
                                        "a clear identity-safe ~6–10° three-quarter head turn "
                                        "AND a clear closed-mouth milder smile; keep lighting unchanged"
                                    )
                                elif is_lighting_pose_combo(var_type):
                                    soft_edit = (
                                        "a tiny but visible ~4–8° three-quarter head turn "
                                        "AND soft directional KEY/FILL; keep expression and mouth unchanged"
                                    )
                                    visible_edit = (
                                        "a clear identity-safe ~6–10° three-quarter head turn "
                                        "AND unmistakable directional KEY/FILL; keep expression and mouth unchanged"
                                    )
                                else:
                                    soft_edit = (
                                        "soft directional KEY/FILL AND a clear closed-mouth milder smile; "
                                        "keep head pose and framing unchanged"
                                    )
                                    visible_edit = (
                                        "unmistakable directional KEY/FILL AND a clear closed-mouth milder smile; "
                                        "keep head pose and framing unchanged"
                                    )
                                soft_band = (
                                    math.isfinite(_cur_ada)
                                    and COMBO_SOFT_MIN <= _cur_ada < ADAFACE_ABSOLUTE_MIN
                                )
                                if soft_band:
                                    forced = (
                                        "FACE-LOCK SOFT COMBO RECOVER (aim AdaFace "
                                        f">={COMBO_SOFT_AIM:.2f}, prefer 0.65-0.72, "
                                        "never <0.60): keep the EXACT same face identity, "
                                        "head scale, eye spacing, and skin tone. Apply only "
                                        f"the two requested edits: {soft_edit}; both eyes clear; "
                                        "never near-profile. edit_applied MUST be >=0.08. "
                                        "Do not rebuild, beautify, or age the face."
                                    )
                                    tag = "COMBO soft-band face-lock recover"
                                    retry_scale = max(
                                        COMBO_SOFT_SCALE_FLOOR,
                                        float(current_scale) * (0.99 if retry_no == 1 else 0.97),
                                    )
                                    edit_boost = -1
                                else:
                                    forced = (
                                        "COMBO IDENTITY-SAFE VISIBLE RETRY: keep the EXACT "
                                        "same person (AdaFace aim >=0.65, prefer 0.68-0.75, "
                                        "never <0.60). Apply only the two requested edits: "
                                        f"{visible_edit}; never near-profile; both eyes clear. "
                                        "edit_applied MUST be >=0.08 — near-zero edits empty "
                                        "the slot. Do not beautify, age, or rebuild the face."
                                    )
                                    tag = "COMBO identity-safe visible"
                                    # 2026-09-08 pe: hard-low must not crush scale to NO_EDIT.
                                    retry_scale = max(
                                        COMBO_SOFT_SCALE_FLOOR,
                                        float(current_scale) * (0.95 if retry_no == 1 else 0.90),
                                    )
                                    edit_boost = -1
                                retry_req = retry_req.model_copy(
                                    update={"detail": forced}
                                )
                                bt.logging.info(
                                    f"Phase4Retry | type={var_type} "
                                    f"attempt={retry_no}/{slot_budget} "
                                    f"{tag} "
                                    f"edit_boost={edit_boost} "
                                    f"retry_scale={retry_scale:.3f} "
                                    f"ada={_cur_ada if math.isfinite(_cur_ada) else float('nan'):.4f}"
                                )
                            except Exception as e:
                                bt.logging.warning(
                                    f"Phase4Retry combo identity-safe visible failed: {e}"
                                )

                        # 2026-09-08 drop: BG_out soft-fail 0.58–0.599 emptied 3x
                        # around 00:30–00:51 ET (IdentityBlock) while "milder outdoor"
                        # scale crush 0.85/0.66 drove ada DOWN (0.59→0.54→0.50).
                        # Soft band: FACE-LOCK recover aiming >=0.65, keep scale high.
                        # Hard-low (<0.58): keep mild outdoor but raise scale floor.
                        if (
                            identity_fail
                            and str(var_type).strip().lower() == "background_out"
                            and (
                                (math.isfinite(_cur_ada) and _cur_ada < ADAFACE_ABSOLUTE_MIN)
                                or gate in _IDENTITY_GATES
                            )
                        ):
                            try:
                                soft_band = (
                                    math.isfinite(_cur_ada)
                                    and BG_OUT_SOFT_MIN <= _cur_ada < ADAFACE_ABSOLUTE_MIN
                                )
                                if soft_band or not math.isfinite(_cur_ada):
                                    milder = (
                                        "FACE-LOCK SOFT OUTDOOR RECOVER (aim AdaFace "
                                        f">={BG_OUT_SOFT_AIM:.2f}): paste/keep the EXACT "
                                        "same face pixels, head scale, pose, expression, "
                                        "and skin tone as the reference. Only nudge outdoor "
                                        "backdrop — sky tint, distant trees, or ground hue — "
                                        "so the place is still recognizably different and "
                                        "fully OUTDOORS. Zero restaging, zero new architecture, "
                                        "zero face rewrite. Identity first; scene second."
                                    )
                                    tag = "BG_OUT soft-band face-lock recover"
                                    # Preserve strength; crushing killed soft-band fills.
                                    retry_scale = max(
                                        BG_OUT_SOFT_SCALE_FLOOR,
                                        float(current_scale) * (0.98 if retry_no == 1 else 0.95),
                                    )
                                    # Prefer light outdoor intensity for soft recover.
                                    try:
                                        retry_req = retry_req.model_copy(
                                            update={
                                                "detail": milder,
                                                "intensity": "light",
                                            }
                                        )
                                    except Exception:
                                        retry_req = retry_req.model_copy(
                                            update={"detail": milder}
                                        )
                                else:
                                    milder = (
                                        "MILD OUTDOOR BACKGROUND SHIFT (identity-first): "
                                        "keep the EXACT same face, head scale, pose, and "
                                        "expression as the reference. Softly change outdoor "
                                        "depth/ambience — gentle sky tone, distant foliage, or "
                                        "ground texture — so the place feels different but the "
                                        "face stays locked. Still fully OUTDOORS; no indoor room. "
                                        "Do NOT rebuild architecture or restage the subject. "
                                        f"Aim AdaFace >={BG_OUT_SOFT_AIM:.2f}."
                                    )
                                    tag = "BG_OUT identity milder outdoor"
                                    retry_req = retry_req.model_copy(
                                        update={"detail": milder}
                                    )
                                    # Hard-low: still gentler, but do not crush below 0.75.
                                    if retry_no == 1:
                                        retry_scale = min(
                                            current_scale,
                                            max(0.75, current_scale * 0.90),
                                        )
                                    else:
                                        retry_scale = max(0.70, float(retry_scale) * 0.92)
                                edit_boost = -1
                                bt.logging.info(
                                    f"Phase4Retry | type=background_out "
                                    f"attempt={retry_no}/{slot_budget} "
                                    f"{tag} "
                                    f"edit_boost={edit_boost} "
                                    f"retry_scale={retry_scale:.3f} "
                                    f"ada={_cur_ada if math.isfinite(_cur_ada) else float('nan'):.4f}"
                                )
                            except Exception as e:
                                bt.logging.warning(
                                    f"Phase4Retry background_out identity recover failed: {e}"
                                )

                        # background_out / background_edit TOO_SIMILAR: force a
                        # DIFFERENT outdoor/scene destination (live 20:49 BG_out
                        # escalate left ada 0.82 → BgTooSimilarSkip).
                        if needs_stronger and str(var_type).strip().lower() in (
                            "background_out",
                            "background_edit",
                        ):
                            try:
                                from MIID.miner.generate_variations import (
                                    _BG_OUT_ESCALATE_DESTINATIONS,
                                )
                                import random as _rnd_bgout
                                dest = _rnd_bgout.choice(_BG_OUT_ESCALATE_DESTINATIONS)
                                _vt_swap = str(var_type).strip().lower()
                                env_lock = (
                                    "Still fully OUTDOORS (open sky/street; no indoor room)."
                                    if _vt_swap == "background_out"
                                    else "Match the requested indoor/outdoor category."
                                )
                                # bgmid 20260908: medium CLEAR dest (not FULL nuclear)
                                # for BG_edit — avoid bipolar identity kill on escalate.
                                if _vt_swap == "background_edit":
                                    forced = (
                                        f"MEDIUM CLEAR SCENE REPLACE to {dest}. "
                                        "New architecture, depth, and layout so the seed "
                                        f"backdrop is gone at a glance; keep the SAME face "
                                        f"(aim AdaFace 0.65–0.74). {env_lock}"
                                    )
                                else:
                                    forced = (
                                        f"FULL SCENE REPLACE to {dest}. "
                                        "New architecture, depth, layout, and ambience; "
                                        f"seed backdrop must be unrecognizable. {env_lock}"
                                    )
                                retry_req = retry_req.model_copy(
                                    update={"detail": forced}
                                )
                                bt.logging.info(
                                    f"Phase4Retry | type={_vt_swap} "
                                    f"attempt={retry_no}/{slot_budget} "
                                    f"BG_OUT dest swap → {dest[:60]}"
                                )
                            except Exception as e:
                                bt.logging.warning(
                                    f"Phase4Retry background_out dest swap failed: {e}"
                                )

                        retry_base = base_image
                        generation_req = retry_req
                        if _preserves_indoor_context(item["req"]):
                            # Retry visibility/identity without changing the requested
                            # room, intensity or challenge-keyed accessory subtype.
                            generation_req = item["req"]
                        generation_edit_boost = edit_boost
                        generation_sequential = "+" in str(var_type)
                        focused_anchor = None
                        focused_component = None
                        if FOCUSED_PE_ANCHOR_RETRY and is_pose_expression_combo(var_type):
                            eligible_anchors = []
                            for candidate in candidates:
                                focus = _focused_pose_expression_retry_component(
                                    var_type,
                                    item["raw_intensity"],
                                    candidate.get("score"),
                                    candidate.get("component_edits") or {},
                                )
                                anchor_image = (candidate.get("var") or {}).get("image")
                                if focus is not None and anchor_image is not None:
                                    eligible_anchors.append((candidate, focus))
                            if eligible_anchors:
                                anchor, focus = max(
                                    eligible_anchors,
                                    key=lambda pair: _candidate_rank(
                                        pair[0], var_type, type_min_sim
                                    ),
                                )
                                focused_component, focused_tier = focus
                                focused_anchor = anchor
                                retry_base = anchor["var"]["image"]
                                generation_req = _make_component_request(
                                    item["req"], focused_component, focused_tier
                                )
                                # Reserve boost=2 for a focused component retry.
                                # Expression uses a PE-specific pose-lock prompt;
                                # pose keeps the existing generic escalation.
                                generation_edit_boost = 2
                                generation_sequential = False
                                bt.logging.info(
                                    f"Phase4RetryFocus | type={var_type} "
                                    f"attempt={retry_no}/{slot_budget} "
                                    f"anchor_ada={float(anchor['score']):.4f} "
                                    f"repair={focused_component} "
                                    f"intensity={focused_tier}"
                                )

                        pe_identity_reference = (
                            identity_fail and focused_component is None
                            and _pe_medium_reference_retry(
                                var_type, item["raw_intensity"], current_ev, retry_no
                            )
                        )
                        if pe_identity_reference:
                            bt.logging.info(
                                f"Phase4PEIdentityReference | attempt={retry_no} "
                                f"original_intensity={item['raw_intensity']} ada={_cur_ada:.4f}"
                            )
                        # Keep compact outdoor recovery specific to an actual
                        # identity miss; target-low but gradeable faces retain
                        # their existing prompt and selection behavior.
                        if (str(var_type).strip().lower() == "background_out"
                                and identity_fail and generation_edit_boost < 0
                                and math.isfinite(_cur_ada)
                                and _cur_ada < ADAFACE_ABSOLUTE_MIN):
                            edit_method = "diffusion_bg_identity"
                        retry_var = regenerate_variation(
                            retry_base, generation_req,
                            seed_filename=image_request.image_filename,
                            strength_scale=retry_scale,
                            identity_boost=(generation_edit_boost <= 0),
                            geometry_lock=("+" in str(var_type)) or not is_face_changing_type(var_type),
                            sequential_combo=generation_sequential,
                            edit_method=edit_method,
                            challenge_id=challenge_id,
                            edit_boost=generation_edit_boost,
                            pe_identity_reference=pe_identity_reference,
                        )
                        if focused_component is not None:
                            # The generated image is one focused diffusion pass, but
                            # it still fills the validator's original combined slot.
                            retry_var["variation_type"] = var_type
                            retry_var["intensity"] = item["resolved_intensity"]
                            retry_var["raw_intensity"] = item["raw_intensity"]
                            retry_var["resolved_intensity"] = item["resolved_intensity"]
                        if not self.is_valid_image_bytes(retry_var["image_bytes"]):
                            failure_by_slot[slot] = f"invalid_retry_{retry_no}"
                            bt.logging.warning(
                                f"Phase4Pass2 | invalid retry image type={var_type} "
                                f"attempt={retry_no}/{slot_budget}"
                            )
                            continue

                        ev = _eval(
                            retry_var, var_type, item["raw_intensity"],
                            item["resolved_intensity"], float(retry_scale),
                            retry_no, f"retry{retry_no}_{edit_method}",
                            type_min_sim, best_so_far=first_score,
                            parsed=parsed,
                        )
                        ev["pe_identity_reference"] = pe_identity_reference
                        _qa_pair(
                            retry_var, var_type,
                            f"retry{retry_no}_{edit_method}",
                        )
                        focused_in_band = (
                            focused_anchor is None
                            or (
                                ev.get("score") is not None
                                and ADAFACE_MIN_POSE_EXPR
                                <= float(ev["score"])
                                < ADAFACE_MAX_POSE_EXPR
                            )
                        )
                        if focused_in_band:
                            candidates.append(ev)
                            current_ev = ev
                            current_req = retry_req
                        else:
                            current_ev = focused_anchor
                            bt.logging.info(
                                f"Phase4RetryFocus | type={var_type} "
                                f"attempt={retry_no}/{slot_budget} "
                                f"candidate_ada={_fmt(ev.get('score'))} "
                                "outside_identity_band; anchor retained"
                            )
                        if soft_pass and not ev["ok"]:
                            # The passing first pass is already the fallback; a
                            # worse identity-first retry must not start the
                            # demotion ladder (00:26 live: 0.6445 -> 0.5928 ->
                            # light+light 0.5581, ~100 s for nothing).
                            bt.logging.info(
                                f"Phase4IdSoft | type={var_type} attempt={retry_no}/{slot_budget} "
                                f"retry {ev.get('decision')} ada={_fmt(ev.get('score'))}; "
                                "keeping the first pass"
                            )
                            break
                        if ev["ok"] and focused_in_band:
                            if (
                                soft_pass
                                and retry_no < slot_budget
                                and _id_soft_retry_wanted(
                                    var_type, item["raw_intensity"],
                                    ev.get("score"), _remaining_s(),
                                    strict=canary["id_strict"],
                                )
                            ):
                                # Still below the identity target with budget
                                # left: one more identity-first attempt.
                                continue
                            break
                    except Exception as e:
                        failure_by_slot[slot] = f"retry_error:{type(e).__name__}"
                        bt.logging.error(
                            f"Phase4Pass2 | error type={var_type} "
                            f"attempt={retry_no}/{slot_budget}: {e}"
                        )
                        bt.logging.debug(
                            f"Phase4Pass2 | traceback type={var_type}:\n{traceback.format_exc()}"
                        )
                    finally:
                        _record_attempt_cost(attempt_started)

                best = max(
                    candidates,
                    key=lambda ev: _candidate_rank(ev, var_type, type_min_sim),
                )
                best_by_slot[slot] = best
                pool_by_slot[slot] = list(candidates)  # fix1006b
                note = "PASS_SUBMIT" if best.get("ok") else "SUBMIT_BEST"
                if _remaining_s() < submit_margin:
                    timed_out_slots.add(slot)
                    failure_by_slot[slot] = "timeout_before_submit_best"
                elif not _do_submit(best, var_type, note, slot):
                    # bgval 20260908: HighAda/fail_edit skip emptied slots even when
                    # a mid-band fillable candidate existed in the retry pool.
                    # Never leave empty if a submit-safe mid-band pass exists.
                    # Do NOT restore BgHighAdaSubmit on BG_edit (>0.78 still blocked).
                    alt_ok = False
                    fail_reason = failure_by_slot.get(slot, "")
                    if fail_reason in (
                        "bg_too_similar_skip",
                        "fail_edit_skip",
                        "le_too_similar_skip",
                    ):
                        ranked_alts = sorted(
                            candidates,
                            key=lambda ev: _candidate_rank(
                                ev, var_type, type_min_sim
                            ),
                            reverse=True,
                        )
                        for alt in ranked_alts:
                            if alt is best:
                                continue
                            try:
                                _as = float(alt.get("score"))
                            except (TypeError, ValueError, OverflowError):
                                continue
                            try:
                                _ae = float(alt.get("edit_applied"))
                            except (TypeError, ValueError, OverflowError):
                                _ae = float("nan")
                            if not math.isfinite(_as) or _as < ADAFACE_ABSOLUTE_MIN:
                                continue
                            # bgmid 20260908: MidBandFallback picks ANY ada 0.60–0.74
                            # with edit>=0.08 (was HARD_SKIP 0.03; empty when no mid
                            # pool). Never restore BgHighAdaSubmit on BG_edit.
                            if str(var_type).strip().lower() == "background_edit":
                                if _as > ADAFACE_TARGET_MAX_BG_EDIT:
                                    continue
                                if not (
                                    math.isfinite(_ae)
                                    and _ae >= EDIT_APPLIED_SUBMIT_MIN
                                ):
                                    continue
                            elif not (
                                math.isfinite(_ae)
                                and _ae >= EDIT_APPLIED_SUBMIT_MIN
                            ):
                                continue
                            if _remaining_s() < submit_margin:
                                break
                            # clear prior skip so _do_submit can set fresh status
                            failure_by_slot.pop(slot, None)
                            if _do_submit(
                                alt, var_type, "SUBMIT_BEST_MIDBAND_FALLBACK", slot
                            ):
                                bt.logging.warning(
                                    f"Phase4MidBandFallback | type={var_type} "
                                    f"slot={slot} ada={_as:.4f} edit={_ae:.4f} "
                                    f"after {fail_reason}; filled instead of empty"
                                )
                                best_by_slot[slot] = alt
                                alt_ok = True
                                break
                    if not alt_ok:
                        failure_by_slot.setdefault(slot, "upload_failed")

            # A passing image whose first upload failed, or a rejected slot with
            # retries disabled/exhausted, still gets one final completion attempt.
            for slot, best in sorted(best_by_slot.items()):
                vt = _req_type(requests[slot])
                if (slot, str(vt)) in submitted_slots:
                    continue
                if _remaining_s() < submit_margin:
                    timed_out_slots.add(slot)
                    failure_by_slot[slot] = "timeout_before_final_submit"
                    continue
                if not _do_submit(best, vt, "SUBMIT_BEST", slot):
                    failure_by_slot.setdefault(slot, "upload_failed")

            # Final sweep: fill anything still empty rather than return a zero.
            # The validator samples one requested slot per challenge and scores an
            # unfilled slot as exactly 0; see LAST_RESORT_ADAFACE_MIN for evidence.
            if LAST_RESORT_FILL:
                for slot, best in sorted(best_by_slot.items()):
                    vt = _req_type(requests[slot])
                    if (slot, str(vt)) in submitted_slots:
                        continue
                    if _remaining_s() < submit_margin:
                        timed_out_slots.add(slot)
                        failure_by_slot.setdefault(slot, "timeout_before_last_resort")
                        continue
                    prior = failure_by_slot.get(slot, "none")
                    if _do_submit(
                        best, vt, "SUBMIT_LAST_RESORT", slot, last_resort=True
                    ):
                        bt.logging.warning(
                            f"Phase4LastResort | type={vt} slot={slot} "
                            f"filled after {prior}; would have scored zero"
                        )
                        continue
                    # fix1006b: combo-only sub-0.60 fill (PE / LP). Only when no
                    # candidate in the slot pool reaches LAST_RESORT_ADAFACE_MIN.
                    if not (is_pose_expression_combo(vt) or is_lighting_pose_combo(vt)):
                        continue
                    if COMBO_LAST_RESORT_MIN >= LAST_RESORT_ADAFACE_MIN:
                        continue
                    if _remaining_s() < submit_margin:
                        continue
                    try:
                        pool = pool_by_slot.get(slot) or [best]

                        def _sc(e):
                            try:
                                v = float(e.get("score"))
                                return v if math.isfinite(v) else -1.0
                            except (TypeError, ValueError, OverflowError):
                                return -1.0

                        def _ed(e):
                            try:
                                v = float(e.get("edit_applied") or 0.0)
                                return v if math.isfinite(v) else 0.0
                            except (TypeError, ValueError, OverflowError):
                                return 0.0

                        if any(_sc(e) >= LAST_RESORT_ADAFACE_MIN for e in pool):
                            continue
                        sub = [
                            e for e in pool
                            if COMBO_LAST_RESORT_MIN <= _sc(e) < LAST_RESORT_ADAFACE_MIN
                            and bool((e.get("geom") or {}).get("detector_ok"))
                            and _ed(e) >= EDIT_APPLIED_SUBMIT_MIN
                            and not e.get("duplicate")
                        ]
                        sub.sort(key=lambda e: (_sc(e), _ed(e)), reverse=True)
                        for alt in sub:
                            if _remaining_s() < submit_margin:
                                break
                            failure_by_slot.pop(slot, None)
                            if _do_submit(
                                alt, vt, "SUBMIT_COMBO_SUB60", slot,
                                last_resort=True, floor_override=COMBO_LAST_RESORT_MIN,
                            ):
                                best_by_slot[slot] = alt
                                bt.logging.warning(
                                    f"Phase4ComboSub60Fill | type={vt} slot={slot} "
                                    f"adaface={_sc(alt):.4f} edit_applied={_ed(alt):.4f} "
                                    f"floor={COMBO_LAST_RESORT_MIN:.2f} pool={len(pool)} "
                                    f"after {prior}; no candidate >= {LAST_RESORT_ADAFACE_MIN:.2f}"
                                )
                                break
                        else:
                            if not sub:
                                bt.logging.info(
                                    f"Phase4ComboSub60Fill | type={vt} slot={slot} "
                                    f"no candidate in [{COMBO_LAST_RESORT_MIN:.2f},"
                                    f"{LAST_RESORT_ADAFACE_MIN:.2f}) with edit>="
                                    f"{EDIT_APPLIED_SUBMIT_MIN:.2f}; slot stays empty"
                                )
                    except Exception as e:
                        bt.logging.warning(f"Phase4ComboSub60Fill | error slot={slot}: {e}")

            # Persist the optional plaintext archive only when it cannot consume
            # the response tail. Submitted references take priority over debug I/O.
            archive_margin = max(30.0, submit_margin * 2.0)
            if not SAVE_DEBUG_IMAGES:
                pass
            elif _remaining_s() > archive_margin:
                try:
                    save_n = _save_debug_images(base_image, archive_vars)
                    if save_n >= 0:
                        bt.logging.info(
                            f"Archived request images under {IMAGE_SAVE_ROOT} as number {save_n}"
                        )
                except Exception as e:
                    bt.logging.warning(
                        f"Failed to save debug images to {IMAGE_SAVE_ROOT}: {e}"
                    )
            else:
                bt.logging.info(
                    "Phase4Archive | skipped to preserve response deadline "
                    f"remaining_s={_remaining_s():.0f} required_s={archive_margin:.0f}"
                )

            # Completeness is the single biggest score lever: the validator samples
            # ONE requested slot per challenge and scores an unfilled slot as zero,
            # so submitted<requested caps the achievable average regardless of image
            # quality. Log it explicitly and name the slots that were missed.
            filled = {sl for sl, _ in submitted_slots}
            missing = []
            for i, req in enumerate(requests):
                if i in filled:
                    continue
                reason = (
                    "timeout"
                    if i in timed_out_slots or _remaining_s() <= 0
                    else failure_by_slot.get(i, "no_candidate")
                )
                missing.append(f"{i}:{_req_type(req)}:{reason}")
            deadline_status = "timeout" if _remaining_s() <= 0 else "within_budget"
            bt.logging.info(
                f"Phase4Complete | submitted_count={len(s3_submissions)} "
                f"requested_count={n_req} ratio={len(s3_submissions)}/{n_req} "
                f"elapsed_s={_elapsed_s():.0f} remaining_s={_remaining_s():.0f} "
                f"deadline={deadline_status} missing={missing or 'none'}"
            )
            if missing:
                bt.logging.warning(
                    f"Phase4Complete | {len(missing)} requested slot(s) UNFILLED "
                    f"— each scores zero at the validator: {missing}"
                )
            return s3_submissions

        except Exception as e:
            bt.logging.error(
                f"Phase 4: Error in process_image_request: {e}; "
                f"returning {len(s3_submissions)} completed submission(s)"
            )
            return s3_submissions
        finally:
            try:
                del base_image
            except Exception:
                pass
            try:
                del variations
            except Exception:
                pass
            _free_gpu_memory("after_request")

    def process_voice_request(
        self,
        synapse: IdentitySynapse,
        deadline_ts: Optional[float] = None,
        fullfix: bool = False,
    ) -> List[S3Submission]:
        """
        Process a voice clone request end-to-end.

        Decodes the reference WAV, generates a clone speaking target_words,
        checks speaker identity with SpeechBrain when available,
        encrypts with drand, uploads to S3, and returns S3Submission refs.

        Args:
            synapse: IdentitySynapse with voice_request

        Returns:
            List of S3Submission objects (variation_type="voice")
        """
        voice_request = synapse.voice_request
        if not voice_request:
            return []

        if not VOICE_AVAILABLE:
            return []

        try:
            bt.logging.info(
                f"Voice: Decoding base voice: {voice_request.voice_filename} "
                f"fullfix_arm={int(bool(fullfix))} "
                f"deadline_in={(deadline_ts - time.time()) if deadline_ts else float('nan'):.0f}s"
            )
            base_wav = decode_base_voice(voice_request.base_voice)

            generated_wav = generate_voice_clone(
                base_wav_bytes=base_wav,
                target_words=list(voice_request.target_words or []),
                language=voice_request.language or "en",
                target_text=getattr(voice_request, "target_text", "") or "",
                deadline_ts=deadline_ts,
                fullfix=fullfix,
            )
            if not generated_wav:
                bt.logging.info(
                    "Voice: generate_voice_clone returned None — no voice submission"
                )
                return []

            if not validate_voice_identity(base_wav, generated_wav, min_similarity=0.4):
                bt.logging.warning("Voice: Skipping — speaker identity not preserved")
                return []

            voice_hash = hash_voice_bytes(generated_wav)
            challenge_id = voice_request.challenge_id or "sandbox_test"
            target_round = voice_request.target_drand_round

            path_message = f"{challenge_id}:{self.wallet.hotkey.ss58_address}"
            path_signature = self.wallet.hotkey.sign(path_message.encode()).hex()[:16]

            message = f"challenge:{challenge_id}:hash:{voice_hash}"
            signature = self.wallet.hotkey.sign(message.encode()).hex()

            if is_timelock_available():
                encrypted_data = encrypt_image_for_drand(generated_wav, target_round)
                if encrypted_data is None:
                    bt.logging.warning("Voice: Encryption failed")
                    return []
            else:
                bt.logging.warning("Voice: Timelock not available, using raw bytes (SANDBOX ONLY)")
                encrypted_data = generated_wav

            seed_name = voice_request.voice_filename
            for ext in (".wav", ".mp3", ".flac", ".ogg"):
                if seed_name.lower().endswith(ext):
                    seed_name = seed_name[: -len(ext)]
                    break

            s3_key = upload_to_s3(
                encrypted_data=encrypted_data,
                miner_hotkey=self.wallet.hotkey.ss58_address,
                signature=signature,
                image_hash=voice_hash,
                target_round=target_round,
                challenge_id=challenge_id,
                variation_type="voice",
                path_signature=path_signature,
                seed_image_name=seed_name,
                source_ext=".wav",
            )

            if not s3_key:
                bt.logging.warning("Voice: S3 upload failed")
                return []

            submission = S3Submission(
                s3_key=s3_key,
                image_hash=voice_hash,
                signature=signature,
                variation_type="voice",
                path_signature=path_signature,
            )
            bt.logging.info(f"Voice: Created submission s3_key={s3_key}")
            return [submission]

        except Exception as e:
            bt.logging.error(f"Voice: Error in process_voice_request: {e}")
            return []

    def _screen_replay_is_due(self, data: dict, image_request) -> bool:
        """Hold tomorrow's real capture until its seed's UTC date (upstream #111)."""
        today = datetime.now(timezone.utc).date()
        seed = str(data.get("seed_image") or "").strip()
        capture_date = str(data.get("date") or "").strip()
        slot = str(data.get("seed_slot") or "").strip().lower()
        today_fn = getattr(image_request, "daily_seed_filename", None) or ""
        tomorrow_fn = getattr(image_request, "tomorrow_seed_filename", None) or ""
        tomorrow_date = getattr(image_request, "tomorrow_seed_date", None) or ""

        if seed and seed == today_fn:
            return True
        if seed and seed == tomorrow_fn:
            # The old capture helper records the capture date, not the seed's
            # date. Never use that older date to release tomorrow's IOTD early.
            target = tomorrow_date
        elif slot == "tomorrow":
            target = capture_date or tomorrow_date
        else:
            target = capture_date
            if not target:
                return True  # legacy today captures may omit the date
        if not target:
            return False
        try:
            return datetime.strptime(target, "%Y-%m-%d").date() <= today
        except (TypeError, ValueError):
            bt.logging.warning(f"screen_replay: invalid seed/capture date {target!r}; holding")
            return False

    def _iter_queued_screen_replays(self) -> List[Tuple[str, str, dict]]:
        """Read queued real-capture manifests oldest-first; preserve malformed files."""
        if not os.path.isdir(SCREEN_REPLAY_QUEUE_DIR):
            return []
        try:
            names = sorted(n for n in os.listdir(SCREEN_REPLAY_QUEUE_DIR) if n.endswith(".json"))
        except Exception as e:
            bt.logging.warning(f"screen_replay queue: could not list: {e}")
            return []
        queued = []
        for name in names:
            path = os.path.join(SCREEN_REPLAY_QUEUE_DIR, name)
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError("capture manifest must be an object")
                queued.append((name, path, data))
            except Exception as e:
                bt.logging.warning(f"screen_replay queue: could not read {path}: {e}")
        return queued

    def _pick_due_screen_replay(self, image_request) -> Optional[Tuple[str, str, dict]]:
        """Use a due active capture, else the oldest due queued real capture."""
        if os.path.exists(SCREEN_REPLAY_JSON):
            try:
                with open(SCREEN_REPLAY_JSON, "r") as f:
                    active = json.load(f)
                if isinstance(active, dict) and active.get("ready") is True:
                    if self._screen_replay_is_due(active, image_request):
                        return ("active", SCREEN_REPLAY_JSON, active)
                    bt.logging.info(
                        f"screen_replay holding future/undated capture seed={active.get('seed_image')}"
                    )
            except Exception as e:
                bt.logging.warning(f"screen_replay.json: could not read: {e}")
        for name, path, data in self._iter_queued_screen_replays():
            if data.get("ready") is True and self._screen_replay_is_due(data, image_request):
                bt.logging.info(f"screen_replay queue: submitting due capture {name}")
                return ("queue", path, data)
        return None

    def _try_screen_replay_submission(self, image_request) -> Optional[S3Submission]:
        """Submit one ready, due real capture; hold future captures without blocking the queue."""
        picked = self._pick_due_screen_replay(image_request)
        if picked is None:
            bt.logging.info(
                "screen_replay skipped — no ready, due capture in screen_replay.json "
                "or queue/. Photograph the current IOTD from "
                "real_image_miner_guide/seeds/ and run submit_real_photo.py."
            )
            return None
        source_kind, source_path, data = picked

        photo_path = data.get("photo_path", "").strip()
        photo_path_2 = data.get("photo_path_2", "").strip()
        if not photo_path or not os.path.exists(photo_path):
            bt.logging.warning(
                f"screen_replay.json: ready=true but photo_path is missing/invalid "
                f"('{photo_path}'). Expected the FACE CLOSE-UP path. "
                f"Leaving ready=true and will retry next round."
            )
            return None
        if not photo_path_2 or not os.path.exists(photo_path_2):
            bt.logging.warning(
                f"screen_replay.json: ready=true but photo_path_2 (environment shot) is "
                f"missing/invalid ('{photo_path_2}'). A screen-replay submission needs "
                f"TWO files of the same capture (face close-up + environment). "
                f"Leaving ready=true and will retry next round."
            )
            return None

        # Validator now sends today's and tomorrow's IOTD. Prefer the filename
        # the miner recorded for this capture; fall back to today's IOTD.
        chosen_seed_image = (data.get("seed_image") or "").strip() or (image_request.daily_seed_filename or "")
        if not chosen_seed_image:
            bt.logging.warning(
                "screen_replay.json: ready=true but 'seed_image' is missing — record "
                "which IOTD you photographed (today or tomorrow; re-run "
                "submit_real_photo.py with --seed-image or answer the prompt). "
                "Leaving ready=true and will retry next round."
            )
            return None

        capture_variant = (data.get("capture_variant") or "seed_unchanged").strip()
        primary_media = (data.get("primary_media") or "photo").strip().lower()
        # Prefer capture_variant over stale primary_media if they disagree.
        # Include legacy names so already-queued captures still upload as video.
        video_variants = {
            "seed_video_blinking",
            "seed_video_smiling",
            "seed_video_smile_and_blink",
            "synthetic_video_blinking",
            "synthetic_video_smiling",
            "synthetic_video_smile_and_blink",
            "synthetic_video_expression",
        }
        if capture_variant in video_variants:
            primary_media = "video"
        primary_is_video = primary_media == "video"

        try:
            photo_bytes = open(photo_path, "rb").read()
            photo_bytes_2 = open(photo_path_2, "rb").read()
        except Exception as e:
            bt.logging.warning(f"screen_replay.json: cannot read media: {e}")
            return None

        if primary_is_video:
            suffix = os.path.splitext(photo_path)[1]
            if not self.is_valid_video_bytes(photo_bytes, suffix=suffix):
                bt.logging.warning(
                    f"screen_replay.json: '{photo_path}' is not a valid video "
                    f"(variant={capture_variant})"
                )
                return None
        else:
            if not self.is_valid_image_bytes(photo_bytes):
                bt.logging.warning(f"screen_replay.json: '{photo_path}' is not a valid image")
                return None

        if not self.is_valid_image_bytes(photo_bytes_2):
            bt.logging.warning(
                f"screen_replay.json: '{photo_path_2}' is not a valid environment image"
            )
            return None

        try:
            challenge_id   = image_request.challenge_id or "sandbox_test"
            image_hash     = hashlib.sha256(photo_bytes).hexdigest()
            image_hash_2   = hashlib.sha256(photo_bytes_2).hexdigest()

            if image_hash == image_hash_2:
                bt.logging.warning(
                    "screen_replay.json: both files hash identically (same file "
                    "submitted twice) — need a FACE CLOSE-UP and a distinct "
                    "ENVIRONMENT shot. Rejecting locally; take a second, distinct capture."
                )
                return None

            message        = f"challenge:{challenge_id}:hash:{image_hash}"
            signature      = self.wallet.hotkey.sign(message.encode()).hex()
            message_2      = f"challenge:{challenge_id}:hash:{image_hash_2}"
            signature_2    = self.wallet.hotkey.sign(message_2.encode()).hex()
            path_message   = f"{challenge_id}:{self.wallet.hotkey.ss58_address}"
            path_signature = self.wallet.hotkey.sign(path_message.encode()).hex()[:16]

            if is_timelock_available():
                encrypted_data = encrypt_image_for_drand(photo_bytes, image_request.target_drand_round)
                encrypted_data_2 = encrypt_image_for_drand(photo_bytes_2, image_request.target_drand_round)
                if encrypted_data is None or encrypted_data_2 is None:
                    bt.logging.warning("screen_replay.json: timelock encryption failed")
                    return None
            else:
                encrypted_data = photo_bytes
                encrypted_data_2 = photo_bytes_2

            seed_name = chosen_seed_image.rsplit(".", 1)[0]
            primary_ext = os.path.splitext(photo_path)[1] or (".mp4" if primary_is_video else ".png")
            env_ext = os.path.splitext(photo_path_2)[1] or ".png"

            s3_key = upload_to_s3(
                encrypted_data=encrypted_data,
                miner_hotkey=self.wallet.hotkey.ss58_address,
                signature=signature,
                image_hash=image_hash,
                target_round=image_request.target_drand_round,
                challenge_id=challenge_id,
                variation_type="screen_replay",
                path_signature=path_signature,
                seed_image_name=seed_name,
                source_ext=primary_ext,
            )
            if not s3_key or (USE_S3 and (LOCAL_STORAGE_DIR / str(s3_key)).exists()):
                bt.logging.warning("screen_replay.json: S3 upload failed (face close-up)")
                return None

            s3_key_2 = upload_to_s3(
                encrypted_data=encrypted_data_2,
                miner_hotkey=self.wallet.hotkey.ss58_address,
                signature=signature_2,
                image_hash=image_hash_2,
                target_round=image_request.target_drand_round,
                challenge_id=challenge_id,
                variation_type="screen_replay_angle2",
                path_signature=path_signature,
                seed_image_name=seed_name,
                source_ext=env_ext,
            )
            if not s3_key_2 or (USE_S3 and (LOCAL_STORAGE_DIR / str(s3_key_2)).exists()):
                bt.logging.warning("screen_replay.json: S3 upload failed (environment shot)")
                return None

            uav = ScreenReplayUAV(
                seed_image=chosen_seed_image,
                date=data.get("date", ""),
                camera_used=data.get("camera_used", ""),
                device_photographed=data.get("device_photographed", "phone"),
                capture_variant=capture_variant,
                moire_pixel_grid=bool(data.get("moire_pixel_grid", False)),
                screen_glare_hotspots=bool(data.get("screen_glare_hotspots", False)),
                perspective_keystone_distortion=bool(data.get("perspective_keystone_distortion", False)),
                gamma_contrast_shift=bool(data.get("gamma_contrast_shift", False)),
                edge_crop_cues=bool(data.get("edge_crop_cues", False)),
            )

            # Consume only the uploaded manifest. A due queued capture must
            # never clear a future capture still occupying the active slot.
            if source_kind == "queue":
                os.remove(source_path)
            else:
                with open(SCREEN_REPLAY_JSON, "w") as f:
                    json.dump({
                        "ready": False,
                        "photo_path": "",
                        "photo_path_2": "",
                        "seed_image": "",
                        "date": "",
                        "seed_slot": "",
                        "camera_used": "",
                        "device_photographed": "",
                        "capture_variant": "",
                        "primary_media": "photo",
                        "moire_pixel_grid": False,
                        "screen_glare_hotspots": False,
                        "perspective_keystone_distortion": False,
                        "gamma_contrast_shift": False,
                        "edge_crop_cues": False,
                    }, f, indent=2)
                self._promote_next_queued_screen_replay(image_request)

            media_note = "video + environment" if primary_is_video else "face + environment"
            bt.logging.info(
                f"Screen-replay submitted ({media_note}, variant={capture_variant}): "
                f"{s3_key} + {s3_key_2}"
            )
            return S3Submission(
                s3_key=s3_key,
                image_hash=image_hash,
                signature=signature,
                variation_type="screen_replay",
                path_signature=path_signature,
                s3_key_angle2=s3_key_2,
                image_hash_angle2=image_hash_2,
                signature_angle2=signature_2,
                screen_replay_uav=uav,
            )

        except Exception as e:
            bt.logging.error(f"screen_replay.json: submission failed: {e}")
            return None

    def _promote_next_queued_screen_replay(self, image_request) -> None:
        """Promote the oldest ready, due capture; leave tomorrow and malformed files queued."""
        for name, path, data in self._iter_queued_screen_replays():
            if data.get("ready") is not True or not self._screen_replay_is_due(data, image_request):
                continue
            try:
                with open(SCREEN_REPLAY_JSON, "w") as f:
                    json.dump(data, f, indent=2)
                os.remove(path)
                bt.logging.info(f"Screen-replay queue: promoted due capture {name} to active slot.")
            except Exception as e:
                bt.logging.warning(f"screen_replay queue: failed to promote {path}: {e}")
            return

    async def blacklist(self, synapse: IdentitySynapse) -> typing.Tuple[bool, str]:
        """Blacklist requests from non-whitelisted validators."""
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning("Received a request without a dendrite or hotkey.")
            return True, "Missing dendrite or hotkey"

        if synapse.dendrite.hotkey not in self.WHITELISTED_VALIDATORS:
            hk = synapse.dendrite.hotkey
            msg = f"Blacklisting request (hotkey not in WHITELISTED_VALIDATORS): {hk}"
            bt.logging.warning(msg)
            return True, "Unrecognized hotkey"

        bt.logging.trace(f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}")
        return False, "Hotkey recognized!"

    async def priority(self, synapse: IdentitySynapse) -> float:
        """Priority derived from the validator's stake (higher stake → higher priority)."""
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning("Received a request without a dendrite or hotkey.")
            return 0.0

        caller_uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        priority = float(self.metagraph.S[caller_uid])
        bt.logging.trace(f"Prioritizing {synapse.dendrite.hotkey} with value: {priority}")
        return priority


if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info(f"----------------------------------Face Variation Miner running... {time.time()}")
            time.sleep(30)
