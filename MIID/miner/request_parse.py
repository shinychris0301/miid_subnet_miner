# MIID/miner/request_parse.py
#
# Parse validator VariationRequest (type, intensity, description, detail) into
# the fields the grader actually scores: accessory, indoor/outdoor, intensity.

from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

ACCESSORY_RENDER = os.environ.get("MIID_ACCESSORY_RENDER", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
ACCESSORY_VERIFY = os.environ.get("MIID_ACCESSORY_VERIFY", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
GENDER_APPROPRIATE_ACCESSORY = os.environ.get(
    "MIID_GENDER_APPROPRIATE_ACCESSORY", "1",
).strip() not in ("0", "false", "False", "no", "NO")

# Match validator ACCESSORY_TYPES keys (image_variations.py).
_ACCESSORY_PATTERNS = (
    ("headphones", (
        "headphone", "headset", "over-ear", "on-ear", "ear-cup", "ear cup",
    )),
    # brim_hat before baseball_cap: the validator's brim-hat detail ends with
    # "(not baseball cap)", which matched baseball_cap first (108 requests
    # mis-keyed through 2026-10-25).
    ("brim_hat", (
        "brim hat", "fedora", "wide-brim", "wide brim", "sun hat",
        "not baseball",
    )),
    ("baseball_cap", ("baseball cap", "sports cap")),
    ("knit_winter_hat", ("knit hat", "beanie", "winter hat")),
    ("bandana", ("bandana",)),
    ("religious_head_covering", (
        "religious head covering", "head covering", "hijab", "turban",
        "kippah", "taqiyah", "kufi", "appropriate to subject",
    )),
)

_VALIDATOR_ACCESSORY_PHRASES = (
    ("add brim hat", "brim_hat"),
    ("add baseball cap", "baseball_cap"),
    ("add knit or winter hat", "knit_winter_hat"),
    ("add bandana", "bandana"),
    ("add headphones", "headphones"),
    ("add religious head covering", "religious_head_covering"),
)

_INDOOR_HINTS = (
    "indoor", "indoors", "fully indoors", "no outdoor", "office", "lobby",
    "cafe", "bedroom", "gallery", "studio", "interior", "wall color",
    "wall colour",
)
_OUTDOOR_HINTS = (
    "outdoor", "outdoors", "street", "park", "plaza", "waterfront",
    "beach", "mountain", "garden", "promenade", "overlook",
)

_MALE_RELIGIOUS = (
    "a neatly wrapped turban covering the hair, face fully visible",
    "a white taqiyah / kufi cap on the crown, face fully visible",
    "a kippah on the crown of the head, face fully visible",
)
_FEMALE_RELIGIOUS = (
    "a hijab / modest headscarf covering the hair, face fully visible",
    "a draped headscarf covering the hair, ears covered, face fully visible",
)


def _req_field(req: Any, name: str) -> str:
    if req is None:
        return ""
    val = getattr(req, name, None)
    if val is None and isinstance(req, dict):
        val = req.get(name)
    return str(val or "").strip()


def _stable_choice(options: tuple, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return options[int.from_bytes(digest[:2], "big") % len(options)]


def parse_variation_request(
    req: Any,
    subject_gender: str = "unknown",
    *,
    challenge_id: str = "",
) -> Dict[str, Any]:
    """Extract type, intensity, accessory, and indoor/outdoor from a request."""
    var_type = _req_field(req, "type") or "unknown"
    intensity = _req_field(req, "intensity") or "medium"
    description = _req_field(req, "description")
    detail = _req_field(req, "detail")
    blob = f"{description} {detail}".strip()
    lower = blob.lower()
    vt_l = str(var_type).lower()
    # Validator appends an accessory ONLY to standalone background_edit.
    accessory_allowed = "background" in vt_l and "+" not in vt_l

    accessory_key: Optional[str] = None
    if accessory_allowed:
        # The validator's ACCESSORY_TYPES description is an exact phrase; trust
        # it before keyword search (details can name excluded accessories).
        for phrase, key in _VALIDATOR_ACCESSORY_PHRASES:
            if phrase in lower:
                accessory_key = key
                break
    if accessory_allowed and accessory_key is None:
        for key, needles in _ACCESSORY_PATTERNS:
            if any(n in lower for n in needles):
                accessory_key = key
                break
        if accessory_key is None and "additionally, include" in lower:
            accessory_key = "religious_head_covering"

    env = None
    indoor_hits = sum(1 for h in _INDOOR_HINTS if h in lower)
    outdoor_hits = sum(1 for h in _OUTDOOR_HINTS if h in lower)
    if indoor_hits or outdoor_hits:
        env = "indoor" if indoor_hits >= outdoor_hits else "outdoor"

    accessory_prompt = (
        gender_appropriate_accessory(
            accessory_key, subject_gender, blob,
            salt=f"{challenge_id}|{var_type}|{intensity}|{detail}",
        )
        if accessory_key
        else ""
    )

    logger.info(
        "ParsedReq type=%s intensity=%s accessory_key=%s env=%s",
        var_type, intensity, accessory_key, env,
    )

    return {
        "type": var_type,
        "intensity": intensity,
        "description": description,
        "detail": detail,
        "accessory_key": accessory_key,
        "accessory_prompt": accessory_prompt,
        "env": env,  # "indoor" | "outdoor" | None
        "raw_text": blob,
    }


def gender_appropriate_accessory(
    accessory_key: Optional[str],
    subject_gender: str,
    raw_text: str = "",
    *,
    salt: str = "",
) -> str:
    """Concrete accessory instruction the generator must depict."""
    if not accessory_key:
        return ""

    gender = (subject_gender or "unknown").lower()
    lower = (raw_text or "").lower()

    if accessory_key == "headphones":
        m = re.search(
            r"((?:over-ear|on-ear|studio)\s+(?:headphones|headset)[^.]+)",
            raw_text or "",
            flags=re.IGNORECASE,
        )
        if m:
            return m.group(1).strip()
        return "modern over-ear headphones, clearly visible on the ears"

    if accessory_key == "brim_hat":
        return "a brim hat (fedora, wide-brim, or sun hat — NOT a baseball cap)"
    if accessory_key == "knit_winter_hat":
        return "a knit hat / beanie / winter hat covering the crown"
    if accessory_key == "bandana":
        return "a bandana worn on the head"
    if accessory_key == "baseball_cap":
        return "a baseball cap worn on the head"

    # religious_head_covering — spec: "appropriate to subject"
    if not GENDER_APPROPRIATE_ACCESSORY:
        return "a religious head covering appropriate to the subject, face fully visible"

    if gender == "male":
        return _stable_choice(_MALE_RELIGIOUS, salt or lower or "male")
    if gender == "female":
        return _stable_choice(_FEMALE_RELIGIOUS, salt or lower or "female")
    # Unknown gender: avoid hijab-on-male; prefer presentation-neutral options.
    return (
        "a religious head covering appropriate to the subject's presentation "
        "(turban, taqiyah, kippah, or hijab), face fully visible; "
        "never put a hijab on a male-presenting subject"
    )


def accessory_log_label(parsed: Dict[str, Any]) -> str:
    key = parsed.get("accessory_key") or "none"
    prompt = (parsed.get("accessory_prompt") or "").replace("|", "/")
    if prompt:
        return f"{key}:{prompt[:80]}"
    return str(key)
