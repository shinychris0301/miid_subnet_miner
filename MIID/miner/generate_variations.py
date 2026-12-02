# The MIT License (MIT)
# Copyright © 2025 YANEZ
# MIID miner: Multi-model image variation generation.

"""
This file makes the miner generate image variations.

What this file does:
1. Keeps a list of image models the miner can use.
2. Picks one of the active models at random (or uses the forced model).
3. Loads that model (importing from MIID.miner.models.*).
4. Uses the model to make the requested image variations.
5. Keeps the same return format so the rest of the miner still works.

=============================================================================
Base models (default pool)
=============================================================================

1. ``flux_klein``
   - Model: ``black-forest-labs/FLUX.2-klein-4B``
   - Why: fastest and lightest, good baseline for GPU-constrained setups.

2. ``pulid``
   - Model: PuLID via Nunchaku (falls back to FLUX.1 Kontext)
   - Why: very high identity fidelity without changing background/lighting.
   - Extra packages: ``pip install nunchaku`` (CUDA required for true PuLID).

3. ``pulid_flux2``
   - Model: ``black-forest-labs/FLUX.2-klein-4B`` (PuLID-FLUX2 adapter compatible)
   - Why: strong identity preservation with the FLUX.2 Klein backbone,
     compatible with Fayens PuLID-FLUX2 adapter weights.

=============================================================================
Recommended alternatives (easy to set up)
=============================================================================

4. ``flux_kontext``
   - Model: ``black-forest-labs/FLUX.1-Kontext-dev``
   - Why: best text-guided editing quality with minimal visual drift.
   - Requires ≥24 GB VRAM on GPU.

5. ``qwen``
   - Model: ``Qwen/Qwen-Image-Edit-2511``
   - Why: strong instruction-following image editor from Qwen.
   - Install latest diffusers from source for this model.

=============================================================================
Paid / API model recommendations (not integrated — for future work)
=============================================================================

These models offer excellent quality via paid APIs.  They are not yet
integrated into this file but are recommended for miners who want top-tier
output and are willing to use API credits:

- **Soul**        — high-quality identity-preserving generation
- **Grok Imagination** — xAI's image generation API
- **Seedream**    — ByteDance's SeedreamDiT image model
- **Nonobana**    — advanced image editing model
- **Nonobana2**   — next-gen Nonobana with improved identity preservation

=============================================================================
How model choice works
=============================================================================

1. If ``MIID_MODEL`` is set, this file uses that exact model.
2. If ``MIID_MODEL`` is not set, ``MIID_MODEL_RANDOM`` controls random selection.
3. ``MIID_MODEL_RANDOM`` defaults to ``0``; default model is ``pulid`` (identity-first).
4. Set ``MIID_MODEL_RANDOM=1`` to randomly pick among the 3 base models.
5. Model selection happens once at the start of each query and is reused for all
   variations in that query.

=============================================================================
How intensity works
=============================================================================

- ``light`` keeps the new image closer to the original.
- ``medium`` makes a balanced edit.
- ``far`` allows a bigger change.

=============================================================================
Simple setup steps
=============================================================================

1. Create a Hugging Face token.
2. Put it in your environment:
   ``export HF_TOKEN="hf_..."``
3. Install the packages for the model you want to use.

Packages for ``flux_klein`` and ``pulid_flux2``:
- ``pip install diffusers transformers accelerate``

Packages for ``pulid``:
- ``pip install diffusers transformers accelerate``
- For true PuLID: ``pip install nunchaku`` (requires CUDA)
- Without nunchaku, falls back to FLUX.1 Kontext automatically.

Packages for ``flux_kontext``:
- ``pip install diffusers transformers accelerate``

Packages for ``qwen``:
- ``pip install git+https://github.com/huggingface/diffusers``
- ``pip install transformers accelerate torchvision``

=============================================================================
Helpful environment variables
=============================================================================

- ``MIID_MODEL``: force one model, for example ``pulid`` (default when unset)
- ``FLUX_DEVICE``: choose ``cuda``, ``mps``, or ``cpu``
- ``MIID_MODEL_RANDOM``: set to ``1`` to randomly pick among base models (default off)
- ``MIID_INFERENCE_STEPS``: generation steps (default ``12`` for distilled Klein)
- ``MIID_GUIDANCE_SCALE``: change prompt strength
- ``MIID_ID_WEIGHT``: base PuLID FaceID weight (default ``1.28``)
- ``MIID_EXPR_ID_WEIGHT``: expression / expression-combo FaceID (default ``1.40``)
- ``MIID_BG_ID_WEIGHT``: pure background FaceID — moderate (default ``1.05``)
- ``MIID_COMBO_ID_WEIGHT``: other combined edits (default ``1.36``)
- ``MIID_SEQUENTIAL_COMBO``: ``1`` = apply combined ``+`` edits one component at a time
- ``HF_TOKEN``: Hugging Face access token

=============================================================================
Testing individual models
=============================================================================

Each model can be tested standalone from MIID/miner/models/:
    python MIID/miner/models/flux_klein_model.py [seed_image.png]
    python MIID/miner/models/pulid_model.py [seed_image.png]
    python MIID/miner/models/pulid_flux2_model.py [seed_image.png]
    python MIID/miner/models/flux_kontext_model.py [seed_image.png]
    python MIID/miner/models/qwen_model.py [seed_image.png]

This lets you see the output for a given prompt and check if the model works
on your hardware before running the full miner.
"""

import os
import random
import logging
import re
from typing import List, Dict, Any, Optional, Tuple

import torch
from PIL import Image, ImageEnhance

logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================


def _resolve_device() -> str:
    """Prefer GPU when available."""
    explicit = os.environ.get("FLUX_DEVICE", "").strip()
    if explicit:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = _resolve_device()

def _resolve_inference_steps() -> int:
    """Clamp steps for distilled Klein so n_vars × cost fits a ~1200s budget."""
    raw = int(os.environ.get("MIID_INFERENCE_STEPS", "12"))
    model = os.environ.get("MIID_MODEL", "pulid").strip().lower()
    # Distilled FLUX.2 Klein: high steps burn the wall-clock for almost no quality gain.
    if model in ("pulid_flux2", "flux_klein"):
        if raw > 12:
            logger.warning(
                "MIID_INFERENCE_STEPS=%d is too high for distilled %s "
                "(guidance ignored; each step costs wall time). Clamping to 12 "
                "for request completeness.",
                raw, model,
            )
        raw = max(8, min(12, raw))
    return raw


NUM_INFERENCE_STEPS = _resolve_inference_steps()
_ID_WEIGHT_WARNED = False

GUIDANCE_SCALE = float(os.environ.get("MIID_GUIDANCE_SCALE", "3.5"))
# Usable CFG band for the Kontext/Flux samplers. Gentleness comes from the
# prompt's freeze clauses, never from starving guidance below this floor.
GUIDANCE_MIN = float(os.environ.get("MIID_GUIDANCE_MIN", "2.0"))
# Background edits self-regulate; only keep them off the floor entirely.
GUIDANCE_MIN_BG = float(os.environ.get("MIID_GUIDANCE_MIN_BG", "1.2"))
# Upper bound for background edits on non-distilled backends.
GUIDANCE_MAX_BG = float(os.environ.get("MIID_GUIDANCE_MAX_BG", "1.8"))
GUIDANCE_MAX = float(os.environ.get("MIID_GUIDANCE_MAX", "4.5"))

DEFAULT_INTENSITY = "medium"

# Denoise-equivalent strength table (identity-first).
# Used directly by Kontext; mapped to guidance for Klein / pulid_flux2.
INTENSITY_TO_STRENGTH: Dict[str, float] = {
    "light":  0.16,   # softer than before — protect AdaFace
    "medium": 0.28,
    "far":    0.38,
}

# Background changes need enough denoise to replace the scene while the prompt
# locks the face. Keep this separate so no other variation type is strengthened.
BACKGROUND_INTENSITY_TO_STRENGTH: Dict[str, float] = {
    # 2026-09-05 evening: stronger CLEAR first-pass aiming AdaFace ~0.65–0.72
    # so we PASS mid-band instead of skip-at-~0.84. Not DRAMATIC/nuclear.
    # pulid ignores numeric strength — prompt is main lever; this still helps
    # non-pulid paths and logged effective_strength on escalate.
    "light": 0.68,
    "medium": 0.84,
    "far": 0.95,
}

# Medium baseline — maps effective_strength → relative guidance for non-strength models.
_STRENGTH_GUIDANCE_REF = INTENSITY_TO_STRENGTH["medium"]


def is_pose_expression_combo(var_type: str) -> bool:
    """True for pose_edit+expression_edit (both present)."""
    vt = str(var_type).lower()
    return "pose" in vt and "expression" in vt


def is_lighting_pose_combo(var_type: str) -> bool:
    """True when both lighting and pose are requested (e.g. lighting_edit+pose_edit)."""
    vt = str(var_type).lower()
    return "lighting" in vt and "pose" in vt


def is_lighting_expression_combo(var_type: str) -> bool:
    """True when both lighting and expression are requested."""
    vt = str(var_type).lower()
    return "lighting" in vt and "expression" in vt


def has_expression(var_type: str) -> bool:
    """True when variation type involves an expression edit (single or combined)."""
    return "expression" in str(var_type).lower()


def is_pure_background(var_type: str) -> bool:
    """True for standalone background_edit (not a combo)."""
    vt = str(var_type).lower()
    return "background" in vt and "+" not in vt


def is_easy_variation(var_type: str) -> bool:
    """Easy types that should not burn the Phase-4 retry budget."""
    vt = str(var_type).lower()
    if "+" in vt or has_expression(var_type):
        return False
    return (
        "background" in vt
        or vt in ("lighting_edit", "lighting")
        or vt in ("pose_edit", "pose")
    )


# Hard caps on pose+expression absolute strength (after type multipliers).
# Raised 2026-08-20. The old caps (0.030/0.040/0.050), stacked under the
# combined-type multipliers below, crushed a medium expression combo to an
# effective strength of 0.0063 — visually a no-op on any backend that honours
# strength, and the logged number that matched the validator failing
# lighting+pose at identity 0.70 with -0.8: identity fine, second edit
# invisible. A combined edit must remain comparable to a single edit; both
# requested changes have to be visible.
_POSE_EXPR_STRENGTH_CAP = {
    # 2026-09-08 pe: light+light identity-safe must clear edit>=0.08 (was 0.014 HARD_SKIP).
    "light": 0.11,
    "medium": 0.12,
    "far": 0.14,
}

# PuLID FaceID / id_weight knobs (true PuLID backend; logged on Klein).
ID_WEIGHT = float(os.environ.get("MIID_ID_WEIGHT", "1.28"))
COMBO_ID_WEIGHT = float(os.environ.get("MIID_COMBO_ID_WEIGHT", "1.48"))
EXPR_ID_WEIGHT = float(os.environ.get("MIID_EXPR_ID_WEIGHT", "1.48"))
BG_ID_WEIGHT = float(os.environ.get("MIID_BG_ID_WEIGHT", "1.05"))
# When enabled (default), combined "+" types apply edits one component at a time.
SEQUENTIAL_COMBO = os.environ.get("MIID_SEQUENTIAL_COMBO", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
# Run the lighting step of a combo through the CV relight instead of diffusion.
CV_LIGHTING_IN_COMBO = os.environ.get("MIID_CV_LIGHTING_IN_COMBO", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)
# Collapse a combo that still needs two diffusion passes into one.
SINGLE_PASS_COMBO = os.environ.get("MIID_SINGLE_PASS_COMBO", "1").strip() not in (
    "0", "false", "False", "no", "NO",
)


def resolve_id_weight(var_type: str = "") -> float:
    """FaceID / id_weight — expression high, background moderate, combos bumped."""
    vt = str(var_type).lower()
    base = float(ID_WEIGHT)

    # Pure background: avoid extreme identity weight (was over-locking).
    if is_pure_background(vt):
        return max(0.8, min(1.50, float(BG_ID_WEIGHT)))

    # Expression (single or combo) needs the strongest FaceID lock.
    if has_expression(vt):
        w = max(base, float(EXPR_ID_WEIGHT))
        if "+" in vt:
            w = max(w, float(COMBO_ID_WEIGHT))
        return max(0.8, min(1.50, w))

    if "+" in vt:
        return max(base, min(1.50, float(COMBO_ID_WEIGHT)))

    return max(0.8, min(1.50, base))


def effective_strength(
    intensity: str,
    var_type: str,
    *,
    combo_component: bool = False,
) -> float:
    """Absolute edit strength from intensity + variation type (identity-first).

    Expression edits are significantly softer. Background uses its dedicated
    scene-swap ladder so the backdrop changes while the prompt locks identity.
    """
    pose_expr = is_pose_expression_combo(var_type)
    _, resolved = parse_intensity(
        intensity,
        prefer_weaker=pose_expr or ("+" in str(var_type)) or has_expression(var_type),
    )
    vt = str(var_type).lower()
    if "background" in vt:
        return float(BACKGROUND_INTENSITY_TO_STRENGTH.get(resolved, 0.65))
    base = INTENSITY_TO_STRENGTH.get(resolved, 0.28)

    # --- Combined "+" edits ---
    # Historically this stacked three softeners (x0.20, then x0.35 for
    # expression, then a 0.03-0.05 cap) on top of the caller's step_scale,
    # collapsing medium combos to ~0.006 — the "identity 0.70 but -0.8" grade
    # is exactly a combo whose second edit never reached visibility. Combos
    # are kept only slightly below singles now: two visible edits compound
    # identity drift, but both MUST be visible to score at all.
    # Top-10 separator: lighting+pose must map before the generic combo
    # softeners. On far+far this yields a real edit magnitude instead of the
    # previous ~0.04 effective strength / seed-like output.
    if is_lighting_pose_combo(vt):
        # 2026-09-08 pe: milder LP far variants — IdentityBlock ~0.49–0.58 empties.
        # Soften pose/light magnitude; face-lock recover aims >=0.65 with edit>=0.08.
        return max(0.10, float(base * 0.56))

    if "+" in vt:
        base = base * 0.80
        if pose_expr or has_expression(vt):
            base = base * 0.90
            if pose_expr:
                cap = _POSE_EXPR_STRENGTH_CAP.get(resolved, 0.20)
                base = min(base, cap)
        combo_floor = 0.16 if pose_expr else 0.18
        return max(combo_floor, float(base))

    # --- Sequential combo component ---
    if combo_component:
        if "expression" in vt:
            base = base * 0.28  # mildest (expression ordered last)
        elif "pose" in vt:
            base = base * 0.42
        elif "lighting" in vt:
            base = base * 0.55
        else:
            base = base * 0.50
        return max(0.012, float(base))

    # --- Standalone singles ---
    if "expression" in vt:
        return max(0.03, base * 0.50)
    if "pose" in vt:
        return max(0.05, base * 0.70)
    return float(base)


def initial_retry_scale(var_type: str) -> float:
    """First-attempt strength_scale multiplier (expression/combo start softer)."""
    vt = str(var_type).lower()
    if is_lighting_expression_combo(var_type):
        # 2026-09-08 pe: LE+expr far still IdentityBlock / too_similar ridge —
        # mild first-pass; visible lighting+closed-mouth via prompt (not NO_EDIT).
        return 0.82
    if is_lighting_pose_combo(var_type):
        # 2026-09-08 pe: milder LP far → mid-band ada>=0.65 before skip.
        return 0.66
    if is_pose_expression_combo(var_type) or (has_expression(var_type) and "+" in vt):
        # 2026-09-08 pe: softer first-pass (ada 0.65–0.72) but keep edit visible
        # via closed-mouth+pose prompt; identity-safe retry must not go NO_EDIT.
        return 0.55
    if "+" in vt:
        return 0.80
    if has_expression(var_type):
        return 0.55
    if is_pure_background(vt):
        return 1.00
    if "pose" in vt or "lighting" in vt:
        return 0.90
    return 0.90


def _intensity_phrase(intensity: str) -> str:
    """Short intensity language for prompts (identity-safe; no dramatic wording).

    Combined intensities (e.g. ``far+medium``) mention both components mildly.
    """
    parts = [p.strip().lower() for p in str(intensity).split("+") if p.strip()]
    if not parts:
        parts = [DEFAULT_INTENSITY]

    def _one(key: str) -> str:
        # Must increase monotonically. These previously read light="very subtle",
        # medium="moderate", far="noticeable but same person" — so "far" asked for
        # LESS change than "medium". On a step-wise distilled model the prompt is
        # the only live magnitude control (guidance_scale is discarded), so an
        # inverted ladder means far requests were graded as intensity mismatches.
        if key == "light":
            return "subtle but clearly visible"
        if key == "far":
            return "large and immediately obvious, still the same person"
        return "clear and unmistakable"

    if len(parts) == 1:
        return _one(parts[0])
    return " + ".join(_one(p) for p in parts)


# Only words that threaten IDENTITY belong here. Magnitude words ("pronounced",
# "strong head turn", "big smile") describe the edit the validator asked for, and
# deleting them from its own spec is how a far request turned into an unapplied
# edit and a -0.8. The prompt is the only magnitude control on a distilled model,
# so it must keep the requested magnitude intact.
_BANNED_PROMPT_WORDS = (
    "completely different",
    "heavy makeup",
    "new face",
    "fashion makeover",
    "makeover",
    "beauty filter",
)

_FEMALE_CODED_COVERINGS = (
    "hijab", "niqab", "burqa", "chador", "khimar", "veil", "headscarf",
)


def _sanitize_edit_spec(text: str) -> str:
    """Strip banned aggressive words from validator detail/description."""
    cleaned = text or ""
    for bad in _BANNED_PROMPT_WORDS:
        cleaned = re.sub(re.escape(bad), "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?:\s*,\s*){2,}", ", ", cleaned)  # drop empty comma holes
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .,;")
    return cleaned


# Deliberately minimal. This used to strip "far", "strong", "pronounced",
# "large pose" and "big smile" — i.e. the exact words carrying the requested
# intensity — and then, if fewer than 8 characters survived, replace the whole
# spec with "tiny head micro-tilt". A far+far pose+expression request could
# therefore be executed as a micro-tilt and graded as no edit applied.
_POSE_EXPR_SOFTEN_WORDS = (
    "extreme",
    "radical",
    "drastic",
)


def _soften_pose_expression_edit_spec(
    text: str,
    intensity: str = "medium",
    *,
    short_fallback: Optional[str] = None,
) -> str:
    """Strip only identity-threatening words; keep the requested magnitude."""
    cleaned = _sanitize_edit_spec(text or "")
    for bad in _POSE_EXPR_SOFTEN_WORDS:
        cleaned = re.sub(re.escape(bad), "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?:\s*,\s*){2,}", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .,;:")
    # Combo pose must stay milder than single-edit (single far is 25–40°,
    # medium 15–25°). Never restore 45–50° near-profile. 2026-09-08 pe:
    # first-pass far ~8–12° (was 10–14) / medium ~6–10° — lift IdentityBlock
    # 0.49–0.58 → >=0.65 while closed-mouth expression keeps edit>=0.08.
    cleaned = re.sub(
        r">?\s*±?\s*45°\s*rotation\s*\(near-profile view, significant angle change\)",
        "8–12° three-quarter head turn with both eyes clearly visible",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"±?\s*30°\s*rotation\s*\(clear head turn, profile partially visible\)",
        "6–10° three-quarter head turn",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Drop leftover conjunction-only crumbs after stripping.
    cleaned = re.sub(r"^(?:and|or|with|plus)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+(?:and|or|with|plus)$", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip(" .,;:")
    if len(cleaned) < 8:
        if short_fallback:
            return short_fallback
        # Fall back at the REQUESTED magnitude, never at a fixed micro level.
        key = _intensity_key_local(intensity)
        return {
            "light": "slight head turn and a small change of expression",
            "far": (
                "clear three-quarter head turn of about 8–12 degrees and a "
                "soft closed-mouth change of expression"
            ),
        }.get(key, "clear head turn of about 6–10 degrees and an obvious "
                   "soft closed-mouth change of expression")
    return cleaned


def _intensity_key_local(intensity: str) -> str:
    """Strongest component of a possibly-combined intensity string."""
    parts = [p.strip().lower() for p in str(intensity).split("+") if p.strip()]
    if "far" in parts:
        return "far"
    if parts and all(p == "light" for p in parts):
        return "light"
    return "medium"


def _component_intensity_key(
    var_type: str,
    intensity: str,
    component: str,
) -> str:
    """Return one component's requested tier without collapsing a mixed combo."""
    types = [part.strip().lower() for part in str(var_type).split("+") if part.strip()]
    tiers = [part.strip().lower() for part in str(intensity).split("+") if part.strip()]
    needle = str(component).lower()
    for idx, item in enumerate(types):
        if needle in item and idx < len(tiers):
            return _intensity_key_local(tiers[idx])
    return _intensity_key_local(intensity)


def _combo_expression_directive(expr_key: str) -> str:
    """Closed-mouth combo expression wording. Milder than single-edit far."""
    key = str(expr_key).strip().lower()
    if key == "light":
        return (
            "a small but unmistakable closed-mouth smile with both mouth "
            "corners raised, cheeks engaged, and a visible change in the eyes"
        )
    if key == "far":
        return (
            "a soft closed-mouth milder smile with slightly raised mouth "
            "corners and a hint of smiling eyes, while preserving the seed lip "
            "contour and facial geometry; do not open the mouth, laugh, or invent teeth"
        )
    return (
        "a mild closed-mouth smile with slightly raised mouth corners and "
        "a visible change in the eyes while preserving the seed lip contour "
        "and facial geometry; do not expose or invent teeth"
    )


def _rewrite_combo_expression_wording(prompt: str, expr_key: str = "far") -> str:
    """Replace leftover pronounced/open-mouth expression with combo closed-mouth."""
    if not prompt:
        return prompt
    directive = _combo_expression_directive(expr_key)
    out = prompt
    out = re.sub(
        r"PRONOUNCED laughing, surprised, or concerned expression, immediately "
        r"obvious in the mouth, eyes, and brows; never reduce a far expression "
        r"to a small closed-mouth smile\. Still the same person\.",
        f"{directive}. Still the same person.",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"The expression must be pronounced and immediately obvious in the mouth, "
        r"eyes, and brows; do not reduce it to a small closed-mouth smile\.",
        (
            "The expression must be a soft closed-mouth milder smile, visible "
            "in the mouth corners and eyes; teeth hidden."
        ),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"a pronounced laughing, surprised, or concerned expression",
        directive,
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"Laughing, surprised, concerned, or other pronounced expression",
        directive,
        out,
        flags=re.IGNORECASE,
    )
    return out


def _demote_combo_expression_wording(prompt: str, *, aggressive: bool = False) -> str:
    """Identity-fail retry: demote combo expression wording toward light.

    Default: one tier (far→medium). Aggressive (PE/LE identity fail): jump to
    light closed-mouth milder smile so retry aims AdaFace >= 0.65.
    """
    if not prompt:
        return prompt
    out = _rewrite_combo_expression_wording(prompt, "far")
    far_dir = _combo_expression_directive("far")
    med_dir = _combo_expression_directive("medium")
    light_dir = _combo_expression_directive("light")
    target = light_dir if aggressive else med_dir
    if far_dir.lower() in out.lower():
        out = re.sub(re.escape(far_dir), target, out, count=1, flags=re.IGNORECASE)
        if aggressive:
            return out
        # non-aggressive stops at medium
        return out
    old_pe_far = (
        "a clear closed-mouth smile with raised mouth corners, modest "
        "cheek lift, and smiling eyes"
    )
    if old_pe_far.lower() in out.lower():
        out = re.sub(re.escape(old_pe_far), target, out, count=1, flags=re.IGNORECASE)
        return out
    if aggressive and med_dir.lower() in out.lower():
        out = re.sub(re.escape(med_dir), light_dir, out, count=1, flags=re.IGNORECASE)
        return out
    return out


_BACKGROUND_FALLBACK_SCENES = {
    # 2026-09-05 bgin: stronger INDOOR destinations so background_in first ada
    # lands ~0.65–0.72 (prior living-room/office near-copies → ~0.80+ skip).
    # 2026-10-25: two destinations per tier made thousands of submissions share
    # the same kitchen/cafe/gym/atrium scene (reviewer grade "Duplicate" -0.6
    # seen on background_in). Larger pools of the same concrete style.
    "light": {
        "indoor": (
            "a fully different windowless kitchen with tiled backsplash, cabinets, and island depth",
            "a clearly different bookstore aisle with tall shelves, carpet, and warm ceiling lights",
            "a home study with built-in walnut bookshelves, a desk lamp, and a framed print",
            "a quiet hotel room with a headboard wall, bedside lamps, and heavy curtains drawn",
            "a dental clinic waiting room with upholstered chairs, a reception counter, and wall art",
            "a small bakery interior with glass pastry cases, menu boards, and pendant lights",
            "a carpeted conference room with a long table, office chairs, and a wall screen",
            "a cozy living room with a sofa, a patterned rug, a floor lamp, and framed photos",
            "a music practice room with acoustic foam panels, a piano, and a guitar on a stand",
            "a hair salon interior with mirror stations, styling chairs, and shelf lighting",
            "a school classroom with desks, a chalkboard, and bulletin boards on the walls",
            "a pharmacy aisle with shelves of boxed products and bright ceiling lights",
        ),
        "outdoor": (
            "a busy outdoor waterfront promenade with railings, boats, open sky, and deep horizon",
            "a tree-lined city boulevard with storefronts, sidewalks, traffic, and bright open sky",
            "a suburban street with front lawns, parked cars, and maple trees under open sky",
            "a public park lawn with benches, a fountain, and tall trees in daylight",
            "a small-town main street with brick shopfronts, awnings, and lamp posts",
            "a riverside walking path with a railing, reeds, and a distant bridge",
            "a university campus quad with stone buildings, paths, and green lawns",
            "a botanical garden path with flower beds, hedges, and a greenhouse behind",
        ),
    },
    "medium": {
        "indoor": (
            "a busy cafe interior with marble tables, counter, pendant lights, and enclosed walls",
            "an indoor gym weight room with racks, mats, mirrors, and fluorescent ceiling lights",
            "a public library reading room with long wooden tables, green lamps, and book stacks",
            "a restaurant dining room with booths, table settings, and warm wall sconces",
            "a hospital corridor with handrails, doors, and bright overhead panel lights",
            "an open-plan office with desks, monitors, glass partitions, and ceiling lights",
            "a supermarket aisle with stocked shelves, price tags, and long fluorescent lights",
            "an indoor swimming pool hall with tiled walls, lane ropes, and high ceilings",
            "a museum hall with display cases, track lighting, and polished floors",
            "a hotel lobby with a reception desk, armchairs, and a marble floor",
            "a clothing boutique with garment racks, mirrors, and spotlit shelves",
            "a recording studio control room with a mixing desk, monitors, and wood panels",
        ),
        "outdoor": (
            "an outdoor farmers market square with stalls, canopies, pavement, and open air",
            "a mountain overlook trail with rocks, pines, wide vista, and clear sky",
            "a sandy beach with dunes, beach grass, and ocean waves under open sky",
            "a city rooftop terrace with railings, planters, and a skyline view",
            "a cobblestone old-town square with a clock tower and cafe tables outdoors",
            "a harbor quay with fishing boats, crates, and gulls under open sky",
            "a forest trail with tall pines, ferns, and dappled sunlight",
            "a vineyard hillside with rows of vines and rolling hills under sky",
        ),
    },
    "far": {
        "indoor": (
            "a multi-level indoor atrium lobby with stone floors, escalators, and tall glass walls indoors",
            "a university lecture hall with tiered seats, a large whiteboard, and ceiling projectors",
            "an airport departure lounge interior with rows of seats, gate signs, and high ceilings",
            "an indoor shopping mall concourse with storefronts, railings, and skylights above",
            "a cathedral-like hall interior with tall columns, arches, and warm chandeliers",
            "an indoor ice rink arena with boards, bleachers, and bright arena lights",
            "a train station main hall interior with departure boards, benches, and arched ceiling",
            "a warehouse interior with tall metal shelving, pallets, and industrial lamps",
            "a theater auditorium with red velvet seats, balcony tiers, and stage lights",
            "a modern laboratory with benches, glassware, fume hoods, and white walls",
            "an indoor basketball court with polished wood floor, hoops, and stands",
            "a grand ballroom with chandeliers, parquet floor, and mirrored walls",
        ),
        "outdoor": (
            "a coastal boardwalk with pier pylons, ocean horizon, and open sky",
            "a stadium plaza outdoors with wide paving, banners, crowd depth, and sky",
            "a desert canyon overlook with red rock walls and a wide blue sky",
            "a snowy mountain village street with chalets and pine-covered slopes",
            "a tropical beach with palm trees, white sand, and turquoise water",
            "a busy downtown crosswalk with skyscrapers, taxis, and open sky",
            "a lakeside pier with wooden planks, moored boats, and forested hills",
            "a historic castle courtyard with stone walls and towers under open sky",
        ),
    },
}

# Aggressive alternate indoor destinations for background_in TOO_SIMILAR escalate.
_BG_IN_ESCALATE_DESTINATIONS = (
    "a commercial kitchen with stainless counters, hanging pans, and tiled walls",
    "an industrial loft gym with exposed brick, weight racks, and high blinds",
    "a hotel corridor with patterned carpet, wall sconces, and numbered doors",
    "a subway station concourse with tiled walls, overhead signs, and benches (fully enclosed indoors)",
    "a modern art gallery with white walls, spotlights, and large canvases",
    "a glass-walled office atrium with indoor plants, stone floors, and mezzanine railings",
    "a bowling alley interior with lanes, ball returns, and neon wall signs",
    "an indoor climbing gym with colorful holds on tall walls and crash mats",
    "a laundromat with rows of washing machines, folding tables, and tiled floor",
    "a cinema lobby with a concession counter, movie posters, and carpet",
    "a hardware store aisle with tool racks, paint cans, and fluorescent ceiling lights",
    "a wine cellar with stone arches, oak barrels, and warm wall lamps",
)
# Aggressive outdoor / scene destinations for background_out / background_edit
# TOO_SIMILAR escalate (aim ada ≤0.78 with CLEAR place change).
_BG_OUT_ESCALATE_DESTINATIONS = (
    "a busy outdoor city boulevard with storefronts, sidewalks, traffic, and open sky",
    "a waterfront promenade with railings, boats, and distant skyline under open sky",
    "a tree-lined park path with benches, deep perspective, and bright daylight",
    "an outdoor farmers market with stalls, canopies, pavement, and open air",
    "a residential street with porches, parked cars, trees, and clear sky",
    "a mountain trail overlook with rocks, pines, and wide outdoor vista",
    "a sandy beach with dunes, beach grass, and ocean waves under open sky",
    "a cobblestone old-town square with a clock tower and cafe tables outdoors",
    "a harbor quay with fishing boats, crates, and open sky",
    "a university campus quad with stone buildings, paths, and green lawns",
    "a desert canyon overlook with red rock walls and a wide blue sky",
    "a lakeside pier with wooden planks, moored boats, and forested hills",
)
_BACKGROUND_FALLBACK_CALL = 0

# 2026-10-25: one background destination per generation call. The base prompt,
# the accessory scene lock, the escalate wording and the miner's retry dest swap
# each drew their own random room, so one prompt could name a cafe AND a gym
# and Klein rendered a split backdrop (archived live sample, graded Unclear /
# Duplicate class). Reset at the start of generate_single_variation.
_BG_DEST_CTX: Dict[str, Optional[str]] = {"dest": None}


def _reset_bg_destination(variation_request: Any) -> None:
    forced = None
    detail = (
        getattr(variation_request, "detail", None)
        or (variation_request.get("detail") if isinstance(variation_request, dict) else None)
        or ""
    )
    m = re.search(r"SCENE REPLACE to ([^.]{8,240})\.", str(detail))
    if m:
        forced = m.group(1).strip()
    _BG_DEST_CTX["dest"] = forced


def _bg_destination(pool) -> str:
    dest = _BG_DEST_CTX.get("dest")
    if not dest:
        dest = random.choice(tuple(pool))
        _BG_DEST_CTX["dest"] = dest
    return dest


def _background_fallback_scene(intensity: str) -> Tuple[str, str]:
    """Alternate fallback environments; randomize the scene inside each tier."""
    global _BACKGROUND_FALLBACK_CALL
    env = ("indoor", "outdoor")[_BACKGROUND_FALLBACK_CALL % 2]
    _BACKGROUND_FALLBACK_CALL += 1
    key = _intensity_key_local(intensity)
    return env, random.choice(_BACKGROUND_FALLBACK_SCENES[key][env])


def _exact_accessory_prompt(parsed: Dict[str, Any]) -> str:
    """Keep validator-specific headwear from collapsing to a generic category."""
    key = str(parsed.get("accessory_key") or "").lower()
    raw = str(parsed.get("raw_text") or "").lower()
    # request_parse checks baseball_cap before brim_hat, so the validator's
    # brim-hat wording "NOT a baseball cap" otherwise selects the forbidden
    # category. Resolve that explicit exclusion before trusting the parsed key.
    if "not baseball" in raw or "not a baseball" in raw:
        return (
            "ONLY one classic felt fedora hat: a tall creased fabric top with a "
            "pinched front and one broad flat fabric brim encircling the hat, "
            "projecting clearly over the forehead and around both sides and back"
        )
    if key == "baseball_cap":
        return (
            "ONLY a fitted six-panel baseball cap: a close rounded crown with "
            "visible seam panels, a top button, and one short curved visor "
            "projecting forward over the forehead"
        )
    if key == "brim_hat":
        return (
            "ONLY one classic felt fedora hat: a tall creased fabric top with a "
            "pinched front and one broad flat fabric brim encircling the hat, "
            "projecting clearly over the forehead and around both sides and back"
        )
    if key == "knit_winter_hat":
        return (
            "ONLY a close-fitting rib-knit winter beanie hugging the full crown, "
            "with a folded knit cuff above the ears and soft knitted texture"
        )
    if key == "bandana":
        return (
            "ONLY one unmistakable navy paisley cotton bandana in the classic flat "
            "head-kerchief style: one broad triangular cloth lying smooth and close "
            "to the scalp from a straight folded edge at the front hairline across "
            "the full crown, fitted flat at both temples with the paisley print "
            "clearly visible and both ears exposed. Secure it with one tiny fastening "
            "at the nape, entirely hidden behind the head; keep the frontal silhouette "
            "low and flat with no bow, loops, top knot, or raised headwrap shape"
        )
    if key == "headphones":
        return str(parsed.get("accessory_prompt") or "modern over-ear headphones")
    if key == "religious_head_covering":
        named_coverings = sum(
            term in raw for term in ("kippah", "taqiyah", "kufi", "turban", "hijab")
        )
        # The validator's generic option lists several examples and says
        # "appropriate to subject". Resolve it once to the parser's stable,
        # gender-appropriate selection, then express that one choice using the
        # same positive-only geometry as an explicit request.
        selected = str(parsed.get("accessory_prompt") or "").lower()
        generic_request = "appropriate to subject" in raw or named_coverings >= 3
        # Keep the parser's challenge-keyed subtype. A live background_edit
        # requested a white taqiyah/kufi, but overriding every generic male
        # request to a turban produced the wrong accessory category.
        specific = selected if generic_request else raw
        if "kippah" in specific:
            return (
                "ONLY one traditional palm-sized smooth black velvet Jewish kippah/yarmulke "
                "worn naturally on the crown: a shallow circular disk-like skullcap cupping the "
                "top-back of the scalp and following the head's curvature, centered "
                "behind the highest point of the head. The front hairline, forehead, "
                "and temples remain fully visible, with most hair visible around it"
            )
        if "taqiyah" in specific or "kufi" in specific:
            return (
                "ONLY a close-fitting cylindrical taqiyah/kufi prayer cap covering "
                "the crown, with a clearly visible side band and white woven fabric"
            )
        if "turban" in specific:
            if str(parsed.get("type") or "").strip().lower() == "background_edit":
                return (
                    "ONLY one unmistakable formal royal-blue Sikh dastar turban: a "
                    "structured full-crown covering made from one continuous cloth "
                    "wrapped in many tight, even diagonal pleats, forming a smooth tall "
                    "oval crown and a clean centered V-shaped pleated edge above the "
                    "forehead. Cover the entire scalp and hair while leaving the face "
                    "and both ears unobstructed; no twisted towel, fashion headwrap, "
                    "bow, top knot, loose scarf, or trailing tails"
                )
            return (
                "ONLY a large layered fabric turban with multiple visibly overlapping "
                "cloth wraps encircling the full crown and raised sides; thick wrapped silhouette"
            )
        if "hijab" in specific or "headscarf" in specific:
            return (
                "ONLY the requested modest headscarf/hijab fully covering every strand "
                "of hair, the hairline, and both ears, draping naturally over the shoulders; "
                "face fully visible"
            )
        return str(parsed.get("accessory_prompt") or "")
    return str(parsed.get("accessory_prompt") or "")


def _gender_safe_edit_spec(edit_spec: str, subject_gender: str) -> Tuple[str, str]:
    """Filter gender-mismatched accessories from edit_spec.

    Returns (safe_edit_spec, accessory_note). Prefer identity+gender consistency
    over wrong-gender costume when validator text conflicts with seed gender.
    Male + hijab/veil conflict: DO NOT apply the accessory (strip it).
    """
    text = edit_spec or ""
    lower = text.lower()
    note = ""

    has_female = any(w in lower for w in _FEMALE_CODED_COVERINGS)
    has_generic = any(
        k in lower
        for k in ("religious head covering", "head covering")
    )
    named_religious = sum(
        term in lower for term in ("kippah", "taqiyah", "kufi", "turban", "hijab")
    )
    exact_named_covering = 0 < named_religious < 3 and "appropriate to subject" not in lower

    if subject_gender == "male" and has_female:
        # Substitute a male-appropriate covering — do NOT drop the accessory
        # (the grader scores accessory presence, not AdaFace).
        for w in _FEMALE_CODED_COVERINGS:
            text = re.sub(re.escape(w), "turban, kippah, or taqiyah", text, flags=re.IGNORECASE)
        text = re.sub(r"(?:\s*,\s*){2,}", ", ", text)
        text = re.sub(r"\s{2,}", " ", text).strip(" .,;")
        note = (
            "Subject is male (same man). NEVER add hijab, niqab, veil, or female headscarf. "
            "REQUIRED: turban, kippah, or taqiyah, clearly visible. Keep the same man's face."
        )
    elif exact_named_covering:
        note = (
            "REQUIRED ACCESSORY LOCK: render exactly the one named head covering; "
            "do not substitute a different covering or add a second head item."
        )
    elif subject_gender == "male" and has_generic:
        for w in _FEMALE_CODED_COVERINGS:
            text = re.sub(re.escape(w), "turban, kippah, or taqiyah", text, flags=re.IGNORECASE)
        text = re.sub(r"(?:\s*,\s*){2,}", ", ", text)
        text = re.sub(r"\s{2,}", " ", text).strip(" .,;")
        note = (
            "Subject is male (same man). NEVER hijab/niqab/veil/headscarf. "
            "REQUIRED covering: turban, kippah, or taqiyah only. Do not omit it."
        )
    elif has_generic or has_female:
        if subject_gender == "female":
            note = (
                "Subject is female (same woman). If a covering is requested, "
                "use a woman-appropriate covering; do not alter the face."
            )
        else:
            note = (
                "Match the seed person's sex presentation; "
                "never put a hijab on a male-presenting subject; do not alter the face."
            )

    text = _sanitize_edit_spec(text)
    return text, note

# =============================================================================
# Available models
# =============================================================================

AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    # ── Base models (default pool for random selection) ──
    "flux_klein": {
        "model_id": "black-forest-labs/FLUX.2-klein-4B",
        "type": "flux_klein",
        "params": "4B",
        "license": "FLUX.1 dev non-commercial (commercial available from BFL)",
        "base": True,
        "notes": (
            "Original default. Lightweight, fast inference. "
            "Good baseline for GPU-constrained setups."
        ),
    },
    "pulid": {
        "model_id": "guozinan/PuLID (Nunchaku) / FLUX.1-Kontext-dev (fallback)",
        "type": "pulid",
        "params": "~12B",
        "license": "NeurIPS 2024 (ByteDance) / FLUX dev non-commercial",
        "base": True,
        "notes": (
            "PuLID: Pure and Lightning ID Customization. Very high identity "
            "fidelity. Uses Nunchaku PuLIDFluxPipeline on CUDA; falls back to "
            "FLUX.1 Kontext when Nunchaku is unavailable."
        ),
    },
    "pulid_flux2": {
        "model_id": "black-forest-labs/FLUX.2-klein-4B",
        "type": "pulid_flux2",
        "params": "4B",
        "license": "FLUX.1 dev non-commercial",
        "base": True,
        "notes": (
            "FLUX.2 Klein backbone compatible with Fayens PuLID-FLUX2 adapter "
            "weights (pulid_flux2_klein_v1/v2.safetensors). Strong identity "
            "preservation with reduced artifacts."
        ),
    },
    # ── Recommended alternatives ──
    "flux_kontext": {
        "model_id": "black-forest-labs/FLUX.1-Kontext-dev",
        "type": "flux_kontext",
        "params": "12B",
        "license": "FLUX.1 dev non-commercial (commercial $999/mo from BFL)",
        "base": False,
        "notes": (
            "Context-aware editing model from Black Forest Labs. Best text-guided "
            "editing quality with minimal visual drift. Requires ≥24 GB VRAM."
        ),
    },
    "qwen": {
        "model_id": "Qwen/Qwen-Image-Edit-2511",
        "type": "qwen",
        "params": "~14B",
        "license": "Check Qwen model card",
        "base": False,
        "notes": (
            "Qwen's instruction-based image editor. Strong prompt following. "
            "Requires latest diffusers from source and torchvision."
        ),
    },
}

BASE_MODELS = [k for k, v in AVAILABLE_MODELS.items() if v.get("base")]

# =============================================================================
# Module state
# =============================================================================

_cached_pipeline: Any = None
_cached_model_key: Optional[str] = None

# =============================================================================
# Model selection
# =============================================================================


def _nunchaku_available() -> bool:
    """True when the Nunchaku PuLID backend can actually be imported."""
    import importlib.util

    try:
        return importlib.util.find_spec("nunchaku") is not None
    except (ImportError, ValueError):
        return False


def _select_model() -> str:
    """Choose the model for this generation round.

    Identity-first default: ``pulid`` unless ``MIID_MODEL`` is set or
    ``MIID_MODEL_RANDOM=1`` picks among base models.
    """

    forced = os.environ.get("MIID_MODEL", "").strip().lower()
    # Default off — prefer pulid for identity preservation / high scores.
    random_flag = os.environ.get("MIID_MODEL_RANDOM", "0").strip().lower() in (
        "1", "true", "yes",
    )

    if forced and forced in AVAILABLE_MODELS:
        selected_model = forced
        logger.info("Model forced via MIID_MODEL env var: %s", selected_model)
    elif random_flag:
        selected_model = random.choice(BASE_MODELS)
        logger.info("Randomly selected model for this round: %s", selected_model)
    else:
        # `pulid` only delivers identity conditioning through Nunchaku. Without
        # that package its loader falls back to FLUX.1-Kontext, whose weights are
        # gated and not cached here, so the load throws and _get_pipeline quietly
        # drops to flux_klein — while the generator is still chosen from the
        # requested key, so generation runs through the pulid path against a
        # Klein pipeline, passing a bare image instead of the list it expects and
        # discarding id_weight. The result claimed to be identity-first while
        # carrying no identity conditioning at all. Pick the backend that matches
        # what is actually installed; this re-selects pulid by itself if Nunchaku
        # is ever added.
        if "pulid" in AVAILABLE_MODELS and _nunchaku_available():
            selected_model = "pulid"
        elif "pulid_flux2" in AVAILABLE_MODELS:
            selected_model = "pulid_flux2"
        else:
            selected_model = "flux_klein"
        logger.info(
            "Using identity-first default model: %s "
            "(override with MIID_MODEL=..., or MIID_MODEL_RANDOM=1)",
            selected_model,
        )

    cfg = AVAILABLE_MODELS[selected_model]
    logger.info(
        "  model_id=%s  params=%s  license=%s",
        cfg["model_id"], cfg["params"], cfg["license"],
    )
    return selected_model


def get_selected_model_info(model_key: Optional[str] = None) -> Dict[str, Any]:
    """Return config dict for a selected model key (or choose one now)."""
    key = model_key or _select_model()
    return {"key": key, **AVAILABLE_MODELS[key]}


# =============================================================================
# HF token helper
# =============================================================================


def _get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or ""
    if not token:
        raise RuntimeError(
            "Missing Hugging Face token.  Set HF_TOKEN or HUGGINGFACE_TOKEN "
            "in your environment, e.g.\n  export HF_TOKEN=\"hf_...\""
        )
    return token


# =============================================================================
# Loaders — each imports from the corresponding model module.
# Lazy imports keep startup fast and avoid loading unneeded dependencies.
# =============================================================================


def _load_flux_klein() -> Any:
    from .models.flux_klein_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_pulid() -> Any:
    from .models.pulid_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_pulid_flux2() -> Any:
    from diffusers import Flux2KleinPipeline
    from huggingface_hub import hf_hub_download
    from .models.pulid_flux2_model import MODEL_ID, _dtype
    from .models._cuda_place import place_diffusers_pipeline

    # A validator deadline cannot accommodate Hub/CAS downloads. Provision the
    # cache before serving; keep the existing dtype and device/offload policy.
    token = _get_hf_token()
    cached_index = hf_hub_download(MODEL_ID, "model_index.json", token=token,
                                   local_files_only=True)
    pipe = Flux2KleinPipeline.from_pretrained(
        os.path.dirname(cached_index), torch_dtype=_dtype(DEVICE), token=token,
        low_cpu_mem_usage=True, local_files_only=True,
    )
    place_diffusers_pipeline(
        pipe, DEVICE, default_offload_on_cuda=True,
        prefer_sequential_offload=True,
    )
    return pipe


def _load_flux_kontext() -> Any:
    from .models.flux_kontext_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_qwen() -> Any:
    from .models.qwen_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


_MODEL_LOADERS: Dict[str, Any] = {
    "flux_klein":   _load_flux_klein,
    "pulid":        _load_pulid,
    "pulid_flux2":  _load_pulid_flux2,
    "flux_kontext": _load_flux_kontext,
    "qwen":         _load_qwen,
}


def _get_pipeline(model_key: str) -> Any:
    """Load the selected model pipeline and reuse it.

    If loading fails, we fall back to ``flux_klein`` so the miner can still run.
    """
    global _cached_pipeline, _cached_model_key

    if _cached_pipeline is not None and _cached_model_key == model_key:
        return _cached_pipeline

    loader = _MODEL_LOADERS.get(model_key)
    if loader is None:
        raise ValueError(
            f"No loader for model '{model_key}'.  "
            f"Available: {list(_MODEL_LOADERS.keys())}"
        )

    logger.info(
        "Loading pipeline: %s (%s) …",
        model_key, AVAILABLE_MODELS[model_key]["model_id"],
    )

    try:
        _cached_pipeline = loader()
    except Exception as exc:
        if model_key in ("flux_klein", "pulid_flux2"):
            # Do not turn a cache-only failure into another unbounded download
            # (or silently switch the configured pulid_flux2 model).
            raise
        logger.warning(
            "Failed to load %s: %s — falling back to flux_klein", model_key, exc,
        )
        _cached_pipeline = _load_flux_klein()
        _cached_model_key = "flux_klein"
        return _cached_pipeline

    _cached_model_key = model_key
    logger.info("Pipeline ready: %s", model_key)
    return _cached_pipeline


# =============================================================================
# Helper functions for reading the request and building the prompt.
# =============================================================================


_INTENSITY_RANK = {"light": 0, "medium": 1, "far": 2}


def parse_intensity(
    raw: Optional[str],
    *,
    prefer_weaker: bool = False,
) -> Tuple[str, str]:
    """Parse intensity string into (raw, resolved_for_strength).

    Supports ``light`` / ``medium`` / ``far`` and combined ``far+medium``.
    Default: strength uses the STRONGER of the two (light < medium < far).
    ``prefer_weaker=True`` (pose+expression only): use the WEAKER token.
    Prompt text should keep the raw string.
    """
    raw_s = (str(raw).strip() if raw is not None else "") or DEFAULT_INTENSITY
    parts = [p.strip().lower() for p in raw_s.split("+") if p.strip()]
    valid = [p for p in parts if p in INTENSITY_TO_STRENGTH]
    if not valid:
        return raw_s, DEFAULT_INTENSITY
    if len(valid) == 1:
        return raw_s, valid[0]
    if prefer_weaker:
        resolved = min(valid, key=lambda p: _INTENSITY_RANK.get(p, 1))
    else:
        resolved = max(valid, key=lambda p: _INTENSITY_RANK.get(p, 1))
    return raw_s, resolved


def _canonical_background_type(req: Any, var_type: str) -> str:
    """Use upstream background names for submission only; keep local generation/QA types."""
    if var_type in ("background_in", "background_out"):
        return var_type
    if var_type not in ("background_edit", "background"):
        return var_type
    description = getattr(req, "description", None) or (
        req.get("description") if isinstance(req, dict) else None
    ) or ""
    detail = getattr(req, "detail", None) or (
        req.get("detail") if isinstance(req, dict) else None
    ) or ""
    blob = f"{description} {detail}".lower()
    if "outdoor" in blob:
        return "background_out"
    return "background_in"


def _get_type_and_intensity(req: Any) -> Tuple[str, str, str]:
    """Extract type + raw intensity + resolved intensity for strength.

    pose+expression resolves combined intensity to the WEAKER token;
    other types keep stronger-wins.

    Returns:
        (var_type, raw_intensity, resolved_intensity)
    """
    var_type = getattr(req, "type", None) or (req.get("type") if isinstance(req, dict) else None)
    intensity = getattr(req, "intensity", None) or (req.get("intensity") if isinstance(req, dict) else None)
    if not var_type:
        raise ValueError("variation_requests entry missing 'type'")
    raw_intensity, resolved = parse_intensity(
        intensity,
        prefer_weaker=is_pose_expression_combo(var_type),
    )
    return (var_type, raw_intensity, resolved)


def _intensity_guidance(intensity: str, var_type: str = "") -> str:
    """Match intensity language to grader expectations (surgical, not creative)."""
    # Combined types use intensities joined with '+' (e.g. medium+far).
    parts = [p.strip() for p in str(intensity).split("+") if p.strip()]
    if not parts:
        parts = [DEFAULT_INTENSITY]
    # light+light etc. would otherwise render the identical phrase twice.
    parts = list(dict.fromkeys(parts))

    vt = str(var_type).lower()
    phrases = []
    for p in parts:
        if "pose" in vt:
            degrees = {"light": "10–15", "medium": "15–20", "far": "20–25"}.get(
                p, "15–20"
            )
            phrases.append(
                f"{p} pose intensity: a clearly visible {degrees} degree head turn"
            )
        elif "lighting" in vt:
            magnitude = {
                "light": "clearly visible KEY/FILL shift (one cheek brighter; not flat frontal)",
                "medium": "strong directional KEY light with obvious cheek/jaw shadow and colour-temp shift",
                "far": "dramatic one-sided KEY light, deep shadows, clear warmer/cooler colour-temperature change",
            }.get(p, "strong directional KEY/FILL lighting change")
            phrases.append(
                f"{p} lighting intensity: {magnitude} — LIGHTING MUST BE UNMISTAKABLE"
            )
        elif "expression" in vt:
            magnitude = {
                "light": "small but visible",
                "medium": "clear natural",
                "far": "pronounced but natural",
            }.get(p, "clear natural")
            phrases.append(f"{p} expression intensity: {magnitude} expression change")
        elif "background" in vt:
            magnitude = {
                "light": "STABLE mid-band (~0.65–0.75) SCENE REPLACE to a different room/outdoor location — new objects, layout, and depth (not tint/blur only)",
                "medium": "STABLE mid-band (~0.65–0.75) SCENE REPLACE: unmistakably different location with new architecture, objects, depth, and ambience",
                "far": "STABLE CLEAR SCENE REPLACE toward mid-band identity ~0.65–0.75 — new location with distinct architecture, objects, and depth (same face)",
            }.get(p, "STABLE mid-band (~0.65–0.75) SCENE REPLACE to a clearly different real location")
            phrases.append(f"{p} background intensity: {magnitude}")
        else:
            magnitude = "small but visible" if p == "light" else (
                "large and obvious" if p == "far" else "clear and unmistakable"
            )
            phrases.append(f"{p} intensity: {magnitude} requested change")
    return "; ".join(phrases)


def _freeze_clause(var_type: str, edit_spec: str = "") -> str:
    """Tell the model which attributes must stay frozen for exact-edit scoring."""
    # Combined types list every component that IS allowed to change.
    components = [c.strip().lower() for c in str(var_type).split("+") if c.strip()]
    aliases = {
        "pose": "pose_edit",
        "lighting": "lighting_edit",
        "expression": "expression_edit",
        "background": "background_edit",
        "background_in": "background_edit",
        "background_out": "background_edit",
        "screen": "screen_replay",
    }
    allowed = {aliases.get(component, component) for component in components}

    freeze_map = {
        "pose_edit": "head pose / camera angle",
        "lighting_edit": "lighting / illumination / shadows / color temperature",
        "expression_edit": "facial expression",
        "background_edit": "background / scene / environment",
        "screen_replay": "screen-replay presentation cues",
    }
    frozen = [
        label for key, label in freeze_map.items()
        if key not in allowed
    ]

    edit_l = (edit_spec or "").lower()
    accessory_requested = any(
        k in edit_l
        for k in (
            "accessory", "hijab", "turban", "kippah", "taqiyah",
            "head covering", "hat", "beanie", "bandana", "cap", "headphones",
            "additionally, include",
        )
    )
    identity_freeze = (
        "Keep the same person: same age, biological sex / gendered appearance, "
        "ethnicity, skin tone, and facial structure."
    )
    if accessory_requested:
        hair_note = (
            "Hair/clothing may change ONLY as needed to wear the requested accessory; "
            "do not restyle unrelated clothing."
        )
    else:
        hair_note = "Do NOT change clothing, hair, or makeup."

    if not frozen:
        return f"{identity_freeze} {hair_note}"
    return (
        "Do NOT change anything else: "
        + ", ".join(frozen)
        + f". {identity_freeze} {hair_note}"
    )


def _infer_subject_gender(seed_filename: Optional[str] = None) -> str:
    """Infer subject gender in code (not in the image prompt).

    MIID seed filenames commonly encode sex as ``_m_`` / ``_f_``
    (e.g. ``0ad9417fe84e_m_doc.png``). Returns ``male``, ``female``, or ``unknown``.

    Note: do NOT put words like mustache / Adam's apple into generation prompts —
    diffusion models often DRAW those features when they appear in text.
    """
    name = (seed_filename or "").lower()
    if not name:
        return "unknown"
    if "_m_doc" in name or "_m_" in name or re.search(r"_m\.", name) or "_male" in name:
        return "male"
    if "_f_doc" in name or "_f_" in name or re.search(r"_f\.", name) or "_female" in name:
        return "female"
    return "unknown"


def _face_lock_clause() -> str:
    """Keep lip/neck identical to seed without naming facial-hair tokens."""
    return (
        "FACE LOCK: the output face must match the seed person's face exactly — "
        "same upper lip, same philtrum, same chin, same neck, same skin. "
        "Do not add, thicken, darken, or invent any hair on the lip or jaw. "
        "Do not reshape or emphasize the neck. "
        "If the seed is clean-shaven, the output MUST stay clean-shaven. "
    )


def _subject_gender_clause(gender: str) -> str:
    """Lock subject sex for accessories. Never mention facial-hair body parts in-prompt."""
    face_lock = _face_lock_clause()
    if gender == "male":
        return (
            "SUBJECT SEX: MALE (from seed filename metadata). "
            "Use only male-appropriate clothing and accessories. "
            f"{face_lock}"
        )
    if gender == "female":
        return (
            "SUBJECT SEX: FEMALE (from seed filename metadata). "
            "Use only female-appropriate clothing and accessories. "
            f"{face_lock}"
        )
    return (
        "SUBJECT SEX: unknown from filename — keep the same person as the seed photo; "
        "do not change sex presentation. "
        f"{face_lock}"
    )


def _accessory_gender_clause(edit_spec: str, gender: str = "unknown") -> str:
    """Prevent gender-mismatched accessories (e.g. hijab on a male subject)."""
    text = (edit_spec or "").lower()
    religious = any(
        k in text
        for k in (
            "religious head covering", "hijab", "turban", "kippah", "taqiyah",
            "head covering",
        )
    )
    accessory = religious or ("additionally, include" in text) or ("accessory" in text)
    if not accessory:
        return ""

    if religious:
        if gender == "male":
            return (
                "RELIGIOUS HEAD COVERING — SUBJECT IS MALE. "
                "FORBIDDEN: hijab, niqab, or any woman-coded covering. "
                "REQUIRED: turban, kippah, taqiyah, or another man-appropriate covering. "
                "Only add the covering; do not change the face, lips, or jaw vs the seed. "
            )
        if gender == "female":
            return (
                "RELIGIOUS HEAD COVERING — SUBJECT IS FEMALE. "
                "Use a hijab or another woman-appropriate covering. "
                "Only add the covering; do not change the face, lips, or jaw vs the seed. "
            )
        return (
            "RELIGIOUS HEAD COVERING — match the seed person: "
            "if the seed person is male-presenting, NEVER use a hijab "
            "(use turban, kippah, or taqiyah); "
            "if the seed person is female-presenting, a hijab is OK. "
            "Do not alter the face to signal sex. "
        )

    if gender == "male":
        return (
            "ACCESSORY RULE: subject is MALE — male-appropriate style only; "
            "never female-coded accessories; do not alter the face. "
        )
    if gender == "female":
        return (
            "ACCESSORY RULE: subject is FEMALE — female-appropriate style; "
            "do not alter the face. "
        )
    return (
        "ACCESSORY RULE: match the accessory to the seed person; "
        "never put a hijab on a male-presenting seed subject; do not alter the face. "
    )


def _pose_clause(var_type: str) -> str:
    if "pose_edit" not in str(var_type):
        return ""
    return (
        "POSE EDIT: rotate/turn the head as requested while keeping facial features sharp and "
        "fully recognizable — eyes, nose, mouth, jawline, ears, and skin details must stay "
        "clear and undistorted. Preserve bone structure; no melted cheeks, no warped eyes. "
        "Features should read clearly at the new angle (identity first). "
    )


def _expression_clause(var_type: str) -> str:
    if "expression_edit" not in str(var_type):
        return ""
    return (
        "EXPRESSION EDIT: change only the expression muscles; keep identity landmarks fixed "
        "(eye spacing, nose shape, brow ridge). No face morphing into a different person. "
    )


def _background_blend_clause(var_type: str) -> str:
    if "background_edit" not in str(var_type):
        return ""
    return (
        "BACKGROUND EDIT (visible scene change WITHOUT identity collapse): keep the subject's face, head, hairline, "
        "neck, and shoulders PIXEL-STABLE in identity — do not regenerate or beautify the face. "
        "Change the backdrop to a CLEARLY different location (new architecture, "
        "objects, layout, and depth — not a tint, blur, or near-copy of the seed scene). "
        "Seamlessly blend edges (hair/shoulders) into the new scene; "
        "match soft contact shadows so it looks photographed in that place. "
        "Never cut-and-paste a flat face plate; never change face shape. "
    )


def _face_quality_clause() -> str:
    """Keep faces real and identity-matchable (AdaFace >= 0.65 qualifies)."""
    return (
        "FACE QUALITY: photorealistic human face, correct anatomy, "
        "both eyes aligned, no melted/warped/asymmetric face, no extra limbs or fingers, "
        "no plastic/CGI look, no heavy beauty filter. "
        # The re-rendered faces came back visibly older and blotchier than the
        # seed — added wrinkles, folds and uneven patches were the single biggest
        # reason identity dropped on the pose/expression paths. Asking for
        # "natural skin texture" invites exactly that extra detail, so anchor the
        # skin to the seed's own and name the drift as forbidden.
        "SKIN: keep the seed person's own skin — same apparent age, same smoothness, "
        "same even tone. Do NOT add wrinkles, creases, folds, eye bags, blemishes, "
        "spots, redness, or blotchy/mottled patches. Do NOT age or weather the face. "
        f"{_face_lock_clause()}"
        "Identity must stay clearly the same person with face-recognition similarity "
        "0.65 or higher while still applying the requested edit. "
    )

def _combo_magnitude(intensity: str) -> Tuple[str, str]:
    """(magnitude phrase, both-visible requirement) for a combined edit.

    Every combined edit prompt used to open with "VERY SUBTLE ... only" and, for
    pose+expression, "tiny head micro-tilt ... do not perform a large pose
    change" — at every intensity, including far+far. The validator grades a
    combined edit on whether BOTH requested changes are visible, so those prompts
    asked for exactly what scores -0.8. They also contradicted the requested spec
    pasted in beside them, which is a good way to get incoherent output: the face
    drifts (identity down) without the edit landing (edit not applied).

    Calibration note (measured 2026-08-19, UID 33): a first pass set far to
    "large and immediately obvious" / "unmistakable at a glance". Across the
    first post-restart challenge every combo type fell through the validator's
    0.60 identity floor -- lighting+pose light+far 0.4395, pose+expression
    medium+far 0.4516, lighting+expression far+far 0.3211. The last is the
    tell: identity 0.32 with edit_applied only 0.35 is not a strong edit, it is
    the model redrawing a different person instead of editing this one. This
    backend has no FaceID conditioning (see _select_model), so identity is held
    by prompt wording alone and superlatives push it off the seed. The ladder is
    therefore held one tier below the validator's own words: far asks for
    "clear and unmistakable", not "large". The both-visible requirement is kept
    at every tier because that is what the combined-edit score actually grades.
    """
    key = _intensity_key_local(intensity)
    if key == "light":
        return (
            "gentle but visible",
            "both requested changes must be noticeable side by side with the original",
        )
    if key == "far":
        return (
            "clear and visible, still the same person",
            "both requested changes must be visible without redrawing the face",
        )
    return (
        "moderate but clearly visible",
        "both requested changes must be visible",
    )


def _preserves_indoor_context(req: Any) -> bool:
    def field(name):
        return str(req.get(name, "") if isinstance(req, dict) else getattr(req, name, "") or "")
    return (
        field("type").strip().lower() == "background_in"
        and field("intensity").strip().lower() == "light"
        and "same indoor context" in field("detail").lower()
    )


def _get_prompt_from_request(
    req: Any,
    var_type: str,
    intensity: str,
    subject_gender: str = "unknown",
    identity_boost: bool = False,
    geometry_lock: bool = False,
    parsed_request: Optional[Dict[str, Any]] = None,
) -> str:
    """Build an identity-first prompt from validator type/intensity/description/detail.

    Signature stays compatible with existing callers. Starts and ends with an
    identity lock; applies only the requested edit; enforces gender-safe accessories.
    """
    description = (
        getattr(req, "description", None)
        or (req.get("description") if isinstance(req, dict) else None)
        or ""
    )
    detail = (
        getattr(req, "detail", None)
        or (req.get("detail") if isinstance(req, dict) else None)
        or ""
    )
    description = (description or "").strip()
    detail = (detail or "").strip()

    if _preserves_indoor_context(req):
        from MIID.miner.request_parse import parse_variation_request
        from MIID.miner.face_ops import background_prompt_for_intensity
        parsed = parsed_request or parse_variation_request(req, subject_gender)
        accessory = _exact_accessory_prompt(parsed)
        scene = re.split(r"\.?\s*Additionally,\s*include\s*:\s*", detail,
                         maxsplit=1, flags=re.IGNORECASE)[0].strip(" .")
        return (
            "LIGHT INDOOR CONTEXT EDIT: "
            + background_prompt_for_intensity("light", scene, env="indoor")
            + " Make the requested wall colour or texture change clearly visible, "
            "while retaining the original indoor layout and background geometry. "
            "Keep a plain portrait backdrop plain; do not invent a furnished room. "
            + (f"REQUIRED ACCESSORY: {accessory}. " if accessory else "")
            + "Keep the exact same face, age, skin texture, expression, pose, framing, "
            "clothing and lighting. Hair may change only to wear the requested accessory. "
            "Photorealistic, no cutout edges or pasted subject."
        )

    # Build edit_spec ONLY from validator description/detail — do not invent edits.
    if detail and description and description not in detail:
        raw_spec = f"{description}. {detail}"
    elif detail:
        raw_spec = detail
    elif description:
        raw_spec = description
    else:
        raw_spec = f"{var_type} at {intensity} intensity"

    edit_spec, accessory_note = _gender_safe_edit_spec(raw_spec, subject_gender)
    if not edit_spec:
        edit_spec = f"{var_type} at {intensity} intensity"

    if subject_gender == "male":
        person = "man"
        gender_lock = (
            "same man; do not change sex or gender presentation; "
            "retain clearly male presentation"
        )
    elif subject_gender == "female":
        person = "woman"
        gender_lock = "same woman; do not change sex or gender presentation"
    else:
        person = "person"
        gender_lock = "do not change sex or gender presentation"

    geometry_clause = (
        "Keep the exact same face size and head scale as the reference. "
        "Do not enlarge, widen, or zoom the face. "
        "Do not stretch the face horizontally. "
        "Do not squash or rescale the head. "
    )
    # Strong identity lock on EVERY generation (AdaFace / identity preservation).
    identity_force = (
        "IDENTITY LOCK (highest priority): same person, exact same face identity, "
        "preserve facial features, consistent eyes nose mouth jaw hairline age and skin. "
        "The output MUST match the reference face for recognition. "
        "Apply only the requested edit; never reinvent, beautify, or average the face. "
    )

    identity_open = (
        f"{identity_force}"
        f"Same exact {person} as the reference photo. "
        "Preserve identical face geometry: same eyes, same nose, same mouth, "
        "same jaw, same skin tone, same age, same hairline. "
        f"{gender_lock}. {geometry_clause}"
        "Photorealistic natural face — no distortion, no melted features, "
        "no face swap, no collage."
    )
    identity_close = (
        f"Same exact {person} as the reference photo. Same face identity. "
        "Preserve facial features — consistent eyes, nose, mouth, jaw. "
        f"{gender_lock}. {geometry_clause}"
        "Highest priority: apply the requested edit faithfully; face identity "
        "must remain the same person (AdaFace >= 0.65)."
    )

    vt = str(var_type)
    vt_lower = vt.lower()
    # Pose / expression / combined edits destroy identity easiest — extra lock.
    hard_face_edit = (
        "pose" in vt_lower or "expression" in vt_lower or "+" in vt_lower
    )
    if identity_boost or geometry_lock or hard_face_edit:
        identity_open = (
            f"CRITICAL FACE SCALE + IDENTITY LOCK: {identity_open} "
            "The face bounding box must stay the same pixel size as the reference. "
            "Do not redesign the face."
        )
        if hard_face_edit:
            # Extra identity language for pose / expression / combined edits.
            identity_open = (
                f"{identity_open} "
                "POSE/EXPRESSION SAFETY: keep the exact same person — same iris color, "
                "same eyelid shape, same nose bridge, same lip contour, same cheekbones. "
                "Apply only the attributes named in the request to THIS face; do not "
                "invent a pose, expression, or lighting change that was not requested."
            )
    else:
        # Still prepend a concise identity reminder on every prompt.
        identity_open = (
            "same person, exact same face identity, preserve facial features, "
            f"consistent eyes nose mouth. {identity_open}"
        )

    has_required_accessory = False
    if is_pose_expression_combo(vt):
        # Retry cloning changes ``intensity`` but intentionally retains the
        # validator's description/detail. Lead with current per-component tiers
        # so stale magnitude words in that detail cannot contradict a retry.
        pose_key = _component_intensity_key(vt, intensity, "pose")
        expr_key = _component_intensity_key(vt, intensity, "expression")
        pose_directive = {
            # 2026-09-08 pe: milder yaw for ada 0.65–0.72; expression carries edit>=0.08.
            "light": (
                "a subtle but observable 6–9 degree head turn in the requested "
                "direction, with only mild cheek asymmetry"
            ),
            "far": (
                "a clear 10–14 degree three-quarter head-pose change with both "
                "eyes still recognizable"
            ),
        }.get(
            pose_key,
            "a clear 7–10 degree three-quarter head-pose change",
        )
        # Compact-prompt expression light passed inside the identity band, while
        # medium/far cleared their edit gates but synthesized teeth and recast
        # facial geometry. Keep those tiers obvious without opening/redrawing
        # the mouth, which preserves the seed's strongest identity landmarks.
        expression_directive = {
            "light": (
                "a small but unmistakable closed-mouth smile with both mouth "
                "corners raised, cheeks engaged, and a visible change in the eyes"
            ),
            "far": (
                "a soft closed-mouth milder smile with slightly raised mouth "
                "corners and a hint of smiling eyes, while preserving the seed lip "
                "contour and facial geometry; do not open the mouth, laugh, or invent teeth"
            ),
        }.get(
            expr_key,
            "a soft closed-mouth warm smile with slightly raised mouth corners, modest "
            "cheek lift, and smiling eyes while preserving the seed lip contour "
            "and facial geometry; do not expose or invent teeth",
        )
        validator_spec = _soften_pose_expression_edit_spec(
            edit_spec,
            intensity,
            short_fallback=(
                "the validator-requested head-pose direction and facial expression"
            ),
        )
        # Retry clones update ``req.intensity`` but retain the original tier
        # labels/details. Replace that stock validator prose with the current
        # generation directives so retries never contain two magnitudes.
        validator_spec = re.sub(
            r"((?:pose|expression)_edit)\s*\(\s*(?:light|medium|far)\s*\)",
            r"\1",
            validator_spec,
            flags=re.IGNORECASE,
        )
        validator_spec = re.sub(
            r"(?:>?\s*±?\s*(?:15|30|45)°\s*rotation\s*\([^)]*\)|"
            r"\s*(?:(?:8[–-]12|10[–-]14|12[–-]18|14[–-]20|16[–-]22|18[–-]24|30[–-]35)°\s*(?:clear )?three-quarter head turn|"
            r"(?:18[–-]24|20[–-]28|24[–-]32|28[–-]36|45[–-]50)°\s*(?:three-quarter|clear near-profile) head turn"
            r"(?: with both eyes (?:clearly visible|still recognizable))?))",
            f" {pose_directive}",
            validator_spec,
            flags=re.IGNORECASE,
        )
        validator_spec = re.sub(
            r"(?:Neutral to slight smile, minor brow movement, relaxed to attentive|"
            r"Neutral to smile, serious, or mildly surprised expression|"
            r"Laughing, surprised, concerned, or other pronounced expression)",
            expression_directive,
            validator_spec,
            flags=re.IGNORECASE,
        )
        validator_spec = re.sub(r"\s{2,}", " ", validator_spec).strip()
        if pose_key == "light":
            # The first compact-prompt light+far sample cleared the pose gate by
            # 7.7x but fell below the identity band. Keep the light turn visible
            # without driving the face toward a three-quarter view.
            validator_spec = re.sub(
                r"Change head pose\s*\(\s*yaw/pitch/roll\s*\)\s*"
                r"while keeping identity",
                "Change head pose with a shallow yaw turn while keeping identity",
                validator_spec,
                flags=re.IGNORECASE,
            )
        mag, both = _combo_magnitude(intensity)
        if pose_key == "far":
            pose_finish = (
                "A far pose must be a clear 12–16 degree three-quarter turn with "
                "both eyes still recognizable. "
            )
        elif pose_key == "light":
            pose_finish = (
                "For the light pose, keep the head turn subtle at about 8–10 "
                "degrees; do not substitute eye gaze, a roll-only tilt, or a "
                "frontal head. "
            )
        else:
            pose_finish = (
                "For the medium pose, use a clear 8–12 degree three-quarter turn; "
                "keep both eyes recognizable. "
            )
        edit_line = (
            f"Dual edit ({intensity}), {mag}: change the FACIAL EXPRESSION and the "
            f"HEAD POSE together. Current expression tier requires {expression_directive}; "
            f"current pose tier requires {pose_directive}. The validator "
            f"detail controls direction and content: {validator_spec}. {both}. "
            "The expression must differ visibly from the seed; a neutral or "
            "seed-matching mouth and eyes fails this dual edit. "
            "Keep the same person: same bone structure, same iris colour, same nose "
            "bridge, same lip contour. Re-pose and re-express the same face — do not "
            f"redraw it into a different face. {pose_finish}"
            "Keep the requested expression natural and closed-mouth. "
            "Photorealistic."
        )
    elif is_lighting_expression_combo(vt):
        # 2026-09-01: LE IdentityBlock ~0.45-0.58 on pulid_flux2. Prompt is
        # the only magnitude control. Far open-mouth / laughing redraws the
        # face; use a clear closed-mouth milder smile on combos only.
        expr_key = _component_intensity_key(vt, intensity, "expression")
        expression_directive = _combo_expression_directive(expr_key)
        soft_spec = _sanitize_edit_spec(edit_spec)
        soft_spec = _rewrite_combo_expression_wording(soft_spec, expr_key)
        if len(soft_spec) < 8:
            soft_spec = expression_directive
        expression_visibility = {
            "light": (
                "The expression change must be subtle but visible in the mouth "
                "and eyes; keep the mouth closed."
            ),
            "far": (
                "The expression must be a soft closed-mouth milder smile, visible "
                "in the mouth corners and eyes; do not open the mouth or invent teeth."
            ),
        }.get(
            expr_key,
            "The expression change must be a visible closed-mouth smile in both "
            "the mouth and eyes; teeth hidden.",
        )
        mag, both = _combo_magnitude(intensity)
        edit_line = (
            f"Combined edit ({intensity}), {mag}: change the LIGHTING and the "
            f"FACIAL EXPRESSION together. LIGHTING MUST BE UNMISTAKABLE "
            "(aim AdaFace ~0.60–0.78 on first pass): shift the KEY LIGHT clearly "
            "to one side with a softer FILL on the other so one cheek is brighter "
            "and the opposite cheek/jaw carries a visible shadow; also shift colour "
            "temperature (warmer or cooler) — do not leave flat frontal lighting. "
            "EXPRESSION STAYS MILD for identity. Current expression tier requires "
            f"{expression_directive}. {soft_spec}. {both}. "
            f"{expression_visibility} "
            "Keep the same person — same eyes, nose and mouth structure. Keep the "
            "seed's existing head pose and face scale exactly; do not turn the head. "
            "Keep the mouth closed; do not laugh or invent teeth. "
            "Render the requested expression faithfully and photorealistically."
        )
    elif is_lighting_pose_combo(vt):
        soft_spec = _soften_pose_expression_edit_spec(
            edit_spec,
            intensity,
            short_fallback="clear identity-safe head turn",
        )
        pose_key = _component_intensity_key(vt, intensity, "pose")
        requested_raw_intensity = (
            getattr(req, "intensity", None)
            or (req.get("intensity") if isinstance(req, dict) else None)
            or intensity
        )
        requested_pose_key = _component_intensity_key(
            vt, requested_raw_intensity, "pose"
        )
        if pose_key != requested_pose_key:
            # A Klein-only first-pass prompt promotion may intentionally ask
            # for one stronger pose tier while QA/metadata retain the validator
            # request. Remove only the stale tier/magnitude words; keep its
            # requested yaw/pitch/roll direction and all lighting detail.
            soft_spec = re.sub(
                rf"(pose_edit)\s*\(\s*{re.escape(requested_pose_key)}\s*\)",
                r"\1",
                soft_spec,
                flags=re.IGNORECASE,
            )
            soft_spec = re.sub(
                r">?\s*±?\s*15°\s*rotation\s*"
                r"\(\s*slight head tilt or turn\s*\)",
                " a head turn in the requested direction",
                soft_spec,
                flags=re.IGNORECASE,
            )
        # 2026-10-11 lptier: LP pose was not tier-calibrated. The shared soften
        # helper rewrote the validator's ">±45°" far detail to "8–12°" and the
        # "±30°" medium detail to "6–10°", so light/medium/far all asked for
        # ~10–16° (far was even milder than medium). Board-matched LP grades
        # since 18:57 Oct 10: far/medium-pose LP -0.2 on 5 of 6 matches. Keep the
        # PE path untouched; only LP gets tier-scaled pose wording. Identity is
        # still protected by ADAFACE_ABSOLUTE_MIN and the far->medium retry demote.
        if pose_key in ("far", "medium"):
            _lp_pose_deg = "30–40" if pose_key == "far" else "20–25"
            soft_spec = re.sub(
                r"8–12° three-quarter head turn with both eyes clearly visible",
                f"{_lp_pose_deg}° three-quarter head turn with both eyes clearly visible",
                soft_spec,
                flags=re.IGNORECASE,
            )
            soft_spec = re.sub(
                r"6–10° three-quarter head turn",
                "20–25° three-quarter head turn",
                soft_spec,
                flags=re.IGNORECASE,
            )
        if pose_key == "far":
            pose_finish = (
                "For the requested far pose, turn the HEAD itself by a clear "
                "30–40 degree three-quarter turn: the far cheek and ear recede, "
                "the nose clearly crosses toward the far cheek line, and both eyes "
                "stay visible and recognizable. Do not stay frontal and do not "
                "substitute eye gaze or a roll-only tilt."
            )
        elif pose_key == "light":
            # Soften further for ada >= 0.65 while keeping a visible yaw turn.
            soft_spec = re.sub(
                r">?\s*±?\s*15°\s*rotation\s*"
                r"\(\s*slight head tilt or turn\s*\)",
                "a visible 12–14 degree shallow head turn in the requested direction",
                soft_spec,
                flags=re.IGNORECASE,
            )
            pose_finish = (
                "For the requested light pose, turn the HEAD itself by 12–14 degrees "
                "toward a shallow three-quarter view in the requested direction. Show "
                "the turn through asymmetric cheek and ear visibility; do not substitute "
                "eye gaze, a roll-only tilt, or a frontal head."
            )
        else:
            # 2026-10-04: medium was 8–12°, milder than light (12–14°); all 3 matched
            # validator grades were -0.2. 14–18° stays inside the combo medium band.
            pose_finish = (
                "For the requested medium pose, turn the HEAD itself by a clear "
                "20–25 degree three-quarter turn. The head angle must clearly differ from the seed; "
                "do not substitute eye gaze or leave the head frontal."
            )
        mag, both = _combo_magnitude(intensity)
        # 2026-10-11 lpfarlight: LP lighting wording was the same medium-style
        # "softer FILL" block at every tier. Every board-matched LP with a FAR
        # lighting tier scored -0.2 (22:19 Oct 10 ada 0.6825, 03:10 Oct 11 ada
        # 0.7123) while light/medium lighting LPs scored 1.0 after lptier.
        # Far tier now asks for the validator's own far wording (strong shadows,
        # dramatic contrast, unusual colour cast). Uses the CURRENT generation
        # tier, so the identity-recovery demote (far->medium) gets the old text.
        _lp_light_key = _component_intensity_key(vt, intensity, "lighting")
        if _lp_light_key == "far":
            _lp_light_line = (
                "LIGHTING MUST BE DRAMATIC (far tier; aim AdaFace ~0.60–0.78): a hard "
                "KEY LIGHT from one side with almost no fill, so the opposite half of "
                "the face and jaw falls into strong, deep shadow with a crisp light/"
                "shadow edge along the nose; strong high contrast; and an obvious "
                "unusual colour cast on the face (warm amber/orange or cool blue/teal) "
                "— never flat, soft, or merely brighter lighting. Shadows and colour "
                "only; do not alter face structure. "
            )
        else:
            _lp_light_line = (
                "LIGHTING MUST BE UNMISTAKABLE (aim AdaFace ~0.60–0.78): "
                "shift the KEY LIGHT clearly to one side with a softer FILL on the other "
                "so one cheek is brighter and the opposite cheek/jaw carries a visible "
                "shadow; also shift colour temperature (warmer or cooler) — do not leave "
                "flat frontal lighting. "
            )
        edit_line = (
            f"Combined edit ({intensity}), {mag}: change the LIGHTING and the HEAD "
            "POSE together. "
            f"{_lp_light_line}"
            "COLLATERAL LOCK: keep the exact same backdrop "
            "scene, layout, objects, framing, garment identity/base colour/material, "
            "and hairstyle; do not repaint the backdrop or clothing. "
            f"{pose_finish} {soft_spec}. {both}. "
            "Keep the same person — consistent eyes, nose and mouth. Keep the original "
            "expression and mouth exactly; do not add a smile."
        )
    elif "+" in vt:
        components = [c.strip() for c in vt.split("+") if c.strip()]
        listed = ", ".join(components) if components else vt
        edit_line = (
            f"VERY SUBTLE combined edit only ({intensity}): {listed}. {edit_spec}. "
            "Tiny changes only for the listed components. "
            "Preserve facial features — consistent eyes nose mouth. Do not redesign the face."
        )
    else:
        key = vt.strip().lower()
        if key in ("background_edit", "background_in", "background_out"):
            from MIID.miner.request_parse import parse_variation_request
            # Reuse the challenge-keyed parse from generate_single_variation.
            # Reparsing without that key can choose a different religious
            # subtype, producing mutually contradictory accessory locks.
            parsed = parsed_request or parse_variation_request(req, subject_gender)
            env = (
                "indoor" if key == "background_in"
                else "outdoor" if key == "background_out"
                else parsed.get("env")
            )
            acc = _exact_accessory_prompt(parsed)
            has_required_accessory = bool(acc)
            if acc:
                # Validator background detail appends the accessory after this
                # delimiter. Keep its scene instruction, but remove the generic
                # accessory list so only the exact parsed geometry below reaches
                # the distilled model (which does not reliably obey negation).
                scene_only = re.split(
                    r"\.?\s*Additionally,\s*include\s*:\s*",
                    str(parsed.get("detail") or ""),
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0].strip(" .")
                if scene_only:
                    edit_spec = scene_only
                accessory_note = ""
            if not (description or detail):
                if key in ("background_in", "background_out"):
                    env = "indoor" if key == "background_in" else "outdoor"
                    edit_spec = random.choice(
                        _BACKGROUND_FALLBACK_SCENES[
                            _intensity_key_local(intensity)
                        ][env]
                    )
                else:
                    env, edit_spec = _background_fallback_scene(intensity)
            env_line = ""
            if env == "indoor":
                env_line = (
                    "Background MUST be fully INDOORS (interior architecture, walls, indoor lighting). "
                    "No sky, no street, no outdoor landscape."
                )
            elif env == "outdoor":
                env_line = (
                    "Background MUST be OUTDOORS (open air, exterior scene). "
                    "Do not place the subject in an indoor room."
                )
            acc_line = ""
            if acc:
                acc_line = (
                    f"REQUIRED ACCESSORY — must be clearly visible in the photo: {acc}. "
                    "Do not omit it. Hair/head may change only as needed to wear this accessory."
                )
                immutable_person = (
                    "Do not change face shape, skin tone or texture, apparent age, expression, "
                    "or pose. Hair/clothing may change only where needed to wear the requested "
                    "accessory."
                )
            else:
                immutable_person = (
                    "Do not change face shape, skin tone or texture, apparent age, expression, "
                    "pose, hair, or clothing."
                )
            background_key = _intensity_key_local(intensity)
            if key == "background_in":
                # 2026-09-05 bgin / 2026-09-06 midband: ALL tiers get a concrete
                # different ROOM/BUILDING so first-pass AdaFace lands ~0.65–0.72.
                dest = _bg_destination(
                    _BACKGROUND_FALLBACK_SCENES[background_key]["indoor"]
                )
                edit_spec = (
                    f"FULL INDOOR SCENE REPLACE to {dest}. Opaque walls, ceiling lights, "
                    "furnishings, and deep room perspective must dominate; seed room layout "
                    "and wall colour must be unrecognizable. No blank studio, window-dominated "
                    "bokeh, glass door, sky, street, or outdoor view."
                )
            elif key == "background_out":
                # 2026-09-06 midband: BG_out first-pass was landing ada ~0.80–0.86
                # (BgTooSimilarSkip). Force concrete outdoor dest like BG_in.
                dest = _bg_destination(
                    _BACKGROUND_FALLBACK_SCENES[background_key]["outdoor"]
                )
                edit_spec = (
                    f"FULL OUTDOOR SCENE REPLACE to {dest}. New sky/horizon, architecture, "
                    "ground plane, foliage or street furniture, and deep perspective must "
                    "dominate; seed outdoor backdrop must be unrecognizable at a glance. "
                    "Still fully OUTDOORS (open air); no indoor room."
                )
            elif key == "background_edit":
                # reward 20260907: BG_edit val>0 path — clear scene delta like tops
                # (id~0.85–0.90 with val>0). Concrete dest + unmistakable place change;
                # identity held via paste/prompt, not by near-copying the seed backdrop.
                dest_env = "indoor" if env == "indoor" else "outdoor"
                if dest_env not in ("indoor", "outdoor"):
                    dest_env = "outdoor"
                dest = _bg_destination(
                    _BACKGROUND_FALLBACK_SCENES[background_key][dest_env]
                )
                if dest_env == "indoor":
                    edit_spec = (
                        f"FULL INDOOR SCENE REPLACE to {dest}. Opaque walls, ceiling lights, "
                        "furnishings, floor materials, and deep room perspective MUST dominate; "
                        "seed interior must be unrecognizable at a glance. Location change must "
                        "be independently obvious from any accessory (grader val>0). No glass "
                        "door, sky, street, or outdoor view."
                    )
                else:
                    edit_spec = (
                        f"FULL OUTDOOR/SCENE REPLACE to {dest}. New sky/horizon, architecture, "
                        "ground plane, depth, layout, and ambience MUST dominate; seed backdrop "
                        "must be unrecognizable at a glance. Match indoor/outdoor category. "
                        "Place change independently obvious from any accessory (grader val>0)."
                    )
            light_destination = {
                "indoor": "a clearly different furnished indoor room",
                "outdoor": "a clearly different outdoor street, park, or exterior location",
            }.get(env, "a clearly different room or outdoor location")
            # 2026-09-05 evening: first-pass aim mid-band ~0.65–0.72 with STRONGER
            # CLEAR scene change (not DRAMATIC). Prior first-pass often landed ~0.84
            # → BgTooSimilarSkip. TOO_SIMILAR / ada>~0.78 escalates MORE via edit_boost;
            # never submit near-copy above 0.78 or below 0.60. Identity fail demotes.
            background_change = {
                "light": (
                    f"STABLE mid-band (~0.65–0.75) SCENE REPLACE: MOVE the person into "
                    f"{light_destination}. New walls/sky, furniture or landscape, layout, "
                    "and depth must dominate so the seed place is gone at a glance; "
                    "never tint-only, blur-only, or a near-copy. Same face only."
                ),
                "medium": (
                    "STABLE mid-band (~0.65–0.75) SCENE REPLACE to another real "
                    "setting in the requested indoor/outdoor category — new architecture, "
                    "objects, decor, lighting ambience, and deep perspective so AdaFace lands "
                    "near ~0.65–0.72 with an unmistakable place change. Same face only."
                ),
                "far": (
                    "STABLE CLEAR SCENE REPLACE toward mid-band identity ~0.65–0.75: entirely "
                    "new location with distinct composition, architecture, objects and depth — "
                    "seed backdrop must be gone at a glance. Keep the same face/identity; "
                    "do not redraw facial geometry."
                ),
            }.get(background_key, "STABLE mid-band (~0.65–0.75) SCENE REPLACE to a clearly different location.")
            edit_line = (
                f"Change the background/environment behind the subject to a new scene "
                f"({intensity}): {edit_spec}. {background_change} {env_line} "
                "Choose exactly one coherent, photorealistic location; do not blend "
                "objects, climate, or architecture from multiple example scenes. "
                f"{acc_line} "
                f"Keep the same {person} face identity — same eyes nose mouth. "
                "Do not enlarge, widen, zoom, stretch, or rescale the face. "
                "Never use a cutout, pasted subject, collage, halo, or flat face plate. "
                f"{immutable_person} The accessory and new background are the required "
                "edit; keep the inner face recognizable."
            )
        elif key == "lighting_edit":
            edit_line = (
                f"Change lighting and shadows only ({intensity}): {edit_spec}. "
                "LIGHTING MUST BE UNMISTAKABLE (aim AdaFace ~0.60–0.78): shift KEY "
                "LIGHT to one side with softer FILL, visible cheek/jaw shadow, and a "
                "clear warmer/cooler colour-temperature change — never leave flat "
                "frontal lighting. Do not change face structure or expression beyond "
                "light falloff; keep identity."
            )
        elif key == "expression_edit":
            inten = str(intensity).split("+")[0].strip().lower()
            if inten == "far":
                expr_amt = (
                    "PRONOUNCED laughing, surprised, or concerned expression, immediately "
                    "obvious in the mouth, eyes, and brows; never reduce a far expression "
                    "to a small closed-mouth smile. Still the same person."
                )
            # 2026-10-26: validator graded light/medium expression -0.4
            # "Misleading" or 0 whenever identity was >= 0.81 (11 of 23); the
            # archived outputs had edit scores 0.11-0.29 (near-copies).
            elif inten == "light":
                expr_amt = (
                    "a small but clearly visible change of expression: a gentle "
                    "closed-mouth smile with lifted cheeks and softened eyes, or "
                    "slightly raised brows with an attentive look; the new mood "
                    "must be noticeable at a glance, never a near-copy."
                )
            else:
                expr_amt = (
                    "a clearly visible change of expression: an open smile showing "
                    "the upper teeth with lifted cheeks, a mildly surprised look with "
                    "raised brows and parted lips, or a serious frown with lowered "
                    "brows and firm lips; the whole face must read as a different "
                    "mood at a glance, never a near-copy."
                )
            edit_line = (
                f"Change facial expression only ({intensity}): {edit_spec}. {expr_amt} "
                "Do not redesign bone structure, eyes, nose shape, or identity. "
                "Preserve facial features — same person, different expression."
            )
        elif key == "pose_edit":
            inten = str(intensity).split("+")[0].strip().lower()
            if inten == "far":
                pose_amt = (
                    "CLEAR head turn / yaw change (about 25–40 degrees). Face must not stay frontal."
                )
            elif inten == "light":
                pose_amt = "small but visible head turn / tilt (about 10–15 degrees)."
            else:
                pose_amt = "noticeable head turn / yaw (about 15–25 degrees)."
            edit_line = (
                f"Change head pose only ({intensity}): {edit_spec}. {pose_amt} "
                "Do not change facial identity or expression beyond pose. "
                "Preserve facial features — same person, different head angle."
            )
        elif key == "screen_replay":
            edit_line = (
                f"Show this person as a photo on a digital screen ({intensity}): {edit_spec}. "
                "Add only screen cues (slight glare, moire, bezel). Do not change the face."
            )
        else:
            edit_line = (
                f"VERY SUBTLE edit only ({intensity}): apply only {vt}: {edit_spec}. "
                "Do not redesign the face."
            )

    if has_required_accessory:
        freezes = (
            "EXACT ACCESSORY LOCK: render only the single requested accessory geometry "
            "named above; do not substitute another category or add a second head item. "
            "Keep all unrelated accessories and gender presentation unchanged. "
            "Do not invent makeup, text, watermarks, or collage. "
            "Do not distort, stretch, or widen the face. Apply ONLY the requested edit."
        )
    else:
        freezes = (
            "HARD NEGATIVES: do not invent/remove hats, caps, headphones, glasses, earrings, "
            "necklaces, scarves, hijab, or any head covering unless the request EXPLICITLY asks. "
            "Keep existing accessories and gender presentation unchanged. "
            "Do not invent makeup, text, watermarks, or collage. "
            "Do not distort, stretch, or widen the face. Apply ONLY the requested edit."
        )
    freezes = f"{_freeze_clause(vt, edit_spec)} {freezes}"
    if accessory_note:
        freezes = f"{accessory_note} {freezes}"

    # _intensity_guidance existed but was never called, so light/medium/far reached
    # the model as almost identical prompts — and effective_strength, the only other
    # magnitude signal, is discarded by the distilled backend. Without this line the
    # three intensities are indistinguishable to the model, which is exactly what an
    # "intensity mismatch" grade describes.
    intensity_line = (
        "Both requested components must remain clearly visible, within the "
        "identity-safe bounds above"
        if "+" in vt_lower
        else _intensity_guidance(intensity, vt)
    )

    if is_pose_expression_combo(vt_lower):
        # Flux2 Klein truncates beyond 512 text tokens. The generic combined
        # prompt reached ~696 tokens, so its repeated identity/freeze prose
        # competed with the expression instruction. Keep PE expression-first
        # and single-pass, with one compact identity/freeze block.
        return (
            "EDIT THIS SAME EXACT REFERENCE PERSON; never create a new face. "
            f"{edit_line} {intensity_line}. "
            f"IDENTITY LOCK: keep the same {person}, apparent age, skin tone and "
            "texture, iris colour, eyelid shape, nose, jawline, lip thickness, "
            f"hairline, and facial proportions. {gender_lock}. "
            "Freeze the background, lighting, camera, crop, face scale, clothing, "
            "hair style, and accessories. No makeup, beautification, age change, "
            "text, collage, stretching, or distortion. Photorealistic."
        )
    if "+" in vt_lower:
        # Combined edits were the only types stuck at edit_applied ~0.00x, and a
        # dump of the generated prompt showed why: ~2600 characters opening with
        # "Apply only a minimal requested edit", the actual request buried mid-
        # document, the geometry clause stated twice, and (via identity_close) a
        # second full identity block at the end. Text encoders weight early
        # tokens and truncate long prompts, so the model obeyed the first 300
        # characters — which said to change nothing. Lead with the edit, state
        # identity once, and drop the duplicate closing block. Single types keep
        # the identity-first order that measures well for them.
        return (
            "EDIT THIS SAME EXACT REFERENCE PERSON; never create a new face. "
            f"{edit_line} {intensity_line}. {identity_open} {freezes}"
        )
    if is_pure_background(vt_lower):
        # Distilled FLUX.2 follows early prompt tokens; lead with the scene swap
        # rather than burying it behind the long identity boilerplate.
        # 2026-09-04 afternoon: CLEAR scene change without DRAMATIC identity kill.
        # Morning FULL REPLACE / DRAMATIC wording collapsed AdaFace (~0.15–0.25).
        background_lead = {
            "background_in": (
                "STABLE INDOOR MID-BAND (~0.65–0.75) SCENE REPLACE — keep the same face "
                "(target AdaFace ~0.65–0.75), MOVE the person into a DIFFERENT ROOM/BUILDING: "
                "new architecture, wall colour, furniture layout, and depth so the seed "
                "interior is gone at a glance (not a slight nudge). "
            ),
            "background_out": (
                "STABLE OUTDOOR MID-BAND (~0.65–0.75) SCENE REPLACE — keep the same face "
                "(target AdaFace ~0.65–0.75), MOVE the person into a DIFFERENT outdoor place: "
                "new sky/horizon, architecture, ground plane, and depth so the seed outdoor "
                "backdrop is gone at a glance (not a slight nudge). "
            ),
            "background_edit": (
                "MEDIUM CLEAR SCENE REPLACE (BG_edit mid-band 0.65–0.74) — keep the SAME face "
                "(target AdaFace ~0.65–0.74; never <0.60, never HighAda 0.84–0.90 empty), "
                "MOVE the person into a CLEARLY DIFFERENT place matching indoor/outdoor: "
                "new vanishing lines, wall/sky color, furniture or trees, floor/ground "
                "texture, and depth so the seed backdrop is gone at a glance — medium "
                "strength (not nuclear DRAMATIC, never tint/blur near-copy). "
                "Scene structure delta MUST be unmistakable to a validator grader. "
            ),
        }.get(
            vt_lower.strip(),
            "STABLE MID-BAND (~0.65–0.75) SCENE REPLACE — keep the same face "
            "(target AdaFace ~0.65–0.75), MOVE the person into a visibly different "
            "location with new depth and architecture. ",
        )
        return (
            f"{background_lead}{edit_line} {intensity_line}. {identity_open} {freezes}"
        )
    return (
        f"{identity_open} {edit_line} {intensity_line}. {freezes} {identity_close}"
    )

# =============================================================================
# Generators — each imports from the corresponding model module.
# =============================================================================

# FLUX.2 Klein floors condition images to vae_scale_factor * 2 (== 32).
_FLUX2_SIZE_MULTIPLE = 32


def prepare_seed_for_model(
    seed: Image.Image,
    *,
    max_area: int = 1024 * 1024,
    multiple: int = _FLUX2_SIZE_MULTIPLE,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Prepare seed for FLUX/PuLID with ZERO stretch (letterbox, never fx≠fy).

    Returns ``(prepared_image, meta)`` where meta enables invertible restore:
      - uniform scale down if area > max_area (same fx=fy)
      - letterbox pad to next multiple of ``multiple`` (no crop of the face)

    Callers must NOT pass mismatched width/height into the pipe — omit them so
    output latents match the prepared condition size.
    """
    from PIL import ImageOps

    img = seed.convert("RGB")
    img = ImageOps.exif_transpose(img)
    orig_w, orig_h = img.size

    scale = 1.0
    w, h = orig_w, orig_h
    if w * h > max_area:
        scale = (max_area / float(w * h)) ** 0.5
        w = max(1, int(round(orig_w * scale)))
        h = max(1, int(round(orig_h * scale)))
        img = img.resize((w, h), Image.Resampling.LANCZOS)

    # Letterbox UP to multiple (pad), never stretch or crop the subject.
    pw = max(multiple, ((w + multiple - 1) // multiple) * multiple)
    ph = max(multiple, ((h + multiple - 1) // multiple) * multiple)
    pad_left = (pw - w) // 2
    pad_top = (ph - h) // 2
    if (pw, ph) != (w, h):
        canvas = Image.new("RGB", (pw, ph), (0, 0, 0))
        canvas.paste(img, (pad_left, pad_top))
        prepared = canvas
    else:
        prepared = img
        pad_left = pad_top = 0

    meta = {
        "orig_wh": (orig_w, orig_h),
        "content_wh": (w, h),
        "prepared_wh": prepared.size,
        "pad_left": int(pad_left),
        "pad_top": int(pad_top),
        "scale": float(scale),
    }
    return prepared, meta


def restore_output_from_model(
    output: Image.Image,
    meta: Dict[str, Any],
) -> Image.Image:
    """Inverse of ``prepare_seed_for_model`` — unpad then uniform scale to orig_wh.

    Never uses anamorphic resize (fx≠fy). Result size is always ``meta['orig_wh']``.
    """
    out = output.convert("RGB")
    orig_w, orig_h = meta["orig_wh"]
    content_w, content_h = meta["content_wh"]
    pad_left = int(meta["pad_left"])
    pad_top = int(meta["pad_top"])
    prep_w, prep_h = meta["prepared_wh"]

    # If model returned a different canvas, map with uniform cover into prepared
    # size first (still no stretch of content aspect).
    if out.size != (prep_w, prep_h):
        ow, oh = out.size
        if ow <= 0 or oh <= 0:
            raise ValueError(f"Invalid model output size {out.size}")
        # Contain into prepared canvas then letterbox — preserves aspect.
        scale = min(prep_w / ow, prep_h / oh)
        nw = max(1, int(round(ow * scale)))
        nh = max(1, int(round(oh * scale)))
        resized = out.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (prep_w, prep_h), (0, 0, 0))
        canvas.paste(resized, ((prep_w - nw) // 2, (prep_h - nh) // 2))
        out = canvas

    # Unpad to content region.
    content = out.crop(
        (pad_left, pad_top, pad_left + content_w, pad_top + content_h)
    )
    if content.size != (orig_w, orig_h):
        # Uniform scale back (same fx=fy) — content aspect equals orig aspect.
        content = content.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
    if content.size != (orig_w, orig_h):
        raise RuntimeError(
            f"Restore failed: got {content.size}, expected {(orig_w, orig_h)}"
        )
    return content


def match_output_to_seed_size(
    output: Image.Image,
    seed: Image.Image,
) -> Image.Image:
    """Fallback restore when meta is unavailable — uniform contain+pad, never stretch."""
    out = output.convert("RGB")
    tw, th = seed.size
    w, h = out.size
    if (w, h) == (tw, th):
        return out
    if w <= 0 or h <= 0 or tw <= 0 or th <= 0:
        raise ValueError(f"Invalid sizes seed={seed.size} out={output.size}")
    # Contain (fit inside) + letterbox pad — never cover-crop which can change
    # perceived face size relative to frame.
    scale = min(tw / w, th / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = out.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (0, 0, 0))
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _generate_and_restore(
    generate_fn,
    pipe: Any,
    base_image: Image.Image,
    prompt: str,
    intensity: str,
    *,
    var_type: str = "",
    guidance_scale: Optional[float] = None,
    strength_scale: float = 1.0,
    use_strength: bool = False,
    eff: Optional[float] = None,
    id_weight: Optional[float] = None,
) -> Image.Image:
    """Run model on letterboxed seed; invertible restore to exact seed WxH."""
    prepared, meta = prepare_seed_for_model(base_image)
    if prepared.size != base_image.size:
        logger.info(
            "Seed letterboxed for model (no stretch): seed_wh=%s -> model_wh=%s "
            "pad=(%s,%s) scale=%.4f",
            base_image.size,
            prepared.size,
            meta["pad_left"],
            meta["pad_top"],
            meta["scale"],
        )
    # Do NOT pass width/height — pipe must derive from prepared condition image.
    kw: Dict[str, Any] = dict(
        intensity=intensity,
        num_steps=NUM_INFERENCE_STEPS,
    )
    if use_strength:
        kw["guidance_scale"] = (
            guidance_scale if guidance_scale is not None else GUIDANCE_SCALE
        )
        kw["strength"] = float(eff if eff is not None else 0.3)
    else:
        kw["guidance_scale"] = _guidance_from_strength(
            float(eff if eff is not None else 0.3), guidance_scale, var_type,
        )
    if id_weight is not None:
        kw["id_weight"] = float(id_weight)
    out = generate_fn(pipe, prepared, prompt, **kw)
    restored = restore_output_from_model(out, meta)
    if restored.size != base_image.size:
        raise RuntimeError(
            f"Output size mismatch after restore: out={restored.size} "
            f"seed={base_image.size}"
        )
    return restored


def _guidance_from_strength(
    eff: float, guidance_scale: Optional[float], var_type: str = "",
) -> float:
    """Map absolute effective_strength onto CFG guidance for Klein/PuLID backends.

    These pipelines accept NO denoise-strength argument, so guidance is the only
    numeric dial they expose — and it is not a strength dial. Values are kept in
    the ~2-4 band the samplers work in rather than scaled toward zero.

    IMPORTANT: on the FLUX.2 Klein backend this function has NO effect. Klein is
    step-wise distilled and diffusers discards guidance_scale outright ("Guidance
    scale N is ignored for step-wise distilled models"). Edit strength there comes
    from the prompt and the step count, nothing else. The clamp is kept because it
    does matter on a non-distilled backend such as FLUX.1-Kontext, but do not
    reach for it to explain or change Klein's behaviour.
    """
    base_gs = guidance_scale if guidance_scale is not None else GUIDANCE_SCALE
    raw = base_gs * (float(eff) / float(_STRENGTH_GUIDANCE_REF))
    # Background keeps a lower band than the combined edits. Inert on Klein (see
    # above); retained for non-distilled backends.
    if is_pure_background(var_type):
        return float(min(max(raw, GUIDANCE_MIN_BG), GUIDANCE_MAX_BG))
    return float(min(max(raw, GUIDANCE_MIN), GUIDANCE_MAX))


def _generate_with_flux_klein(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
    var_type: str = "",
    guidance_scale: Optional[float] = None,
    strength_scale: float = 1.0,
    combo_component: bool = False,
) -> Image.Image:
    from .models.flux_klein_model import generate
    eff = effective_strength(
        intensity, var_type, combo_component=combo_component,
    ) * float(strength_scale)
    return _generate_and_restore(
        generate, pipe, base_image, prompt, intensity,
        var_type=var_type, guidance_scale=guidance_scale,
        strength_scale=strength_scale, eff=eff,
    )


def _generate_with_pulid(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
    var_type: str = "",
    guidance_scale: Optional[float] = None,
    strength_scale: float = 1.0,
    combo_component: bool = False,
) -> Image.Image:
    from .models.pulid_model import generate
    eff = effective_strength(
        intensity, var_type, combo_component=combo_component,
    ) * float(strength_scale)
    # Combined edits get a higher FaceID weight.
    id_w = resolve_id_weight(var_type if not combo_component else f"{var_type}+combo")
    return _generate_and_restore(
        generate, pipe, base_image, prompt, intensity,
        var_type=var_type, guidance_scale=guidance_scale,
        strength_scale=strength_scale, eff=eff, id_weight=id_w,
    )


def _generate_with_pulid_flux2(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
    var_type: str = "",
    guidance_scale: Optional[float] = None,
    strength_scale: float = 1.0,
    combo_component: bool = False,
) -> Image.Image:
    from .models.pulid_flux2_model import generate
    eff = effective_strength(
        intensity, var_type, combo_component=combo_component,
    ) * float(strength_scale)
    # Klein has no true FaceID adapter; still pass combo-boosted id_weight for
    # API compatibility + logging; soft strength/prompts do the real work.
    id_w = resolve_id_weight(var_type if not combo_component else f"{var_type}+combo")
    return _generate_and_restore(
        generate, pipe, base_image, prompt, intensity,
        var_type=var_type, guidance_scale=guidance_scale,
        strength_scale=strength_scale, eff=eff, id_weight=id_w,
    )


def _generate_with_flux_kontext(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
    var_type: str = "",
    guidance_scale: Optional[float] = None,
    strength_scale: float = 1.0,
    combo_component: bool = False,
) -> Image.Image:
    from .models.flux_kontext_model import generate
    eff = effective_strength(
        intensity, var_type, combo_component=combo_component,
    ) * float(strength_scale)
    return _generate_and_restore(
        generate, pipe, base_image, prompt, intensity,
        var_type=var_type, guidance_scale=guidance_scale,
        strength_scale=strength_scale, use_strength=True, eff=eff,
    )


def _generate_with_qwen(
    pipe: Any, base_image: Image.Image, prompt: str, intensity: str,
    var_type: str = "",
    guidance_scale: Optional[float] = None,
    strength_scale: float = 1.0,
    combo_component: bool = False,
) -> Image.Image:
    from .models.qwen_model import generate
    eff = effective_strength(
        intensity, var_type, combo_component=combo_component,
    ) * float(strength_scale)
    return _generate_and_restore(
        generate, pipe, base_image, prompt, intensity,
        var_type=var_type, guidance_scale=guidance_scale,
        strength_scale=strength_scale, eff=eff,
    )


_GENERATORS: Dict[str, Any] = {
    "flux_klein":   _generate_with_flux_klein,
    "pulid":        _generate_with_pulid,
    "pulid_flux2":  _generate_with_pulid_flux2,
    "flux_kontext": _generate_with_flux_kontext,
    "qwen":         _generate_with_qwen,
}


# =============================================================================
# Public API
# =============================================================================


def generate_variations(
    base_image: Image.Image,
    variation_requests: List[Any],
    model_key: Optional[str] = None,
    seed_filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Generate image variations from a base face image.

    Uses ``generate_single_variation`` so combined "+" types respect
    ``MIID_SEQUENTIAL_COMBO``, softer ``effective_strength``, and identity prompts.
    """
    if not variation_requests:
        return []

    model_key = model_key or _select_model()
    # Warm the pipeline once; generate_single_variation reuses it.
    _get_pipeline(model_key)
    logger.info(
        "Generating %d variation(s) with %s (%s); id_weight=%.2f steps=%d sequential_combo=%s",
        len(variation_requests),
        model_key,
        AVAILABLE_MODELS[model_key]["model_id"],
        ID_WEIGHT,
        NUM_INFERENCE_STEPS,
        SEQUENTIAL_COMBO,
    )

    results: List[Dict[str, Any]] = []
    for req in variation_requests:
        var_type, raw_intensity, _ = _get_type_and_intensity(req)
        try:
            item = generate_single_variation(
                base_image,
                req,
                model_key=model_key,
                seed_filename=seed_filename,
                strength_scale=initial_retry_scale(var_type),
                identity_boost=True,
                geometry_lock=("+" in str(var_type)) or ("background" in str(var_type).lower()),
                sequential_combo=None,  # follow MIID_SEQUENTIAL_COMBO env
            )
        except Exception as e:
            raise RuntimeError(
                f"Variation failed for {var_type}({raw_intensity}) "
                f"with {model_key}: {e}"
            ) from e
        results.append(item)

    return results


def _split_combo_components(var_type: str, raw_intensity: str) -> List[Tuple[str, str]]:
    """Split combined type/intensity into ordered single-edit steps.

    Expression is always last so it gets the mildest sequential strength.
    """
    types = [c.strip() for c in str(var_type).split("+") if c.strip()]
    ints = [p.strip() for p in str(raw_intensity).split("+") if p.strip()]
    if not types:
        return [(str(var_type), str(raw_intensity) or DEFAULT_INTENSITY)]
    while len(ints) < len(types):
        ints.append(ints[-1] if ints else DEFAULT_INTENSITY)
    pairs = list(zip(types, ints[: len(types)]))
    # Non-expression first, expression last (mildest step).
    pairs.sort(key=lambda p: (1 if "expression" in p[0].lower() else 0))
    return pairs


def _make_component_request(base_req: Any, comp_type: str, comp_intensity: str) -> Any:
    """Shallow request-like object for one component of a combined edit."""
    class _Req:
        pass

    r = _Req()
    r.type = comp_type
    r.intensity = comp_intensity
    for attr in ("description", "detail"):
        val = getattr(base_req, attr, None)
        if val is None and isinstance(base_req, dict):
            val = base_req.get(attr)
        # A one-component diffusion pass must not inherit the companion's
        # instruction. For example, lighting+expression is rendered as a focused
        # expression pass followed by deterministic relighting; leaving the
        # lighting clause in this prompt made the distilled model either ignore
        # expression or redraw the whole face. Preserve the validator's exact
        # clause for this component when its structured label is present.
        text = str(val or "")
        component_match = re.search(
            rf"{re.escape(comp_type)}\s*\([^)]*\)\s*:\s*(.*?)"
            r"(?=(?:lighting|pose|expression|background)_edit\s*\([^)]*\)\s*:|$)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if component_match:
            val = component_match.group(1).strip(" .;|")
        setattr(r, attr, val)
    return r


# Identity clauses dropped when escalating a retry. These are the redundant
# belt-and-braces locks; the core "same exact person / preserve face geometry"
# language in identity_open is deliberately NOT in this list, so an escalated
# prompt still asks for the same face -- it just stops shouting it four times.
_ESCALATE_DROP_CLAUSES = (
    "Highest priority: apply the requested edit faithfully; face identity "
    "must remain the same person (AdaFace >= 0.65).",
    "CRITICAL FACE SCALE + IDENTITY LOCK: ",
)

def _apply_edit_boost(prompt: str, edit_boost: int, var_type: str = "") -> str:
    """Escalate or soften a prompt on retry.

    Klein is step-wise distilled: it ignores guidance_scale and takes no strength
    argument, so effective_strength / strength_scale cannot change how far an edit
    goes. The prompt is the only magnitude control there is, which makes this the
    retry lever — when a result comes back too close to the seed we must ASK for
    more, and when identity collapses we must ask for less.
    """
    if str(var_type).strip().lower() == "background_in" and prompt.startswith("LIGHT INDOOR CONTEXT EDIT:"):
        if edit_boost > 0:
            return "Make the requested wall colour/texture change more visible without changing rooms. " + prompt
        if edit_boost < 0:
            return "Preserve the reference facial features and keep the light backdrop edit visible. " + prompt
        return prompt
    if edit_boost == 2 and str(var_type).strip().lower() == "expression_edit":
        # Keep the focused retry short so the requested edit remains inside the
        # text encoder's prompt window without encouraging an identity redraw.
        return (
            "FOCUSED EXPRESSION REPAIR: Keep the current identity, head pose, "
            "face scale, framing, lighting, and background unchanged. Apply only "
            "the requested expression at its requested intensity; do not re-pose "
            "or redraw the face. "
            f"{prompt}"
        )
    if edit_boost > 0:
        # Appending the escalation was measured to do nothing: across two
        # challenges the combo retries went edit_applied 0.0058 -> 0.0386 and
        # 0.1079 -> 0.0809, i.e. never landed an edit. Combined types take the
        # "+" branch in _get_prompt_from_request and so carry the MOST identity
        # boilerplate (CRITICAL FACE SCALE + IDENTITY LOCK, POSE/EXPRESSION
        # SAFETY, and a closing "Highest priority ... same person"), and one
        # sentence bolted onto the end of that wall is simply outvoted. On an
        # escalation retry the identity side already has proven headroom -- those
        # same attempts sat at identity 0.736/0.746, inside the band that scored
        # +1.0 -- so drop the two most redundant locks and lead with the demand
        # instead of trailing it.
        trimmed = prompt
        for redundant in _ESCALATE_DROP_CLAUSES:
            trimmed = trimmed.replace(redundant, " ")
        joined = " ".join(trimmed.split())
        if is_pure_background(var_type):
            # Escalate on TOO_SIMILAR / ada>~0.78: MORE scene change, still CLEAR
            # (not DRAMATIC), aim mid-band ~0.65–0.75. Same face; never <0.60;
            # miner will skip submit if still >0.78 after retries.
            vt_esc = str(var_type).strip().lower()
            if vt_esc == "background_in":
                # Dual-fix: slight nudge kept face-copy (0.80→0.79→0.84). Force a
                # completely different indoor ROOM/BUILDING destination.
                dest = _bg_destination(_BG_IN_ESCALATE_DESTINATIONS)
                return (
                    "BACKGROUND_IN ESCALATE — previous indoor attempt was TOO_SIMILAR "
                    "(AdaFace >0.78 / FAIL_EDIT near-copy). MOVE the person to a "
                    f"COMPLETELY DIFFERENT indoor ROOM/BUILDING now: {dest}. Do NOT "
                    "keep the seed room layout, wall colour, furniture, or depth cues; "
                    "entirely new interior architecture. Still fully indoors (no outdoor "
                    "sky/street). Same face only; target AdaFace ~0.65–0.75. "
                    f"{joined}"
                )
            vt_esc2 = str(var_type).strip().lower()
            if vt_esc2 in ("background_out", "background_edit"):
                dest = _bg_destination(_BG_OUT_ESCALATE_DESTINATIONS)
                return (
                    "BACKGROUND_OUT ESCALATE — previous attempt was TOO_SIMILAR "
                    "(AdaFace >0.78 / FAIL_EDIT near-copy). MOVE the person to a "
                    f"COMPLETELY DIFFERENT outdoor/scene now: {dest}. Do NOT keep "
                    "the seed backdrop layout, skyline, or depth cues; entirely new "
                    "place. Same face only; target AdaFace ~0.65–0.75. "
                    f"{joined}"
                )
            return (
                "BACKGROUND ESCALATE RETRY — previous attempt was TOO_SIMILAR "
                "(AdaFace too high / FAIL_EDIT risk). Make MUCH MORE CLEAR scene "
                "REPLACE to a DIFFERENT location: different architecture, objects, "
                "depth, layout, and ambience so the seed backdrop is gone. Same "
                "face/identity only — new place obvious at a glance; target mid-band "
                "identity ~0.65–0.72. No tint-only, blur-only, or near-copy. "
                f"{joined}"
            )
        # PE/LE/face-combo: stronger visible lighting/expression wording so
        # retry clears edit_applied floors into ada 0.60–0.78 (not skip).
        vt_face = str(var_type).lower()
        # 2026-10-25: single pose/expression retries used the combo wording
        # below, which asked a pose_edit for a "clearer smile" and an
        # expression_edit for a "pose shift" -- a second, unrequested variation.
        if vt_face.strip() == "pose_edit":
            return (
                "POSE RETRY — the previous head turn was too small to see. Turn the "
                "head itself more clearly at the requested intensity; change ONLY the "
                "head angle. Keep the original expression and closed mouth exactly; "
                "do not add a smile. Keep the SAME person. "
                f"{joined}"
            )
        if vt_face.strip() == "expression_edit":
            return (
                "EXPRESSION RETRY — the previous expression change was too small to "
                "see. Make the requested expression clearly visible; change ONLY the "
                "facial expression. Keep the head pose and angle exactly as in the "
                "reference; do not turn or tilt the head. Keep the SAME person. "
                f"{joined}"
            )
        if (
            "expression" in vt_face
            or "lighting" in vt_face
            or "pose" in vt_face
        ):
            return (
                "FACE-EDIT VISIBLE RETRY — previous was NO_EDIT / fail_edit / TOO_SIMILAR / identity-low. "
                "Keep SAME person (AdaFace prefer 0.65-0.72, never <0.60, aim >=0.68). Make an "
                "UNMISTAKABLE identity-safe visible edit at a glance: closed-mouth clearer smile AND "
                "mild pose/lighting shift (~8-12deg three-quarter if pose; never near-profile; "
                "clear KEY/FILL if lighting) while locking identity. Edit MUST clear "
                "edit_applied>=0.08 (0.014 near-copies = FAIL_EDIT / empty). An unedited copy is worthless. "
                f"{joined}"
            )
        return (
            "ESCALATE — THIS IS A RETRY. The previous attempt was rejected because "
            "the requested change was not visible at all. The edit is the point of "
            "this image: make it clearly LARGER and unmistakable at a glance. It is "
            "still the same person, but an unedited copy is worthless. "
            f"{joined}"
        )
    if edit_boost < 0:
        if is_pure_background(var_type):
            # Keep the validator's requested environment in the highest-weight
            # opening tokens. The long identity-recovery prefix previously
            # pushed an OUTDOOR constraint late enough that a live retry
            # recovered AdaFace but flipped the scene into an indoor office.
            if "Background MUST be OUTDOORS" in prompt:
                environment_lock = (
                    "TARGET ENVIRONMENT IS OUTDOORS: open-air exterior scene; "
                    "never an indoor room or office. "
                )
            elif "Background MUST be fully INDOORS" in prompt:
                environment_lock = (
                    "TARGET ENVIRONMENT IS INDOORS: enclosed interior room; "
                    "never an outdoor street, park, sky, or landscape. "
                )
            else:
                environment_lock = ""
            vt_bg = str(var_type).strip().lower()
            # 2026-09-06 bgout: stronger face-lock + milder outdoor replace on
            # identity retry only (BG_in mid-band wording unchanged).
            if vt_bg == "background_out":
                soft = (
                    prompt.replace("FULL OUTDOOR SCENE REPLACE", "MILD OUTDOOR SHIFT")
                    .replace("FULL SCENE REPLACE", "MILD OUTDOOR SHIFT")
                    .replace("unrecognizable at a glance", "subtly different")
                    .replace("must dominate", "may shift gently")
                )
                return (
                    "BACKGROUND_OUT IDENTITY-FIRST RETRY: "
                    f"{environment_lock}"
                    "LOCK THE FACE HARD to the reference (AdaFace aim >=0.60): same "
                    "age, skin texture, iris colour/size, eyelids, nose, lips, jawline, "
                    "head scale, framing, pose, and expression. Do not beautify, age, "
                    "narrow, widen, or replace the face. Keep the exact accessory outside "
                    "the inner face. Use only a MILD outdoor background shift (sky tone, "
                    "distant foliage, ground texture) — not a nuclear architecture rebuild. "
                    f"{soft}"
                )
            return (
                "BACKGROUND IDENTITY RECOVERY RETRY: "
                f"{environment_lock}Keep the requested new scene "
                "and exact accessory clearly visible, but render the exact same face "
                "as the reference. Preserve apparent age and skin texture, iris colour "
                "and size, eyelid shape, nose bridge and width, lip contour, jawline, "
                "head scale, face framing, pose, and expression. Do not beautify, age, "
                "narrow, widen, or replace the face. Keep the accessory outside the "
                "inner face; do not cover the brows, eyes, nose, cheeks, or mouth. "
                f"{prompt}"
            )
        if is_lighting_expression_combo(var_type):
            # The generic combined identity retry said "re-posing/re-expressing",
            # contradicting this type's fixed-pose requirement.  The 01:12 UTC
            # board snapshot is MIXED for lighting+expression (-0.2/+0.8) with
            # both identities below the 0.62 target, so keep both requested edits
            # explicit while removing the accidental pose/redraw instruction.
            # 2026-09-05 dual: aggressive demote toward light for >=0.65 aim.
            prompt = _demote_combo_expression_wording(prompt, aggressive=True)
            return (
                "LIGHTING/EXPRESSION IDENTITY RECOVERY RETRY: Keep BOTH requested "
                "edits clearly visible at a milder expression tier: preserve the "
                "specified directional illumination and shadows, and show a closed-mouth "
                "milder smile in the mouth corners and eyes, teeth hidden. Keep "
                "the seed's head pose, face scale, framing, and bone structure exactly "
                "unchanged. Change expression only through natural facial-muscle "
                "movement; do not open the mouth, re-pose, beautify, age, or rebuild the face. Preserve "
                "iris size and colour, eyelid shape, nose bridge and width, jawline, "
                "lip thickness, tooth proportions, and skin texture. "
                f"{prompt}"
            )
        pose_expr_bound = ""
        if is_pose_expression_combo(var_type) or is_lighting_pose_combo(var_type):
            prompt = (
                # 2026-09-08 pe: identity recover keeps VISIBLE edit>=0.08.
                # Far demote target = 8–12°; medium = 6–10° (milder yaw, clear smile).
                # Placeholder avoids far→8–12 then accidental 8–12→6–10 crush.
                prompt.replace("45–50 degree", "FARDEM degree").replace("45–50°", "FARDEM°")
                .replace("28–36 degree", "FARDEM degree").replace("28–36°", "FARDEM°")
                .replace("24–32 degree", "FARDEM degree").replace("24–32°", "FARDEM°")
                .replace("20–28 degree", "FARDEM degree").replace("20–28°", "FARDEM°")
                .replace("18–24 degree", "FARDEM degree").replace("18–24°", "FARDEM°")
                .replace("14–20 degree", "FARDEM degree").replace("14–20°", "FARDEM°")
                .replace("12–16 degree", "FARDEM degree").replace("12–16°", "FARDEM°")
                .replace("10–14 degree", "FARDEM degree").replace("10–14°", "FARDEM°")
                .replace("30–35 degree", "6–10 degree").replace("30–35°", "6–10°")
                .replace("16–22 degree", "6–10 degree").replace("16–22°", "6–10°")
                .replace("12–18 degree", "6–10 degree").replace("12–18°", "6–10°")
                .replace("7–10 degree", "6–10 degree").replace("7–10°", "6–10°")
                .replace("FARDEM degree", "8–12 degree").replace("FARDEM°", "8–12°")
                # first-pass medium is now 8–12; demote medium via phrase context below
                .replace(
                    "Laughing, surprised, concerned, or other pronounced expression",
                    "a clear closed-mouth concerned or warm expression with teeth hidden",
                )
            )
            if is_pose_expression_combo(var_type):
                # Aggressive wording demote (far/medium → light closed-mouth).
                # Pose stays in soft band: first-pass far 12–16°, demote 8–12°
                # only — never restore strong/near-profile pose.
                prompt = _demote_combo_expression_wording(prompt, aggressive=True)
            pose_expr_bound = (
                "Identity-preserving VISIBLE retry: small unmistakable combo pose "
                "(about 8–12 degrees far / 6–10 degrees medium), never near-profile, "
                "both eyes recognizable. Keep closed-mouth milder smile CLEARLY visible "
                "so edit_applied >= 0.08 (0.01 near-copies = FAIL_EDIT / empty slot). "
                "Do not redesign eye size, nose width, lip/tooth proportions, cheeks, "
                "jaw, or apparent age. Aim AdaFace >= 0.65 (hard floor 0.60; prefer 0.68–0.78). "
            )
        _single_face = str(var_type).strip().lower()
        if _single_face in ("pose_edit", "expression_edit"):
            _only = (
                "Keep the requested head turn visible but milder than the previous "
                "attempt, and keep the original expression; change only the head angle. "
                if _single_face == "pose_edit" else
                "Keep the requested expression visible but milder than the previous "
                "attempt, and keep the head pose exactly; change only the expression. "
            )
            recovery_lead = f"IDENTITY RECOVERY RETRY: {_only}"
        else:
            recovery_lead = (
                "IDENTITY RECOVERY RETRY: Keep BOTH requested edits visible but milder "
                "than the previous attempt while re-posing/re-expressing this exact face. "
            )
        return (
            f"{recovery_lead}"
            f"{pose_expr_bound}"
            "Preserve iris size and colour, eyelid shape, natural lashes, nose bridge "
            "and width, jawline, lip thickness, and tooth proportions. Eyelids, brows, "
            "and mouth muscles may move naturally, but do not beautify, add makeup, "
            "enlarge the eyes, narrow the nose, or replace the person. "
            f"{prompt}"
        )
    return prompt


def _repair_far_le_lighting(base_image, generated_image, var_type, raw_intensity):
    """Repair weak far LE lighting after tone restoration, without redrawing faces."""
    if {part.strip().lower() for part in str(var_type).split("+")} != {"lighting_edit", "expression_edit"}:
        return generated_image
    if not any(
        "lighting" in component.lower() and _intensity_key_local(tier) == "far"
        for component, tier in _split_combo_components(var_type, raw_intensity)
    ):
        return generated_image
    from MIID.miner.face_ops import edit_applied_floor, edit_applied_score, relight_original

    floor = edit_applied_floor("lighting_edit", "far")
    before = edit_applied_score(base_image, generated_image, "lighting_edit", "far")
    if not 0.0 <= before < floor:
        return generated_image
    # The existing cool passes + warm boost can cancel their luminance change;
    # tone restoration can weaken it further. One modest, same-direction pass
    # on the final image preserves geometry. Normal identity/edit QA still runs.
    repaired = relight_original(generated_image, "medium", warm=False)
    after = edit_applied_score(base_image, repaired, "lighting_edit", "far")
    if after <= before or not 0.0 <= after <= 1.0:
        return generated_image
    logger.info("FarLeLightingRepair | lighting=%.4f->%.4f floor=%.4f", before, after, floor)
    return repaired


# 2026-11-02 live A/B test (owner-approved). Klein has no identity adapter, so pose and
# expression drift from the seed; leaders hold about 0.82 where ours sit at 0.64-0.73.
# Arm 1 adds a 512 px seed-face crop as a second reference on those edits. Offline on
# real prompts, 15 same-noise pairs: AdaFace gain p50 +0.047, ArcFace +0.058, about 3 s
# more per image, smile and head turn kept. Reference after the edit instead (second
# pass) erased both, and 12 steps gave no gain. Off: MIID_FACE_REF_CANARY=0.
FACE_REF_CANARY = os.environ.get("MIID_FACE_REF_CANARY", "1").strip().lower() not in ("0", "false", "no")
FACE_REF_ALL = os.environ.get("MIID_FACE_REF_ALL", "0").strip().lower() not in ("0", "false", "no")
FACE_REF_SIZE = int(os.environ.get("MIID_FACE_REF_SIZE", "512"))


def face_ref_canary_arm(challenge_id) -> int:
    """Hash bit 6, same hash as the other live arms."""
    import hashlib
    return (int.from_bytes(
        hashlib.blake2b(str(challenge_id or "").encode(), digest_size=4).digest(), "big"
    ) >> 6) & 1


def _seed_face_reference(seed):
    """Square face crop of the seed for ``_face_reference_pipe``; None without a face."""
    from MIID.miner.ada_face_compare import detect_face_bbox

    box = detect_face_bbox(seed)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    side = min(max(x2 - x1, y2 - y1) * 1.25, *seed.size)
    if side <= 0:
        return None
    left = max(0, min(seed.width - side, (x1 + x2 - side) / 2))
    top = max(0, min(seed.height - side, (y1 + y2 - side) / 2))
    crop = seed.convert("RGB").crop((int(left), int(top), int(left + side), int(top + side)))
    return crop.resize((FACE_REF_SIZE, FACE_REF_SIZE), Image.Resampling.LANCZOS)


def _face_reference_pipe(pipe, reference):
    """Condition every diffusion step on the seed face; never paste pixels into the output."""

    def conditioned(**call):
        images = call.get("image")
        if not isinstance(images, list) or len(images) != 1:
            return pipe(**call)
        call["image"] = [images[0], reference]
        call["prompt"] = (
            "Edit image 1. Image 2 is a close-up identity reference of the same person. "
            "Keep that person's facial features while applying the requested change. "
            "Output one photograph, not a collage. " + call["prompt"]
        )
        return pipe(**call)

    return conditioned


def _pe_identity_reference_pipe(pipe):
    """Condition on an original-face crop; never paste pixels into the output."""
    from MIID.miner.ada_face_compare import detect_face_bbox

    def conditioned(**call):
        images = call.get("image")
        if not isinstance(images, list) or len(images) != 1:
            return pipe(**call)
        original = images[0]
        box = detect_face_bbox(original)
        if box is None:
            return pipe(**call)
        x1, y1, x2, y2 = box
        side = min(max(x2 - x1, y2 - y1) * 1.25, *original.size)
        if side <= 0:
            return pipe(**call)
        left = max(0, min(original.width - side, (x1 + x2 - side) / 2))
        top = max(0, min(original.height - side, (y1 + y2 - side) / 2))
        reference = original.crop((int(left), int(top), int(left + side), int(top + side)))
        reference = reference.resize((256, 256), Image.Resampling.LANCZOS)
        call["image"] = [original, reference]
        call["prompt"] = (
            "Edit image 1. Image 2 is a close-up identity reference of the same person. "
            "Keep that person's facial features while changing the requested pose and expression. "
            "Output one photograph, not a collage. " + call["prompt"]
        )
        return pipe(**call)

    return conditioned


def _medium_direction_supported(description):
    return not re.search(r'\b(backlit|backlight|rim\s+light|silhouette|overhead|underlighting)\b|from\s+(?:above|below)|top[- ]down', str(description).lower())

def _medium_lighting_proof_ok(metrics):
    import math
    try:
        values = {name: float(metrics[name]) for name in (
            'left_gain_ev', 'right_gain_ev', 'directional_delta_ev',
            'highlight_clip_increase', 'shadow_clip_increase', 'face_changed_fraction')}
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return (all(math.isfinite(value) for value in values.values())
            and abs(values['directional_delta_ev']) >= 0.35
            and max(abs(values['left_gain_ev']), abs(values['right_gain_ev'])) <= 1.25
            and values['highlight_clip_increase'] <= 0.01
            and values['shadow_clip_increase'] <= 0.005
            and values['face_changed_fraction'] >= 0.5)

def _lighting_linear(rgb):
    import numpy as np
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

def _medium_lighting_metrics(original, candidate, bbox=None):
    import numpy as np
    if original.size != candidate.size:
        return {}
    if bbox is None:
        from MIID.miner.face_ops import detect_face
        face = detect_face(original)
        if not face.get('ok'):
            return {}
        bbox = face['bbox']
    a = np.asarray(original.convert('RGB'), dtype=np.float32) / 255.0
    b = np.asarray(candidate.convert('RGB'), dtype=np.float32) / 255.0
    h, w = a.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    a, b = a[y1:y2, x1:x2], b[y1:y2, x1:x2]
    if min(a.shape[:2], default=0) < 8:
        return {}
    luma = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    u, v = _lighting_linear(a) @ luma, _lighting_linear(b) @ luma
    cut = u.shape[1] // 2
    left_ev = float(np.log2((v[:, :cut].mean() + 1e-6) / (u[:, :cut].mean() + 1e-6)))
    right_ev = float(np.log2((v[:, cut:].mean() + 1e-6) / (u[:, cut:].mean() + 1e-6)))
    return {
        'left_gain_ev': left_ev,
        'right_gain_ev': right_ev,
        'directional_delta_ev': left_ev - right_ev,
        'highlight_clip_increase': float((b >= 254 / 255).any(axis=2).mean() - (a >= 254 / 255).any(axis=2).mean()),
        'shadow_clip_increase': float((b <= 1 / 255).all(axis=2).mean() - (a <= 1 / 255).all(axis=2).mean()),
        'face_changed_fraction': float(np.any(a != b, axis=2).mean()),
    }

def _render_medium_lighting(img, description='', seed=''):
    import hashlib
    import numpy as np
    from PIL import Image
    from MIID.miner.face_ops import detect_face
    face = detect_face(img)
    if not face.get('ok'):
        return img.copy()
    a = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
    h, w = a.shape[:2]
    x1, y1, x2, y2 = face['bbox']
    cx = (x1 + x2) * 0.5
    fw = max(8.0, float(x2 - x1))
    # Select an explicit requested source side; otherwise change the existing
    # key/fill balance. This is a smooth whole-frame light field, not a head mask.
    text = str(description).lower()
    if re.search(r'(?:from|on|at|toward|towards|key\s+light\s+to)\s+(?:the\s+)?left\b', text):
        direction = -1.0
    elif re.search(r'(?:from|on|at|toward|towards|key\s+light\s+to)\s+(?:the\s+)?right\b', text):
        direction = 1.0
    else:
        ref = a[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
        mid = max(1, ref.shape[1] // 2)
        direction = 1.0 if ref[:, :mid].mean() >= ref[:, mid:].mean() else -1.0
    token = hashlib.blake2b(str(seed).encode(), digest_size=4).digest()
    jitter = (int.from_bytes(token, 'big') / (2**32 - 1) - 0.5) * 0.04
    xx = np.arange(w, dtype=np.float32)[None, :]
    field = np.tanh((xx - cx) / (fw * 0.48)) * direction
    gain = np.exp2(0.30 + jitter + 0.90 * field)
    linear = _lighting_linear(a) * gain[..., None]
    # A smooth highlight shoulder retains detail instead of clipping bright skin.
    peak = linear.max(axis=2, keepdims=True)
    mapped_peak = np.where(peak <= 0.80, peak,
                          0.80 + 0.16 * (1.0 - np.exp(-np.maximum(peak - 0.80, 0.0) / 0.16)))
    linear *= mapped_peak / np.maximum(peak, 1e-8)
    srgb = np.where(linear <= 0.0031308, linear * 12.92,
                    1.055 * np.power(np.maximum(linear, 0.0), 1 / 2.4) - 0.055)
    return Image.fromarray(np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8), 'RGB')


# 2026-10-24 tiered CV relight. Validator lighting grades were "Misleading"
# (-0.4) or +0.2 whenever remote identity was >= ~0.95: light CV relights sat at
# local AdaFace median 0.987 and far CV (0.97) was rejected as too similar, after
# which diffusion retries returned 0.50-0.78 identity with almost no lighting
# change. Top miners earn +1.0 at identity 0.72-0.94. One whole-frame directional
# light field per tier, with amplitude raised on retries instead of switching to
# diffusion. Medium at amp 1.0 is identical to _render_medium_lighting.
LIGHTING_TIERED = os.environ.get("MIID_LIGHTING_TIERED", "1").strip().lower() not in ("0", "false", "no")
# tier: (offset_ev, slope_ev, contrast, colour_cast)
_LIGHTING_TIER_PARAMS = {
    'light': (0.18, 0.50, 0.10, 0.00),
    'medium': (0.30, 0.90, 0.00, 0.00),
    'far': (-0.40, 1.25, 0.22, 0.12),
}
_LIGHTING_TIER_MIN_DELTA_EV = {'light': 0.20, 'medium': 0.35, 'far': 0.70}
LIGHTING_CV_AMP_MAX = 2.2


def lighting_cv_amp(strength_scale):
    """Pass-one strength_scale 0.9 -> amplitude 1.0; retries scale it."""
    try:
        value = float(strength_scale) / 0.9
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if value != value:
        return 1.0
    return float(min(LIGHTING_CV_AMP_MAX, max(0.5, value)))


def _tiered_lighting_proof_ok(metrics, tier):
    import math
    tier = str(tier).strip().lower()
    if tier not in _LIGHTING_TIER_MIN_DELTA_EV:
        return False
    try:
        values = {name: float(metrics[name]) for name in (
            'left_gain_ev', 'right_gain_ev', 'directional_delta_ev',
            'highlight_clip_increase', 'shadow_clip_increase', 'face_changed_fraction')}
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return (all(math.isfinite(value) for value in values.values())
            and abs(values['directional_delta_ev']) >= _LIGHTING_TIER_MIN_DELTA_EV[tier]
            and max(abs(values['left_gain_ev']), abs(values['right_gain_ev'])) <= 3.0
            and values['highlight_clip_increase'] <= 0.01
            and values['shadow_clip_increase'] <= 0.01
            and values['face_changed_fraction'] >= 0.5)


def _render_tier_lighting(img, tier, description='', seed='', amp=1.0):
    import hashlib
    import numpy as np
    from PIL import Image
    from MIID.miner.face_ops import detect_face
    tier = str(tier).strip().lower()
    if tier not in _LIGHTING_TIER_PARAMS:
        return img.copy()
    face = detect_face(img)
    if not face.get('ok'):
        return img.copy()
    offset, slope, contrast, cast = _LIGHTING_TIER_PARAMS[tier]
    amp = float(min(LIGHTING_CV_AMP_MAX, max(0.5, float(amp))))
    if tier == "light" and amp > 1.0:
        # 2026-10-25: light retries still ended at validator identity 0.95-0.96
        # (graded +0.2) on lighting-robust faces; stretch the light ladder so
        # retry two reaches roughly a first-pass medium light field.
        amp = min(3.2, 1.0 + (amp - 1.0) * 1.8)
    a = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
    h, w = a.shape[:2]
    x1, y1, x2, y2 = face['bbox']
    cx = (x1 + x2) * 0.5
    fw = max(8.0, float(x2 - x1))
    text = str(description).lower()
    if re.search(r'(?:from|on|at|toward|towards|key\s+light\s+to)\s+(?:the\s+)?left\b', text):
        direction = -1.0
    elif re.search(r'(?:from|on|at|toward|towards|key\s+light\s+to)\s+(?:the\s+)?right\b', text):
        direction = 1.0
    else:
        ref = a[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
        mid = max(1, ref.shape[1] // 2)
        direction = 1.0 if ref[:, :mid].mean() >= ref[:, mid:].mean() else -1.0
    token = int.from_bytes(hashlib.blake2b(str(seed).encode(), digest_size=4).digest(), 'big')
    jitter = (token / (2**32 - 1) - 0.5) * 0.04
    # The standard far spec says "warm/cool cast": only an exclusive mention
    # picks the cast; otherwise vary it per challenge.
    says_warm = bool(re.search(r'\bwarm', text))
    says_cool = bool(re.search(r'\bcool|\bcold\b|\bblue', text))
    if says_warm != says_cool:
        warm = says_warm
    else:
        warm = bool((token >> 7) & 1)
    xx = np.arange(w, dtype=np.float32)[None, :]
    field = np.tanh((xx - cx) / (fw * 0.48)) * direction
    gain = np.exp2(offset + jitter + slope * amp * field)
    linear = _lighting_linear(a) * gain[..., None]
    if cast > 0:
        c = cast * amp
        tint = ([1.0 + c, 1.0, 1.0 - 1.6 * c] if warm
                else [1.0 - 1.3 * c, 1.0 - 0.2 * c, 1.0 + c])
        linear = linear * np.asarray(tint, dtype=np.float32)
    peak = linear.max(axis=2, keepdims=True)
    mapped_peak = np.where(peak <= 0.80, peak,
                          0.80 + 0.16 * (1.0 - np.exp(-np.maximum(peak - 0.80, 0.0) / 0.16)))
    linear *= mapped_peak / np.maximum(peak, 1e-8)
    srgb = np.where(linear <= 0.0031308, linear * 12.92,
                    1.055 * np.power(np.maximum(linear, 0.0), 1 / 2.4) - 0.055)
    if contrast > 0:
        k = min(0.6, contrast * amp)
        srgb = np.clip(srgb, 0.0, 1.0)
        srgb = srgb + k * (srgb * srgb * (3.0 - 2.0 * srgb) - srgb)
    return Image.fromarray(np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8), 'RGB')


def _background_out_identity_recovery_prompt(parsed, source_prompt):
    """Keep the selected exterior/accessory and face locks inside Klein's window.

    Caller limits this to measured sub-floor outdoor retries on pulid_flux2.
    Unknown scene/accessory metadata retains the existing prompt unchanged.
    """
    scene = re.search(
        r"(?:FULL OUTDOOR SCENE REPLACE|MILD OUTDOOR SHIFT) to ([^.]+)\.",
        str(source_prompt),
    )
    accessory = _exact_accessory_prompt(parsed)
    if scene is None or not accessory:
        return None
    destination = scene.group(1).strip()
    if not destination or len(destination) > 240 or len(accessory) > 240:
        return None
    return (
        "Edit this exact reference person; preserve the face rather than creating "
        "a new person. Keep the same eyes, eyelids, iris colour, nose, lips, jawline, "
        "facial proportions, age, skin tone and texture. Keep head pose, expression, "
        "face scale, framing, camera and facial lighting unchanged. "
        f"REQUIRED ACCESSORY: wear exactly {accessory}. Show it clearly and naturally; "
        "change hair or clothing only where that accessory requires it, leaving "
        "the face fully visible. "
        f"Set the backdrop OUTDOORS in one coherent open-air location: {destination}. "
        "Make the requested background change visible through the exterior setting "
        "and scene depth, without moving, restaging or relighting the person. "
        "The background and specified accessory are the only changes. Preserve "
        "gender presentation and unrelated accessories. Photorealistic, naturally "
        "integrated portrait, without cutout borders, duplicated facial edges, "
        "beautification, makeup, text or watermarks."
    )


BGIN_COMPACT = os.environ.get("MIID_BGIN_COMPACT", "1").strip().lower() not in ("0", "false", "no")
FACE_COMPACT = os.environ.get("MIID_FACE_COMPACT", "1").strip().lower() not in ("0", "false", "no")
# 2026-10-25 far-pose canary: single far pose first passes turned ~31 degrees
# (validator asks >45) and were graded "Good" (label close, not exact). Half of
# challenges (blake2b(challenge_id) & 1) ask for ~45 degrees inside the normal
# identity-first prompt; the other half keep the old wording. Identity floor,
# gates and retries are unchanged. MIID_FAR_POSE_CANARY=0 disables.
FAR_POSE_CANARY = os.environ.get("MIID_FAR_POSE_CANARY", "1").strip().lower() not in ("0", "false", "no")
# Promoted 2026-10-25 22:3x ET: canary arm 1 (n=4) matched control first-pass
# identity (median 0.681 vs 0.681, all PASS first try) with every turn at the
# metric cap (100% vs 25%) and larger face width/aspect change. ALL=0 returns
# to the 50/50 canary; CANARY=0 disables the 45-degree wording entirely.
FAR_POSE_ALL = os.environ.get("MIID_FAR_POSE_ALL", "1").strip().lower() not in ("0", "false", "no")
_FAR_POSE_OLD = "CLEAR head turn / yaw change (about 25–40 degrees). Face must not stay frontal."
_FAR_POSE_NEW = (
    "CLEAR head turn / yaw change of about 45 degrees: a strong three-quarter view "
    "toward profile with the far eye still partly visible. Face must not stay frontal."
)


def far_pose_canary_arm(challenge_id) -> int:
    import hashlib
    return int.from_bytes(
        hashlib.blake2b(str(challenge_id or "").encode(), digest_size=4).digest(), "big"
    ) & 1


# 2026-10-26 light-pose canary. Light pose first passes turned ~1-2 degrees
# (edit 0.036, PASS 24-33 %) against the validator's "+-15 degree rotation
# (slight head tilt or turn)"; the slot filled only through retries at medium
# wording. Half of challenges (hash bit 1, independent of the far arm) get an
# explicit 15-degree yaw instruction inside the normal identity-first prompt.
LIGHT_POSE_CANARY = os.environ.get("MIID_LIGHT_POSE_CANARY", "1").strip().lower() not in ("0", "false", "no")
LIGHT_POSE_ALL = os.environ.get("MIID_LIGHT_POSE_ALL", "0").strip().lower() not in ("0", "false", "no")
_LIGHT_POSE_OLD = "small but visible head turn / tilt (about 10–15 degrees)."
_LIGHT_POSE_NEW = (
    "a slight but clearly visible head turn of about 15 degrees of yaw to one side: "
    "rotate the head itself so the face is no longer frontal and one ear begins to "
    "recede; do not substitute eye gaze or a roll-only tilt."
)


def light_pose_canary_arm(challenge_id) -> int:
    import hashlib
    return (int.from_bytes(
        hashlib.blake2b(str(challenge_id or "").encode(), digest_size=4).digest(), "big"
    ) >> 1) & 1

# 2026-10-25 single pose/expression. Live prompts were 636-749 Klein tokens
# (window 512) and the shared escalate text asked a single pose_edit for a
# "clearer smile" and a single expression_edit for a "mild pose shift" (two
# variations -> partial grade), capped at 8-12 degrees. Light pose first passes
# turned ~2 degrees (53% NO_EDIT). One requested change, stated once.
_POSE_TIER_TEXT = {
    "light": ("about 15 degrees", "a slight but clearly visible head turn; the face is no longer frontal"),
    "medium": ("about 30 degrees", "a clear three-quarter view; the far cheek and ear begin to recede"),
    "far": ("about 40 degrees", "a strong three-quarter view toward profile; the far eye stays visible"),
}
_EXPRESSION_TIER_OPTIONS = {
    "light": (
        "a slight closed-mouth smile with softly lifted cheeks",
        "a relaxed, attentive look with gently raised brows and a hint of a smile",
    ),
    "medium": (
        "a clear natural smile with lips slightly parted",
        "a mildly surprised look with raised brows and slightly parted lips",
        "a serious, focused expression with lowered brows and firmly closed lips",
    ),
    "far": (
        "a broad laughing expression with an open mouth, visible upper teeth and narrowed eyes",
        "a strongly surprised expression with high raised brows, wide eyes and an open mouth",
        "a worried, concerned expression with knitted brows and a tense, downturned mouth",
    ),
}
_FACE_TIER_EMPHASIS = {
    "light": "Keep it subtle but clearly visible.",
    "medium": "Make it clearly readable at a glance.",
    "far": "Make it pronounced and unmistakable.",
}


def _single_face_compact_prompt(vt, tier, variation_request, challenge_id="", edit_boost=0, subject_gender="unknown"):
    """One-change prompt for single pose_edit / expression_edit (~200 tokens)."""
    import hashlib
    tier = str(tier).split("+")[0].strip().lower()
    vt = str(vt).strip().lower()
    if vt not in ("pose_edit", "expression_edit") or tier not in _FACE_TIER_EMPHASIS:
        return None
    text = " ".join(str(
        variation_request.get(field, "") if isinstance(variation_request, dict)
        else getattr(variation_request, field, "") or ""
    ) for field in ("description", "detail")).lower()
    token = int.from_bytes(hashlib.blake2b(
        f"{challenge_id}|{vt}|{tier}".encode(), digest_size=4).digest(), "big")
    gender = str(subject_gender or "").lower()
    who = "man" if gender == "male" else "woman" if gender == "female" else "person"
    keep = (
        f"Edit this exact reference {who}; preserve the face rather than creating a new "
        "person. Keep the same eyes, eyelids, iris colour, eyebrows, nose, lip shape, "
        "jawline, facial proportions, age, skin tone and texture, hairstyle, clothing "
        "and accessories. Keep face scale, framing, camera, background and lighting "
        "unchanged. "
    )
    if vt == "pose_edit":
        if re.search(r"\b(to|toward|towards)\s+(the\s+)?left\b", text):
            side = "left"
        elif re.search(r"\b(to|toward|towards)\s+(the\s+)?right\b", text):
            side = "right"
        else:
            side = "left" if token & 1 else "right"
        angle, look = _POSE_TIER_TEXT[tier]
        change = (
            f"REQUIRED EDIT: turn the whole head to the person's {side} by {angle} of "
            f"yaw — {look}. Rotate the head itself; do not substitute eye gaze, a roll-only "
            "tilt, or a frontal head. Keep the original expression and mouth exactly; "
            "do not add a smile. "
        )
        noun = "head turn"
    else:
        options = _EXPRESSION_TIER_OPTIONS[tier]
        expression = options[token % len(options)]
        change = (
            f"REQUIRED EDIT: change only the facial expression to {expression}. "
            "Keep the head pose and angle exactly as in the reference; do not turn or "
            "tilt the head. "
        )
        noun = "expression"
    if edit_boost > 0:
        boost = f"The previous attempt changed too little: make the {noun} clearly visible at this intensity. "
    elif edit_boost < 0:
        boost = f"Keep the {noun} visible but slightly milder, and preserve the exact same face above all. "
    else:
        boost = ""
    return (
        f"{keep}{change}{_FACE_TIER_EMPHASIS[tier]} {boost}"
        f"The {noun} is the only change. Photorealistic portrait, without duplicated "
        "facial edges, beautification, makeup, text or watermarks."
    )


def _background_in_compact_prompt(accessory, destination, edit_boost=0):
    """Indoor scene replace + exact accessory + face/scale lock in ~250 tokens.

    2026-10-25: the stacked background_in accessory prompt measured 990-1130
    Klein tokens (window 512), so the face-scale/identity locks and on retries
    the indoor-only constraint were cut off; live far first passes showed face
    size_delta 0.60-0.67 and ada ~0.62. Returns None for unusable metadata.
    """
    accessory = str(accessory or "").strip()
    destination = str(destination or "").strip()
    # The bandana geometry text is ~480 chars (~110 tokens); the compact prompt
    # stays well inside the 512-token window with it.
    if not accessory or not destination or len(accessory) > 600 or len(destination) > 240:
        return None
    if edit_boost > 0:
        emphasis = ("The previous attempt kept too much of the original backdrop: "
                    "nothing of the original wall or studio may remain. ")
    elif edit_boost < 0:
        emphasis = ("Keep the room change, but the exact same face takes priority "
                    "over every background detail. ")
    else:
        emphasis = ""
    return (
        "Edit this exact reference person; preserve the face rather than creating "
        "a new person. Keep the same eyes, eyelids, iris colour, nose, lips, jawline, "
        "facial proportions, age, skin tone and texture. Keep head pose, expression, "
        "face scale, framing, camera and facial lighting unchanged; do not zoom, "
        "enlarge or crop the person. "
        f"REQUIRED ACCESSORY: wear exactly {accessory}. Show it clearly and naturally; "
        "change hair or clothing only where that accessory requires it, leaving "
        "the face fully visible. "
        f"Set the backdrop INDOORS in one coherent enclosed interior: {destination}. "
        "Its walls, furniture, ceiling lights and room depth replace every original "
        "background pixel. One single room only; no window view, sky, street or "
        "outdoor scene. "
        f"{emphasis}"
        "The background and specified accessory are the only changes. Photorealistic, "
        "naturally integrated portrait, without cutout borders, duplicated facial "
        "edges, beautification, makeup, text or watermarks."
    )


BGOUT_COMPACT = os.environ.get("MIID_BGOUT_COMPACT", "1").strip().lower() not in ("0", "false", "no")
_BGOUT_TIER_SCENE = {
    "light": "a calm, simple open-air setting with a clear sky and a few natural or street elements",
    "medium": "a clearly different open-air location with visible depth, ground, sky and surroundings",
    "far": "a wide, deep open-air scene with a distinct horizon, architecture or landscape and strong depth",
}


def _background_out_compact_prompt(accessory, destination, tier="medium", edit_boost=0):
    """Outdoor scene replace + exact accessory + face/scale lock in ~250 tokens.

    2026-10-26: live background_out prompts measured 904-1190 Klein tokens
    (window 512); 390-680 tokens of outdoor/identity constraints were cut off
    and 54 % of our outdoor grades were "Unclear" (0) at identity 0.63-0.91.
    Same shape as the indoor compact prompt that fixed background_in.
    """
    accessory = str(accessory or "").strip()
    destination = str(destination or "").strip()
    tier = str(tier).split("+")[0].strip().lower()
    # The bandana geometry text is ~480 chars (~110 tokens); the compact prompt
    # stays well inside the 512-token window with it.
    if not accessory or not destination or len(accessory) > 600 or len(destination) > 240:
        return None
    scene = _BGOUT_TIER_SCENE.get(tier, _BGOUT_TIER_SCENE["medium"])
    if edit_boost > 0:
        emphasis = ("The previous attempt kept too much of the original backdrop: nothing "
                    "of the original wall or studio may remain. ")
    elif edit_boost < 0:
        emphasis = ("Keep the outdoor change, but the exact same face takes priority over "
                    "every background detail. ")
    else:
        emphasis = ""
    return (
        "Edit this exact reference person; preserve the face rather than creating "
        "a new person. Keep the same eyes, eyelids, iris colour, nose, lips, jawline, "
        "facial proportions, age, skin tone and texture. Keep head pose, expression, "
        "face scale, framing, camera and facial lighting unchanged; do not zoom, "
        "enlarge or crop the person. "
        f"REQUIRED ACCESSORY: wear exactly {accessory}. Show it clearly and naturally; "
        "change hair or clothing only where that accessory requires it, leaving "
        "the face fully visible. "
        f"Set the backdrop OUTDOORS in one coherent open-air location: {destination} — "
        f"{scene}. Sky, ground and surroundings replace every original background "
        "pixel. One single place only; no indoor room, wall or studio backdrop. "
        f"{emphasis}"
        "The background and specified accessory are the only changes. Photorealistic, "
        "naturally integrated portrait, without cutout borders, duplicated facial "
        "edges, beautification, makeup, text or watermarks."
    )


def generate_single_variation(
    base_image: Image.Image,
    variation_request: Any,
    *,
    model_key: Optional[str] = None,
    seed_filename: Optional[str] = None,
    strength_scale: float = 1.0,
    identity_boost: bool = False,
    geometry_lock: bool = False,
    sequential_combo: Optional[bool] = None,
    edit_method: Optional[str] = None,
    challenge_id: Optional[str] = None,
    edit_boost: int = 0,
    pe_identity_reference: bool = False,
) -> Dict[str, Any]:
    """Generate/regenerate one variation. Reuses the already-loaded pipeline.

    ``edit_boost``: +1 asks for a visibly larger edit, +2 reserves the
    pose+expression focused-component prompt, and -1 asks for tighter identity.
    This is the retry lever on distilled backends, where strength/guidance are inert.

    ``edit_method``:
      - None/"auto": route by type (CV lighting/screen, diffusion otherwise)
      - "composite"/"cv"/"pasteback": force identity-preserving post path
      - "diffusion": force full model generation
      - "diffusion_bg_identity": bounded outdoor identity-recovery prompt

    Combined ``+`` types use sequential editing when ``MIID_SEQUENTIAL_COMBO=1``.
    """
    global _ID_WEIGHT_WARNED
    from MIID.miner.face_ops import (
        COMPOSITE_BACKGROUND,
        USE_PASTEBACK,
        ALIGN_FACE,
        align_face_to_reference,
        composite_subject_on_background,
        is_compositable_type,
        is_face_changing_type,
        paste_back_face,
        plate_already_used,
        register_bg_plate,
        relight_original,
        screen_replay_filter,
    )
    from MIID.miner.request_parse import ACCESSORY_RENDER, parse_variation_request

    model_key = model_key or _select_model()
    subject_gender = _infer_subject_gender(seed_filename)
    var_type, raw_intensity, resolved_intensity = _get_type_and_intensity(variation_request)
    vt = str(var_type).lower()
    _reset_bg_destination(variation_request)
    method = (edit_method or "auto").strip().lower()
    id_w = resolve_id_weight(var_type)
    parsed = parse_variation_request(
        variation_request, subject_gender, challenge_id=str(challenge_id or ""),
    )
    accessory_key = parsed.get("accessory_key")
    render_accessory = (
        ACCESSORY_RENDER
        and is_pure_background(vt)
        and bool(accessory_key)
        and method != "composite"
    )

    # Honest once: Klein ignores id_weight.
    if (
        not _ID_WEIGHT_WARNED
        and AVAILABLE_MODELS.get(model_key, {}).get("type") == "pulid_flux2"
    ):
        logger.warning(
            "MIID_ID_WEIGHT=%.2f is IGNORED on pulid_flux2 (FLUX.2 Klein has no FaceID "
            "adapter). Identity comes from composite/paste-back + prompts.",
            id_w,
        )
        _ID_WEIGHT_WARNED = True

    # ---- Fast CV / composite paths (no full-face resynthesis) ----
    # Accessory-bearing background_edits MUST go through diffusion so the
    # grader-visible accessory is actually rendered (compositing the original
    # subject deletes it).
    # The old auto path matted the untouched subject over a generated plate.
    # Although its identity score was high, the visible cutout/halo violates the
    # requested photorealistic scene swap. Keep composite available only as an
    # explicit diagnostic method; production "auto" backgrounds use diffusion.
    use_composite_bg = (
        method == "composite"
        and is_pure_background(vt)
        and COMPOSITE_BACKGROUND
        and not render_accessory
    )
    use_cv_lighting = (
        method in ("auto", "composite", "cv")
        and "lighting" in vt
        and "+" not in vt
    )
    use_cv_screen = (
        method in ("auto", "composite", "cv")
        and ("screen_replay" in vt or vt == "screen")
        and "+" not in vt
    )

    if use_cv_lighting:
        logger.info(
            "CVRelight %s intensity=%s (no diffusion — original pixels)",
            var_type, resolved_intensity,
        )
        gen_image = None
        lighting_method = "cv_relight"
        lighting_amp = None
        tier_key = str(resolved_intensity).strip().lower()
        if (LIGHTING_TIERED
                and vt in {"lighting_edit", "lighting"}
                and tier_key in _LIGHTING_TIER_PARAMS):
            lighting_text = " ".join(str(
                variation_request.get(field, "") if isinstance(variation_request, dict)
                else getattr(variation_request, field, "")
            ) for field in ("description", "detail"))
            if _medium_direction_supported(lighting_text):
                lighting_amp = lighting_cv_amp(strength_scale)
                candidate = _render_tier_lighting(
                    base_image, tier_key, lighting_text,
                    seed=str(challenge_id or ""), amp=lighting_amp,
                )
                proof = _medium_lighting_metrics(base_image, candidate)
                from MIID.miner.face_ops import edit_applied_floor, edit_applied_score
                visible = float(edit_applied_score(base_image, candidate, vt, tier_key))
                selected = (_tiered_lighting_proof_ok(proof, tier_key)
                            and visible >= edit_applied_floor(vt, tier_key))
                if selected:
                    gen_image = candidate
                    lighting_method = "cv_relight_tiered"
                logger.info(
                    "TieredLight | tier=%s amp=%.3f selected=%s edit=%.4f metrics=%s",
                    tier_key, lighting_amp, selected, visible, proof,
                )
        if (gen_image is None
                and vt in {"lighting_edit", "lighting"}
                and str(raw_intensity).strip().lower() == "medium"
                and resolved_intensity == "medium"):
            lighting_text = " ".join(str(
                variation_request.get(field, "") if isinstance(variation_request, dict)
                else getattr(variation_request, field, "")
            ) for field in ("description", "detail"))
            if _medium_direction_supported(lighting_text):
                candidate = _render_medium_lighting(
                    base_image, lighting_text, seed=str(challenge_id or ""),
                )
                proof = _medium_lighting_metrics(base_image, candidate)
                from MIID.miner.face_ops import edit_applied_floor, edit_applied_score
                visible = float(edit_applied_score(base_image, candidate, vt, "medium"))
                if (_medium_lighting_proof_ok(proof)
                        and visible >= edit_applied_floor(vt, "medium")):
                    gen_image = candidate
                    lighting_method = "cv_relight_medium_directional"
                logger.info(
                    "MediumDirectionalLight | selected=%s edit=%.4f metrics=%s",
                    gen_image is not None, visible, proof,
                )
        if gen_image is None:
            gen_image = relight_original(base_image, resolved_intensity)
        return {
            "image": gen_image,
            "variation_type": var_type,
            "intensity": resolved_intensity,
            "raw_intensity": raw_intensity,
            "resolved_intensity": resolved_intensity,
            "strength_scale": float(strength_scale),
            "effective_strength": 0.0,
            "subject_gender": subject_gender,
            "sequential_combo": False,
            "id_weight": id_w,
            "edit_method": lighting_method,
            "lighting_amp": lighting_amp,
        }

    if use_cv_screen:
        screen_meta = None
        if os.environ.get("MIID_SCREEN_COMPOSER", "1").strip() not in ("0", "false", "no"):
            # Phase 5 C1: requested device + cues around a clean face crop (passes
            # PL v3 on the face crop; the old full-frame filter did not).
            from MIID.miner.screen_replay import compose_screen_replay
            texts = []
            for attr in ("description", "detail"):
                val = getattr(variation_request, attr, None)
                if val is None and isinstance(variation_request, dict):
                    val = variation_request.get(attr)
                texts.append(str(val or ""))
            gen_image, screen_meta = compose_screen_replay(
                base_image, " ".join(texts), seed=random.randrange(2**31),
            )
        else:
            logger.info(
                "CVScreenReplay %s intensity=%s (filter over original)",
                var_type, resolved_intensity,
            )
            gen_image = screen_replay_filter(base_image, resolved_intensity)
        return {
            "screen_replay": screen_meta,
            "image": gen_image,
            "variation_type": var_type,
            "intensity": resolved_intensity,
            "raw_intensity": raw_intensity,
            "resolved_intensity": resolved_intensity,
            "strength_scale": float(strength_scale),
            "effective_strength": 0.0,
            "subject_gender": subject_gender,
            "sequential_combo": False,
            "id_weight": id_w,
            "edit_method": "cv_screen",
        }

    pipe = _get_pipeline(model_key)
    model_type = AVAILABLE_MODELS[model_key]["type"]
    generator = _GENERATORS.get(model_type)
    if generator is None:
        raise RuntimeError(f"No generation handler for model type '{model_type}'")

    # edit_boost 2 starts from an edited anchor, not the seed, so its crop is no reference.
    face_ref = False
    if (FACE_REF_CANARY and model_type == "pulid_flux2" and edit_boost != 2
            and ("pose" in vt or "expression" in vt)
            and (FACE_REF_ALL or face_ref_canary_arm(challenge_id) == 1)):
        reference = _seed_face_reference(base_image)
        if reference is not None:
            pipe = _face_reference_pipe(pipe, reference)
            face_ref = True

    components = _split_combo_components(var_type, raw_intensity)
    if len(components) <= 1:
        do_sequential = False
    elif sequential_combo is True:
        do_sequential = True
    elif sequential_combo is False and not SEQUENTIAL_COMBO:
        do_sequential = False
    else:
        do_sequential = bool(SEQUENTIAL_COMBO)

    step_scale = float(strength_scale)
    if (
        do_sequential
        and not SINGLE_PASS_COMBO
        and not is_lighting_pose_combo(var_type)
    ):
        step_scale = min(step_scale, 0.42) * 0.75
    _SEQ_STEP_MULT = (1.00, 0.50, 0.30)

    current = base_image
    total_eff = 0.0
    edit_tag = "diffusion"

    if render_accessory:
        # Diffusion: new background + required accessory. Inner-face paste keeps
        # identity without erasing the covering/hat/headphones.
        base_prompt = _get_prompt_from_request(
            variation_request, var_type, raw_intensity,
            subject_gender=subject_gender,
            identity_boost=True,
            geometry_lock=True,
            parsed_request=parsed,
        )
        base_prompt = _apply_edit_boost(base_prompt, edit_boost, var_type)
        prompt = base_prompt
        acc = _exact_accessory_prompt(parsed)
        if acc:
            scene_lock = ""
            background_requirement = "replace the background as requested"
            _vt_bg = vt.strip().lower()
            _indoor_bg = (
                _vt_bg == "background_in"
                or (_vt_bg == "background_edit" and parsed.get("env") == "indoor")
            )
            if _preserves_indoor_context(variation_request):
                background_requirement = "apply the requested light edit within the SAME indoor context"
            elif _indoor_bg:
                # 2026-09-05 bgin: background_in previously skipped this lock
                # (only background_edit indoor had it) → soft near-copy interiors.
                if _vt_bg == "background_in" or _intensity_key_local(raw_intensity) == "light":
                    _dest = _bg_destination(
                        _BG_IN_ESCALATE_DESTINATIONS
                        if edit_boost > 0 and _vt_bg == "background_in"
                        else _BACKGROUND_FALLBACK_SCENES[
                            _intensity_key_local(raw_intensity)
                        ]["indoor"]
                    )
                    scene_lock = (
                        "AGGRESSIVE INDOOR SCENE REPLACE (grader-critical): MOVE the person "
                        f"to a DIFFERENT ROOM/BUILDING — {_dest}. Change wall colour, "
                        "architecture, furniture layout, and scene depth completely while "
                        "keeping face, pose, expression, clothing, and camera framing. "
                    )
                    background_requirement = (
                        "replace the background with a clearly distinct different indoor room/building"
                    )
                else:
                    # Lead with the exact scene geometry. The same constraint buried
                    # in the long base prompt still produced floor-to-ceiling windows
                    # and an exterior view on the first live post-patch sample.
                    scene_lock = (
                        "EXACT BACKGROUND LOCK (grader-critical): render one completely "
                        "enclosed WINDOWLESS library/archive room. Opaque solid walls "
                        "fill the whole backdrop, with ceiling lights, bookshelves or "
                        "cabinets, furniture, and visible interior room depth. Every "
                        "non-person pixel must belong to this enclosed interior; no "
                        "window, glass door, sky, street, foliage, exterior building, "
                        "or outdoor view. "
                    )
            prompt = (
                f"{scene_lock}"
                "DUAL REQUIREMENT (grader-critical): "
                f"{background_requirement} AND render the exact accessory; neither "
                "may be omitted. "
                "EXACT ACCESSORY LOCK (grader-critical): The person MUST be wearing "
                f"{acc}. Render that exact category, not a related substitute. "
                "The accessory must be obvious in the photo. "
                f"{prompt}"
            )
        compact_scene_prompt = False
        if (BGIN_COMPACT and acc and vt == "background_in"
                and model_type == "pulid_flux2"
                and not _preserves_indoor_context(variation_request)
                and _BG_DEST_CTX.get("dest")):
            compact = _background_in_compact_prompt(acc, _BG_DEST_CTX["dest"], edit_boost)
            if compact is not None:
                prompt = compact
                compact_scene_prompt = True
                logger.info(
                    "BgInCompactPrompt | chars=%d intensity=%s boost=%d dest=%s",
                    len(prompt), raw_intensity, edit_boost, _BG_DEST_CTX["dest"][:60],
                )
        if (BGOUT_COMPACT and acc and vt == "background_out"
                and model_type == "pulid_flux2"
                and method != "diffusion_bg_identity"
                and _BG_DEST_CTX.get("dest")):
            compact = _background_out_compact_prompt(
                acc, _BG_DEST_CTX["dest"], raw_intensity, edit_boost,
            )
            if compact is not None:
                prompt = compact
                compact_scene_prompt = True
                logger.info(
                    "BgOutCompactPrompt | chars=%d intensity=%s boost=%d dest=%s",
                    len(prompt), raw_intensity, edit_boost, _BG_DEST_CTX["dest"][:60],
                )
        compact_identity_prompt = False
        if (vt == "background_out" and method == "diffusion_bg_identity"
                and edit_boost < 0
                and model_type == "pulid_flux2"):
            compact = _background_out_identity_recovery_prompt(parsed, base_prompt)
            if compact is not None:
                prompt = compact
                compact_identity_prompt = True
                logger.info(
                    "BgOutIdentityPrompt | profile=compact_identity chars=%d intensity=%s",
                    len(prompt), raw_intensity,
                )
        chal = str(challenge_id or "default")
        gen_image = generator(
            pipe, base_image, prompt, resolved_intensity,
            var_type=var_type, guidance_scale=None,
            strength_scale=float(strength_scale),
        )
        if gen_image.size != base_image.size:
            gen_image = match_output_to_seed_size(gen_image, base_image)
        if plate_already_used(chal, gen_image):
            prompt = f"{prompt} Different unique {parsed.get('env') or 'scene'} variant."
            gen_image = generator(
                pipe, base_image, prompt, resolved_intensity,
                var_type=var_type, guidance_scale=None,
                strength_scale=float(strength_scale) * 1.08,
            )
            if gen_image.size != base_image.size:
                gen_image = match_output_to_seed_size(gen_image, base_image)
        register_bg_plate(chal, gen_image)
        total_eff = effective_strength(resolved_intensity, var_type) * float(strength_scale)
        edit_tag = "diffusion_bg_accessory"
        if compact_identity_prompt:
            edit_tag += "+compact_identity"
        if compact_scene_prompt:
            edit_tag += "+compact_scene"
        logger.info(
            "AccessoryBG %s intensity=%s env=%s accessory=%s strength_scale=%.3f",
            var_type, resolved_intensity, parsed.get("env"), accessory_key, strength_scale,
        )
    elif use_composite_bg:
        # Generate an intensity-aware plate, matte ORIGINAL subject (no accessory).
        base_prompt = _get_prompt_from_request(
            variation_request, var_type, raw_intensity,
            subject_gender=subject_gender,
            identity_boost=False,
            geometry_lock=True,
            parsed_request=parsed,
        )
        base_prompt = _apply_edit_boost(base_prompt, edit_boost, var_type)
        prompt = base_prompt
        chal = str(challenge_id or "default")
        plate = None
        for plate_try in range(3):
            try_prompt = (
                f"{prompt} Unique scene variant {plate_try + 1} "
                f"intensity={resolved_intensity}."
            )
            cand_plate = generator(
                pipe, base_image, try_prompt, resolved_intensity,
                var_type=var_type, guidance_scale=None,
                strength_scale=float(strength_scale) * (1.0 + 0.08 * plate_try),
            )
            if cand_plate.size != base_image.size:
                cand_plate = match_output_to_seed_size(cand_plate, base_image)
            if plate_already_used(chal, cand_plate):
                logger.info(
                    "CompositeBG plate duplicate for %s intensity=%s — regenerating",
                    var_type, resolved_intensity,
                )
                continue
            plate = cand_plate
            break
        if plate is None:
            plate = cand_plate
        register_bg_plate(chal, plate)
        gen_image = composite_subject_on_background(base_image, plate)
        # Do NOT paste_back original face — that recreates the white oval / kills the plate.
        total_eff = effective_strength(resolved_intensity, var_type) * float(strength_scale)
        edit_tag = "composite_background"
        logger.info(
            "CompositeBG %s intensity=%s strength_scale=%.3f steps=%d (matte+harmonize)",
            var_type, resolved_intensity, strength_scale, NUM_INFERENCE_STEPS,
        )
    elif do_sequential:
        logger.info(
            "Sequential combo %s → %s steps (step_scale=%.3f id_weight=%.2f steps=%d)",
            var_type, [c[0] for c in components], step_scale, id_w, NUM_INFERENCE_STEPS,
        )
        # A lighting step needs no resynthesis, and every diffusion pass costs
        # identity — the two-pass combos scored far below the single-pass ones.
        # The standalone lighting path already trusts this exact filter, so run
        # the lighting component through it and spend the model only on the step
        # that actually has to move geometry. It goes last, after the geometry
        # edit, so the model cannot partially undo it.
        cv_lighting = [
            c for c in components
            if CV_LIGHTING_IN_COMBO and "lighting" in c[0].lower()
        ]
        diffusion_steps = [c for c in components if c not in cv_lighting]

        # Each diffusion pass costs identity, and the cost is large. Since the
        # lighting component moved to the CV relight, lighting+pose runs a single
        # pass and averages 0.850 AdaFace, while pose+expression still runs two
        # and averages 0.562 — 0 of 8 through the gate. Collapse the remaining
        # two-pass case into one pass over the combined prompt so the face is
        # re-rendered once instead of twice.
        full_combo_pass = is_lighting_pose_combo(var_type) or (
            SINGLE_PASS_COMBO and len(diffusion_steps) >= 2
        )
        if full_combo_pass:
            logger.info(
                "Collapsing %d diffusion steps into one pass for %s "
                "with the full BOTH-attributes prompt",
                len(diffusion_steps), var_type,
            )
            generation_intensity = raw_intensity
            generation_resolved = resolved_intensity
            pose_combo = is_lighting_pose_combo(var_type)
            if pose_combo and edit_boost == 0:
                light_pose = any(
                    "pose" in comp_type.lower()
                    and _intensity_key_local(comp_int) == "light"
                    for comp_type, comp_int in components
                )
                companion_far = any(
                    "pose" not in comp_type.lower()
                    and _intensity_key_local(comp_int) == "far"
                    for comp_type, comp_int in components
                )
                if light_pose and not companion_far:
                    # Klein ignores numeric strength. Lighting+pose light-pose
                    # requests repeatedly landed below the visibility floor with
                    # high identity, so promote only that type's generation prompt.
                    # PE already over-rotates while missing expression and must keep
                    # the validator's light tier. QA/metadata remain validator-light.
                    generation_intensity = "+".join(
                        "medium" if "pose" in comp_type.lower() else comp_int
                        for comp_type, comp_int in components
                    )
                    _, generation_resolved = parse_intensity(generation_intensity)
                    logger.info(
                        "Pose-light first-pass prompt promotion type=%s %s->%s "
                        "(requested metadata and QA unchanged)",
                        var_type, raw_intensity, generation_intensity,
                    )
            prompt = _get_prompt_from_request(
                variation_request, var_type, generation_intensity,
                subject_gender=subject_gender,
                identity_boost=True, geometry_lock=True,
                parsed_request=parsed,
            )
            prompt = _apply_edit_boost(prompt, edit_boost, var_type)
            base_eff = effective_strength(generation_resolved, var_type)
            total_eff = base_eff * step_scale
            if is_lighting_pose_combo(var_type) and total_eff < 0.12:
                if model_type != "pulid_flux2":
                    raise RuntimeError(
                        f"lighting+pose mapper produced ineffective strength "
                        f"{total_eff:.4f} for {raw_intensity}"
                    )
                # Klein ignores numeric strength, so rejecting here only wastes
                # a retry that could recover identity. Clamp its bookkeeping /
                # reported scale to the mapper floor and run the prompt; other
                # backends retain the hard guard above.
                old_scale = step_scale
                step_scale = max(step_scale, 0.12 / max(base_eff, 1e-6))
                total_eff = base_eff * step_scale
                logger.warning(
                    "LP distilled retry scale floor %.3f->%.3f "
                    "effective_strength=%.4f",
                    old_scale, step_scale, total_eff,
                )
            generation_pipe = pipe
            if (pe_identity_reference is True and edit_boost < 0
                    and is_pose_expression_combo(var_type) and model_type == "pulid_flux2"):
                generation_pipe = _pe_identity_reference_pipe(pipe)
            current = generator(
                generation_pipe, current, prompt, generation_resolved,
                var_type=var_type, guidance_scale=None,
                strength_scale=float(step_scale),
            )
            diffusion_steps = []

        for i, (comp_type, comp_int) in enumerate(diffusion_steps):
            comp_req = _make_component_request(variation_request, comp_type, comp_int)
            _, _, comp_resolved = _get_type_and_intensity(comp_req)
            is_expr_step = "expression" in comp_type.lower()
            prompt = _get_prompt_from_request(
                comp_req, comp_type, comp_int,
                subject_gender=subject_gender,
                identity_boost=True, geometry_lock=True,
            )
            if is_expr_step and (
                is_lighting_expression_combo(var_type)
                or is_pose_expression_combo(var_type)
            ):
                expr_tier = _intensity_key_local(comp_int)
                prompt = _rewrite_combo_expression_wording(prompt, expr_tier)
                if is_lighting_expression_combo(var_type) and all(
                    _intensity_key_local(step_intensity) == "medium"
                    for _, step_intensity in components
                ):
                    # A live medium+medium first pass cleared the lighting gate but
                    # left the mouth and eyes seed-like (expression 0.0167/0.1200).
                    prompt = (
                        "MEDIUM EXPRESSION BOTH-GATE: show a clear natural closed-mouth "
                        "warm smile, with both mouth corners visibly raised, modest cheek "
                        "lift, and smiling eyes. The mouth and eyes must differ from the "
                        "seed, while preserving lip shape, face geometry, and identity. "
                        f"{prompt}"
                    )
                elif is_lighting_expression_combo(var_type) and expr_tier == "far":
                    # Sequential LE far previously used standalone expression_edit
                    # "PRONOUNCED laughing" which collapsed identity. Combos only.
                    prompt = (
                        "FAR EXPRESSION COMBO IDENTITY: show a clear closed-mouth "
                        "milder smile with slightly raised mouth corners and a hint "
                        "of smiling eyes; teeth hidden; do not open the mouth, laugh, "
                        "or invent teeth. Preserve lip shape, face geometry, and identity. "
                        f"{prompt}"
                    )
            prompt = _apply_edit_boost(
                prompt,
                edit_boost,
                var_type if is_lighting_expression_combo(var_type) else comp_type,
            )
            this_scale = step_scale * _SEQ_STEP_MULT[min(i, len(_SEQ_STEP_MULT) - 1)]
            if is_expr_step:
                this_scale = min(this_scale, step_scale * 0.28)
            eff = effective_strength(comp_resolved, comp_type, combo_component=True) * this_scale
            total_eff = eff
            logger.info(
                "SeqStep %d/%d %s scale=%.3f eff=%.4f",
                i + 1, len(diffusion_steps), comp_type, this_scale, eff,
            )
            current = generator(
                pipe, current, prompt, comp_resolved,
                var_type=comp_type, guidance_scale=None,
                strength_scale=float(this_scale), combo_component=True,
            )

        for comp_type, comp_int in cv_lighting:
            comp_req = _make_component_request(variation_request, comp_type, comp_int)
            _, _, comp_resolved = _get_type_and_intensity(comp_req)
            # Medium needs the base passes plus a warm directional boost: its
            # aggregate lighting delta could look high while the face still had
            # no legible key-light direction. Keep far at two base passes; three
            # produced the previously observed harsh blue/grey cast.
            # Light lighting+pose and exact light+light lighting+expression can
            # retain the companion edit and identity yet still read as a flat warm
            # cast. Give only those tiers one modest directional boost afterward.
            relight_passes = 3 if comp_resolved in ("light", "medium") else 2
            light_lp_boost = (
                is_lighting_pose_combo(var_type) and comp_resolved == "light"
            )
            le_lighting = is_lighting_expression_combo(var_type)
            if le_lighting:
                # 2026-09-04 FAIL_EDIT: LE needs a clear key/fill shift across tiers.
                le_boost_key = "medium" if comp_resolved == "light" else "far"
                le_boost_label = f"{le_boost_key}_warm+contrast"
            elif light_lp_boost:
                le_boost_label = "medium_warm"
            elif comp_resolved == "medium":
                le_boost_label = "far_warm"
            else:
                le_boost_label = "none"
            logger.info(
                "SeqStep %s via CV relight intensity=%s passes=%d "
                "directional_boost=%s (no diffusion — identity preserved)",
                comp_type, comp_resolved, relight_passes, le_boost_label,
            )
            # A single medium/far pass looked almost unchanged beside the seed
            # after geometry/expression synthesis. Two deterministic pixel-only
            # passes make lighting independently visible without another face
            # diffusion pass or identity drift. Far lighting+expression used to
            # receive three passes; two avoids the harsh blue/grey over-cast seen
            # in failed live samples while remaining unmistakable.
            for _ in range(relight_passes):
                current = relight_original(current, comp_resolved)
            if le_lighting:
                # Clearer key/fill for LE; keep expression mild (closed-mouth) via
                # prompt — only the lighting arm is strengthened here.
                current = relight_original(
                    current,
                    "medium" if comp_resolved == "light" else "far",
                    warm=True,
                )
                le_contrast = {
                    "light": 1.10,
                    "medium": 1.12,
                    "far": 1.16,
                }.get(comp_resolved, 1.12)
                current = ImageEnhance.Contrast(current).enhance(le_contrast)
            elif is_lighting_pose_combo(var_type) and comp_resolved == "far":
                # A scored far-lighting + medium-pose output preserved identity
                # and clearly changed pose, but its illumination read as a flat
                # cool cast. Add far-tier contrast without another diffusion pass.
                current = ImageEnhance.Contrast(current).enhance(1.18)
            if light_lp_boost:
                current = relight_original(current, "medium", warm=True)
            elif (not le_lighting) and comp_resolved == "medium":
                # Medium asks for a *directional* source and visible shadows.
                # A final warm far-profile pixel pass makes that direction
                # legible without spending another diffusion/identity pass.
                current = relight_original(current, "far", warm=True)

        gen_image = current
        if gen_image.size != base_image.size:
            gen_image = match_output_to_seed_size(gen_image, base_image)
        edit_tag = "diffusion_sequential"
    else:
        compact_face = None
        if (FACE_COMPACT and model_type == "pulid_flux2"
                and vt in ("pose_edit", "expression_edit")):
            compact_face = _single_face_compact_prompt(
                vt, resolved_intensity, variation_request,
                challenge_id=str(challenge_id or ""), edit_boost=edit_boost,
                subject_gender=subject_gender,
            )
        if compact_face:
            prompt = compact_face
            logger.info(
                "FaceCompactPrompt | type=%s tier=%s boost=%d chars=%d",
                vt, resolved_intensity, edit_boost, len(prompt),
            )
        else:
            prompt = _get_prompt_from_request(
                variation_request, var_type, raw_intensity,
                subject_gender=subject_gender,
                identity_boost=identity_boost or ("+" in str(var_type)),
                geometry_lock=geometry_lock or ("background" in vt),
                parsed_request=parsed,
            )
            prompt = _apply_edit_boost(prompt, edit_boost, var_type)
        far45 = False
        if (FAR_POSE_CANARY and not compact_face and vt == "pose_edit"
                and str(resolved_intensity).strip().lower() == "far"
                and (FAR_POSE_ALL or far_pose_canary_arm(challenge_id) == 1)):
            canary = prompt.replace(_FAR_POSE_OLD, _FAR_POSE_NEW).replace(
                "far pose intensity: a clearly visible 20–25 degree head turn",
                "far pose intensity: a clearly visible 45 degree head turn",
            )
            if canary != prompt:
                prompt = canary
                far45 = True
        light15 = False
        if (LIGHT_POSE_CANARY and not compact_face and vt == "pose_edit"
                and str(resolved_intensity).strip().lower() == "light"
                and (LIGHT_POSE_ALL or light_pose_canary_arm(challenge_id) == 1)):
            canary = prompt.replace(_LIGHT_POSE_OLD, _LIGHT_POSE_NEW).replace(
                "light pose intensity: a clearly visible 10–15 degree head turn",
                "light pose intensity: a clearly visible 15 degree head turn",
            )
            if canary != prompt:
                prompt = canary
                light15 = True
        total_eff = effective_strength(resolved_intensity, var_type) * float(strength_scale)
        logger.info(
            "GenSingle %s strength_scale=%.3f eff=%.4f steps=%d method=%s",
            var_type, strength_scale, total_eff, NUM_INFERENCE_STEPS, method,
        )
        gen_image = generator(
            pipe, base_image, prompt, resolved_intensity,
            var_type=var_type, guidance_scale=None,
            strength_scale=float(strength_scale),
        )
        edit_tag = (
            "diffusion_compactface" if compact_face
            else "diffusion_far45" if far45
            else "diffusion_light15" if light15
            else "diffusion"
        )

    # ---- Identity post: align (scale/pos only) + paste-back that never restores pose ----
    # Never overwrite a required accessory with original hair/head pixels.
    face_changing = is_face_changing_type(vt)
    if edit_tag not in ("cv_relight", "cv_screen", "composite_background"):
        if ALIGN_FACE and edit_tag.startswith("diffusion"):
            try:
                gen_image = align_face_to_reference(gen_image, base_image)
            except Exception as e:
                logger.warning("align_face_to_reference failed: %s", e)
        if USE_PASTEBACK and edit_tag.startswith("diffusion"):
            pre_paste = gen_image
            try:
                if face_changing:
                    # pose/expression present → NEVER full paste, regardless of accessory
                    gen_image = paste_back_face(
                        gen_image, base_image, feather_px=22, strength=0.30,
                        texture_only=True, var_type=vt,
                    )
                    edit_tag = f"{edit_tag}+texture"
                elif accessory_key or edit_tag.startswith("diffusion_bg_accessory"):
                    # 2026-09-06 midband: 0.88 innerface on BG_out/edit (and strong
                    # BG_in) locked face-copy → first ada ~0.80–0.86 → TooSimilarSkip.
                    # Softer first-pass for ALL pure BG; skip paste on TOO_SIMILAR
                    # escalate so SCENE REPLACE can land ~0.65–0.72.
                    _vt_bg = vt.strip().lower()
                    if is_pure_background(_vt_bg):
                        if edit_boost > 0:
                            # bgmid 20260908: escalate paste 0.40→0.55 — 0.40+nuclear
                            # dest still bipolar (0.55→0.00 / 0.33→0.86). Stronger face
                            # lock while CLEAR dest-swap aims mid ~0.65–0.74 not crash.
                            if _vt_bg == "background_edit":
                                _str, _feather = 0.55, 14
                                gen_image = paste_back_face(
                                    gen_image, base_image, feather_px=_feather, strength=_str,
                                    inner_face=True, var_type=vt,
                                )
                                edit_tag = f"{edit_tag}+innerface_bg_esc_mid"
                                logger.info(
                                    "BgEscalate mid-band paste type=%s strength=%.2f edit_boost=%s",
                                    _vt_bg, _str, edit_boost,
                                )
                            else:
                                edit_tag = f"{edit_tag}+no_innerface_bg_esc"
                                logger.info(
                                    "BgEscalate skip innerface paste type=%s edit_boost=%s",
                                    _vt_bg,
                                    edit_boost,
                                )
                        elif edit_boost < 0:
                            # crash 20260907: BG IdentityBlock ada~0.48-0.59 emptied slots.
                            # Stronger identity paste on recover (still milder scene prompt).
                            if _vt_bg == "background_out":
                                _str, _feather = 0.84, 16
                            elif _vt_bg == "background_in":
                                _str, _feather = 0.64, 14
                            else:
                                _str, _feather = 0.74, 14
                            gen_image = paste_back_face(
                                gen_image, base_image, feather_px=_feather, strength=_str,
                                inner_face=True, var_type=vt,
                            )
                            edit_tag = f"{edit_tag}+innerface_bg_id"
                            logger.info(
                                "BgIdentity innerface paste type=%s strength=%.2f edit_boost=%s",
                                _vt_bg, _str, edit_boost,
                            )
                        else:
                            # bgmid 20260908: BG_edit first paste 0.42→0.32 — 0.42 still
                            # landed ada 0.84–0.90 (tops high band) then HighAda empty.
                            # Lower paste so first ada aims ~0.65–0.74 without overshoot.
                            if _vt_bg == "background_in":
                                _str = 0.46
                            elif _vt_bg == "background_edit":
                                _str = 0.32
                            else:
                                _str = 0.50
                            gen_image = paste_back_face(
                                gen_image, base_image, feather_px=12, strength=_str,
                                inner_face=True, var_type=vt,
                            )
                            edit_tag = f"{edit_tag}+innerface_bg_stable"
                    else:
                        gen_image = paste_back_face(
                            gen_image, base_image, feather_px=16, strength=0.88,
                            inner_face=True, var_type=vt,
                        )
                        edit_tag = f"{edit_tag}+innerface"
                elif method in ("pasteback", "composite"):
                    gen_image = paste_back_face(
                        gen_image, base_image, feather_px=28, strength=0.85,
                        var_type=vt,
                    )
                    edit_tag = f"{edit_tag}+pasteback"
                else:
                    gen_image = paste_back_face(
                        gen_image, base_image, feather_px=28, strength=0.55,
                        var_type=vt,
                    )
                    edit_tag = f"{edit_tag}+pasteback"
            except Exception as e:
                logger.warning("paste_back_face failed: %s", e)
            # Ghost overlay: fall back to the un-pasted generation.  The
            # face-changing branch is texture-only (a global tone correction,
            # no original pixels), so shared facial edges are not an overlay and
            # must not undo the identity-preserving correction.
            try:
                from MIID.miner.face_ops import QA_GHOST_MAX, qa_halo_ghost
                qa = qa_halo_ghost(base_image, gen_image)
                # Overlay specifically: original facial edges at original positions
                # after the head turned. Do not use the contour-leak score here —
                # that would revert legitimate inner-face / texture pastes.
                overlay = float(qa.get("ghost_double", 0.0) or 0.0)
                if not face_changing and overlay > QA_GHOST_MAX:
                    logger.warning(
                        "Phase4QA | type=%s ghost=%.4f ghost_double=%.4f "
                        "action=reverted_to_generation",
                        var_type, float(qa.get("ghost", 0.0)), overlay,
                    )
                    gen_image = pre_paste
                    edit_tag = f"{edit_tag}+reverted"
            except Exception as e:
                logger.debug("pasteback ghost QA skipped: %s", e)

    if model_type == "pulid_flux2" and edit_tag.startswith("diffusion"):
        gen_image = _repair_far_le_lighting(
            base_image, gen_image, var_type, raw_intensity,
        )

    if gen_image.size != base_image.size:
        logger.warning(
            "Output size mismatch? seed_wh=%s out_wh=%s",
            base_image.size, gen_image.size,
        )
    if face_ref and edit_tag.startswith("diffusion"):
        edit_tag = f"{edit_tag}+faceref"
    return {
        "image": gen_image,
        "variation_type": var_type,
        "intensity": resolved_intensity,
        "raw_intensity": raw_intensity,
        "resolved_intensity": resolved_intensity,
        "strength_scale": float(strength_scale),
        "effective_strength": total_eff,
        "subject_gender": subject_gender,
        "sequential_combo": do_sequential if edit_tag.startswith("diffusion") else False,
        "id_weight": id_w,
        "edit_method": edit_tag,
        "accessory_key": accessory_key,
        "accessory_prompt": parsed.get("accessory_prompt"),
        "env": parsed.get("env"),
    }
