# Cursor task: fix the SN54 (Yanez / MIID) face-variation miner — identity, geometry, prompt-adherence, scheduling

You are working in the `MIID-subnet` repo. This miner answers validator "Phase 4" image-variation
requests: given ONE base face photo (a tightly-cropped 1024×1024 ID/passport-style image, gender hinted
by `_m_` / `_f_` in the filename), it must return several **variations** (e.g. `pose_edit+expression_edit`,
`lighting_edit+expression_edit`, `lighting_edit+pose_edit`, `background_edit`, `screen_replay`) that:

1. **Preserve the person's identity** — the validator scores face similarity. The miner self-checks with
   AdaFace (ir_50, MS1MV2) cosine similarity; submit gate is `MIID_ADAFACE_MIN=0.78` (single) /
   `0.80` (combined edits).
2. **Keep face geometry stable** — face bounding-box deltas must satisfy
   `FACE_WIDTH/HEIGHT/ASPECT_DELTA_MAX = 0.12` and `FACE_SIZE_DELTA_MAX = 0.15`
   (see `MIID/miner/ada_face_compare.py`).
3. **Apply EXACTLY the requested edit and nothing else** — no hallucinated accessories
   (hats, caps, headphones, glasses, jewelry, head coverings). No gender-inappropriate accessories.
4. **Not distort the face** — output must look like a real, undistorted photo of the SAME person.

## Root causes to fix (confirmed from logs + code + output images)

**RC1 — There is no identity adapter.** `MIID/miner/models/pulid_flux2_model.py` uses
`black-forest-labs/FLUX.2-klein-4B` via `Flux2KleinPipeline`. The docstring in `generate()` states the
FaceID/`id_weight` is IGNORED (Klein has no FaceID adapter). Identity is currently "hoped for" via prompt
text only. Result: every edit re-synthesizes the whole face; on pose/expression/lighting combos the model
re-frames and **rescales** the face (size_delta up to 0.40–0.51 → `REJECT_BOTH`) and drifts identity
(AdaFace 0.4–0.7).

**RC2 — The strength/retry knob is a NO-OP on this model.** The only knob mapped from
`effective_strength` is `guidance_scale`, but FLUX.2 Klein is step-distilled, so guidance is ignored
("Guidance scale ... is ignored for step-wise distilled models" appears in logs). Therefore the retry loop
that lowers strength `0.28→0.20→0.15→0.11` does nothing except reroll a random seed — wasted minutes,
random AdaFace. This is the "repetitive generation that doesn't improve anything."

**RC3 — No face compositing / pasteback.** Background and lighting edits regenerate the whole face
instead of keeping the original face pixels. This is why identity is a coin-flip and why accessories get
hallucinated onto the head.

**RC4 — Scheduling burns the time budget on the hardest, lowest-yield variations first.**
`neurons/miner.py` `_difficulty_key` orders "hard-first" and allows 3–4 retries per hard combo (~100–200s
each). One request can spend ~800s on a variation that can never pass, then hit the 1200s wall before the
reliable earners (`background_edit`, `screen_replay`) ever run. Some requests submitted **0** variations
for exactly this reason.

**RC5 — Prompt adherence.** Even passing outputs add unrequested accessories (a cap on a woman; over-ear
headphones on a man). The validator penalizes this.

---

## Implement the following changes

### 1. New module `MIID/miner/face_ops.py` — identity-preserving compositing utilities
Reuse the MTCNN aligner already loaded by `MIID/miner/ada_face_compare.py` (it exposes 5-point landmarks
and an aligned 112×112 crop). Add:
- `detect_face(img) -> {bbox, landmarks5, ok}` — wraps AdaFace's `face_alignment` MTCNN. Return `ok=False`
  gracefully if no face.
- `head_mask(img, bbox, landmarks5) -> np.ndarray` — soft (feathered) mask covering face+hair+neck.
  Use OpenCV (`opencv-python` is installed). A convex-hull/ellipse around landmarks + dilation is fine;
  feather with Gaussian blur on the alpha edge.
- `align_face_to_reference(out_img, ref_img) -> Image` — estimate a similarity transform
  (scale+rotation+translation) mapping the OUTPUT face landmarks onto the REFERENCE face landmarks
  (`cv2.estimateAffinePartial2D`), warp the output so the face sits at the SAME scale/position as the
  original. This directly kills the width/height/aspect/size geometry deltas.
- `paste_back_face(edited_img, original_img, feather_px=…) -> Image` — composite the ORIGINAL face/head
  region (via `head_mask`) back onto the edited image, with feathered alpha and simple color matching
  (match mean/std of a skin patch, or seamlessClone). Guarantees AdaFace ≈ original for edits that must
  not touch the face.

### 2. Rework the generators to EDIT the original, not resynthesize it
In `MIID/miner/generate_variations.py` (`generate_single_variation` / the per-type dispatch), route by
edit type:

- **`background_edit` (pure):** DO NOT run the face through diffusion. Generate/choose a new background,
  then composite the masked ORIGINAL subject on top (`head_mask` extended to shoulders) with feathering.
  If you keep using FLUX.2 for the background plate, still `paste_back_face` (full subject) so identity ≈
  original and NO accessories can appear on the head. Target AdaFace ≥ 0.90 reliably.
- **`lighting_edit` (pure):** apply lighting to ORIGINAL pixels (gamma / color-temperature / soft
  directional shading via the head mask), NOT a full regeneration. Keep face landmarks fixed.
- **`screen_replay`:** apply the screen/moiré/perspective/border effect as an image filter over the
  ORIGINAL, not a resynthesis.
- **`pose_edit` / `expression_edit` / combos:** these genuinely move the face. Two acceptable paths:
  - Preferred: drive the ORIGINAL face with a reenactment model (e.g. LivePortrait) for small
    pose/expression deltas — far higher identity than FLUX synthesis. Gate behind an env flag if the
    weight isn't present, and fall back to the path below.
  - Fallback (keep FLUX.2): after generation, ALWAYS run `align_face_to_reference` (fix geometry) and a
    PARTIAL `paste_back_face` at a blend that preserves identity while leaving the requested pose/expression
    visible (e.g. keep generated eyes/mouth region for expression, paste back the rest). Tune blend so
    AdaFace clears the floor with margin.

### 3. Kill the no-op retry loop; make retries actually change the outcome
In `neurons/miner.py` Phase 4 retry logic (retry capping ~L930–985, abandon-on-worse ~L1120–1135):
- Stop lowering `strength_scale`/guidance as the retry strategy — it does nothing on the distilled model.
- A retry must change something that MOVES AdaFace: new seed AND a stronger pasteback/alignment blend,
  OR switch method (diffusion → composite). If `attempt 0` AdaFace is far below the floor
  (e.g. `< type_min_sim - 0.08`) and the edit type supports pasteback, jump straight to the composite path
  instead of rerolling.
- Cap retries per variation to a small number (≤1–2) and enforce a hard wall-clock budget per variation.

### 4. Guarantee coverage: first-pass round-robin, high-yield first
In `neurons/miner.py` (ordering ~L640–661, early-stop ~L697):
- Replace "hard-first, retry-heavy" with: **one first attempt for EVERY requested variation before ANY
  retries**, ordered EASY/high-yield first (`background_edit`, `screen_replay`, pure `lighting_edit`), so
  submissions are banked early. Spend leftover time retrying the hard combos.
- Always reserve `MIID_ENCRYPT_RESERVE_SECONDS` (105s) + per-remaining-variation generation time so the
  loop never starves the reliable earners. Never let one variation consume more than a fair share of the
  remaining budget.
- Consider fewer diffusion steps for the diffusion path (the model is distilled — 4–8 steps may match
  quality) to fit more first-passes in budget.

### 5. Prompt adherence / no hallucinated accessories
In the prompt builders in `generate_variations.py` (`_get_prompt_from_request`, `_gender_safe_edit_spec`,
`_accessory_gender_clause`, `_background_blend_clause`):
- Parse the validator's `type` / `intensity` / `description` / `detail` and apply ONLY that edit.
- Add hard negative constraints: do NOT add or remove hats, caps, headphones, glasses, earrings,
  necklaces, scarves, or any head covering unless the request explicitly asks for it; keep existing
  accessories unchanged; keep gender presentation unchanged.
- If the request DOES specify an attribute (e.g. a head covering), apply it only in a
  gender/context-appropriate way, and only when requested.

### 6. Local validation gate before submit (extend, don't weaken)
Keep the AdaFace + geometry gate. Additionally:
- After building each candidate, log the montage (original | candidate) — you already archive to
  `/home/miner_image`; also save an original-vs-output side-by-side for quick visual QA.
- Prefer the highest-AdaFace **passing** candidate; if none passes, prefer the composite/pasteback result
  (identity-safe) over a low-identity resynthesis.

## Acceptance criteria
- Per request, the miner submits a variation for **every** requested type that is compositable
  (background/lighting/screen_replay should approach a ~100% submit rate; combos materially higher than now).
- No request returns 0 submissions when time remained (the "banked easy wins first" rule prevents this).
- `background_edit` / `lighting_edit` / `screen_replay` AdaFace ≥ 0.90 typically; combos clear their floor.
- Geometry deltas for all submitted variations are within the gates (no `REJECT_BOTH` from rescaling).
- No unrequested accessories/head coverings appear in outputs.
- Keep it a drop-in change to the existing entry points (`image_generator.generate_one_variation`,
  `generate_variations.generate_single_variation`); do not break the S3 submission path or `drand`
  encryption.

## Env flags to add (default safe)
- `MIID_USE_PASTEBACK=1`, `MIID_ALIGN_FACE=1`, `MIID_COMPOSITE_BACKGROUND=1`,
  `MIID_REENACT=0` (LivePortrait path, off unless weights present),
  `MIID_MAX_RETRIES_PER_VAR=1`, `MIID_FIRST_PASS_ROUND_ROBIN=1`.

Work incrementally and keep each step runnable. Start with #4 (scheduling — biggest reward impact for least
risk) and #1–#2 for `background_edit`/`lighting_edit`/`screen_replay` (biggest identity/geometry win), then
#3 and #5.

## Combo-edit identity (2026-09-01, do not revert)
`lighting_edit+pose_edit` and `pose_edit+expression_edit` must use milder pose/expression/lighting than the matching single-edit. Combo far pose is ~28–36° three-quarter (not 45–50° near-profile); combo medium pose ~18–24°. Retry identity misses with lower strength / one milder tier before giving up. Never SUBMIT_BEST under AdaFace 0.60. Do not restore the old combo poses.
