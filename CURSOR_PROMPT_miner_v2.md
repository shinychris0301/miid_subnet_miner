# Cursor task (v2): make the SN54 (Yanez / MIID) face-variation miner actually earn

You are in the `MIID-subnet` repo. `neurons/miner.py` answers validator "Phase 4" image-variation
requests. It is **running right now** with this exact configuration:

```bash
export FLUX_DEVICE="cuda"
export MIID_MODEL=pulid_flux2            # black-forest-labs/FLUX.2-klein-4B
export MIID_INFERENCE_STEPS=36
export MIID_ID_WEIGHT=1.55
export MIID_ADAFACE_MIN=0.80
export MIID_SEQUENTIAL_COMBO=1
python3 neurons/miner.py --netuid 54 --subtensor.network finney \
  --subtensor.chain_endpoint wss://entrypoint-finney.opentensor.ai:443 \
  --wallet.name miner --wallet.hotkey yanez_hotkey --logging.debug --axon.port 8091
```

## What the request/response contract is
Given ONE base face photo (tightly-cropped ~1024×1024 ID/passport style; gender hinted by `_m_`/`_f_` in
the seed filename), return several **variations** — e.g. `pose_edit+expression_edit`,
`lighting_edit+expression_edit`, `lighting_edit+pose_edit`, `background_edit`, `screen_replay` — that must:
1. **Preserve identity** (validator scores face similarity; local gate = AdaFace ir_50/MS1MV2 cosine).
2. **Keep face geometry stable** — bbox deltas within `FACE_WIDTH/HEIGHT/ASPECT_DELTA_MAX=0.12`,
   `FACE_SIZE_DELTA_MAX=0.15` (`MIID/miner/ada_face_compare.py`).
3. **Apply ONLY the requested edit** — no hallucinated hats/caps/headphones/glasses/jewelry/head coverings;
   keep gender presentation unchanged.
4. **Look like a real, undistorted photo of the SAME person.**

## Confirmed defects (from code + runtime logs + output images)

- **D1 — No identity adapter.** `MIID/miner/models/pulid_flux2_model.py::generate()` runs
  `Flux2KleinPipeline` and its docstring says `id_weight` is **ignored** (Klein has no FaceID adapter).
  So `MIID_ID_WEIGHT=1.55` is a **no-op**. Identity currently relies on prompt text only → the whole face
  is re-synthesized → on pose/expr/lighting combos the face is **rescaled/re-framed** (size_delta up to
  0.40–0.51 → `REJECT_BOTH`) and identity drifts (AdaFace 0.4–0.7).
- **D2 — The strength/retry knob does nothing.** `effective_strength` maps only to `guidance_scale`, and
  FLUX.2 Klein is distilled → *"Guidance scale is ignored for step-wise distilled models"* (in logs).
  The retry loop lowers strength `0.28→0.20→0.15→0.11` for zero effect — pure wasted time.
- **D3 — No face paste-back / compositing.** `background_edit`/`lighting_edit`/`screen_replay` regenerate
  the whole face instead of keeping the original pixels → identity is a coin-flip and accessories get
  hallucinated (a cap on a woman, over-ear headphones on a man — both observed).
- **D4 — Scheduling wastes the budget.** `neurons/miner.py` `_difficulty_key` (~L640) orders **hard-first**
  and retries hard combos 3–4× (~100–200s each). Reliable earners (`background_edit`, `screen_replay`) run
  last and get skipped at the 1200s wall — some requests submit **0** variations.
- **D5 — Config is fighting itself.** `MIID_INFERENCE_STEPS=36` (default 24; code comment: "32–36 too slow
  for 1200s") + `MIID_SEQUENTIAL_COMBO=1` (2 passes per combo) makes each generation ~100s+, guaranteeing
  timeouts. `MIID_ADAFACE_MIN=0.80` raises the bar on the only variations that pass, cutting submissions.

## Implement these changes (priority order)

### Step 1 — Scheduling: guarantee coverage, high-yield first (biggest reward, least risk)
In `neurons/miner.py` Phase 4 loop (ordering ~L640–661, early-stop ~L697, retry-cap ~L930–985):
- Do **one first attempt for EVERY requested variation before ANY retries**, ordered **easy/high-yield
  first**: `background_edit`, `screen_replay`, pure `lighting_edit`, then combos. Bank submissions early.
- Reserve `MIID_ENCRYPT_RESERVE_SECONDS` (105s) plus estimated generation time for each not-yet-attempted
  variation, so retries can never starve an un-attempted type. No request should submit 0 while time
  remained.
- Cap retries: `MIID_MAX_RETRIES_PER_VAR` (default 1). A retry is only allowed if it will change the
  outcome (see Step 3).

### Step 2 — Edit the original instead of resynthesizing it (biggest identity/geometry win)
Add `MIID/miner/face_ops.py`. Reuse the MTCNN aligner already loaded inside
`MIID/miner/ada_face_compare.py` (gives a face bbox + 5-point landmarks; `opencv-python` is installed).
Provide:
- `detect_face(img) -> {bbox, landmarks5, ok}`
- `head_mask(img, bbox, landmarks5)` — feathered mask over face+hair+neck (convex hull/ellipse + dilate +
  Gaussian-blur alpha edge).
- `align_face_to_reference(out_img, ref_img)` — `cv2.estimateAffinePartial2D` from OUTPUT landmarks →
  REFERENCE landmarks; warp output so the face sits at the SAME scale/position as the original (kills
  geometry deltas).
- `paste_back_face(edited_img, original_img, feather_px)` — composite the ORIGINAL face/head region back
  onto the edited image with feathered alpha + color match (`cv2.seamlessClone` or mean/std match).

Then route by edit type in `MIID/miner/generate_variations.py` (`generate_single_variation` dispatch):
- **`background_edit`:** keep the ORIGINAL subject pixels; only change background (composite masked subject
  onto a new background plate). If FLUX still makes the plate, `paste_back_face` the full subject so no
  accessory can appear on the head. Target AdaFace ≥ 0.90.
- **`lighting_edit` (pure):** relight the ORIGINAL pixels (gamma / color temperature / soft directional
  shading via the head mask). No full regeneration.
- **`screen_replay`:** apply the screen/moiré/perspective/border effect as a filter over the ORIGINAL.
- **`pose_edit`/`expression_edit`/combos:** after generation, ALWAYS `align_face_to_reference`, then a
  PARTIAL `paste_back_face` tuned to keep identity while leaving the requested pose/expression visible.
  Optional higher-quality path behind `MIID_REENACT=1`: drive the ORIGINAL face with LivePortrait
  (fallback to the paste-back path when weights are absent).

### Step 3 — Make retries meaningful; stop the no-op reroll
In `neurons/miner.py` retry logic:
- Remove "lower strength/guidance on retry" as the strategy (it does nothing on Klein).
- A retry must change something that moves AdaFace: new seed AND stronger paste-back/align, OR switch
  method (diffusion → composite). If attempt 0 AdaFace `< type_min_sim - 0.08` and the type is
  compositable, jump straight to the composite/paste-back path instead of rerolling.

### Step 4 — Prompt adherence / no hallucinated accessories
In `generate_variations.py` prompt builders (`_get_prompt_from_request`, `_gender_safe_edit_spec`,
`_accessory_gender_clause`, `_background_blend_clause`):
- Apply ONLY the requested `type`/`intensity`/`description`/`detail`.
- Hard negatives: never add/remove hats, caps, headphones, glasses, earrings, necklaces, scarves, or any
  head covering unless explicitly requested; keep existing accessories and gender presentation unchanged.

### Step 5 — Fix the config handling so the running env stops fighting itself
- Clamp/auto-tune `MIID_INFERENCE_STEPS`: for the distilled `pulid_flux2` path default to ~20–24 and cap
  so `steps × est_seconds_per_step × n_variations` fits the request timeout with the encrypt reserve.
  Log a warning if the configured value can't fit the budget.
- `MIID_ID_WEIGHT`: either (a) implement a REAL identity path (IP-Adapter-FaceID / true PuLID) that
  consumes it, or (b) log once that it is ignored on Klein so it stops looking effective. Do not pretend.
- `MIID_ADAFACE_MIN`: keep it as the per-type FLOOR but do not blanket-raise the easy types above what
  they can reliably hit; keep `MIID_ADAFACE_MIN_COMBO` separate. After Step 2, easy types should clear
  0.90 anyway.

## Acceptance criteria
- Every compositable request type (`background_edit`/`lighting_edit`/`screen_replay`) submits ~always, at
  AdaFace ≥ 0.90; combos materially higher and within geometry gates (no `REJECT_BOTH` rescales).
- No request returns 0 submissions when wall time remained.
- No unrequested accessories/head coverings in outputs.
- Drop-in: don't break `image_generator.generate_one_variation`, `generate_single_variation`, the S3
  upload path, or `drand` encryption. Each step must stay runnable.
- For QA, also save an `original | candidate` side-by-side next to the existing `/home/miner_image`
  archive.

## New env flags (default safe)
`MIID_USE_PASTEBACK=1`, `MIID_ALIGN_FACE=1`, `MIID_COMPOSITE_BACKGROUND=1`, `MIID_REENACT=0`,
`MIID_MAX_RETRIES_PER_VAR=1`, `MIID_FIRST_PASS_ROUND_ROBIN=1`.

Start with Step 1 (scheduling) and Step 2 for background/lighting/screen_replay — those alone should turn
consistent 0–1 submissions into 3–5 solid ones. Keep each commit runnable.

## Recommended runtime config after these changes
```bash
export MIID_MODEL=pulid_flux2
export MIID_INFERENCE_STEPS=22          # was 36 — too slow for the 1200s budget
# MIID_ID_WEIGHT left unset — ignored by Klein until a real FaceID path exists
export MIID_ADAFACE_MIN=0.78            # per-type floor; combos stay at 0.80 via MIID_ADAFACE_MIN_COMBO
export MIID_SEQUENTIAL_COMBO=1
export MIID_USE_PASTEBACK=1
export MIID_ALIGN_FACE=1
export MIID_COMPOSITE_BACKGROUND=1
export MIID_MAX_RETRIES_PER_VAR=1
export MIID_FIRST_PASS_ROUND_ROBIN=1
```

## Combo-edit identity (2026-09-01, do not revert)
`lighting_edit+pose_edit` and `pose_edit+expression_edit` must use milder pose/expression/lighting than the matching single-edit. Combo far pose is ~28–36° three-quarter (not 45–50° near-profile); combo medium pose ~18–24°. Retry identity misses with lower strength / one milder tier before giving up. Never SUBMIT_BEST under AdaFace 0.60. Do not restore the old combo poses.
