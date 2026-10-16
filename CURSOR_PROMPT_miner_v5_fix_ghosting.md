# Cursor task (v5): fix the overlay / ghosting on face-changing variations

Background compositing is now good (halo gone, clean hair edges, harmonized colour — keep it).
The remaining defect is a **translucent double-exposure ("overlay") and blur** on
`pose_edit+expression_edit`, `lighting_edit+expression_edit`, and some `background_edit` outputs:
the ORIGINAL frontal face appears as a semi-transparent mask floating over a head that the model
correctly turned. Evidence: `/home/miner_image/qa_challenge_1787036557_5Hb_pose_edit_expression_edit_pass1.png`
shows a ghost hairline, ghost eyebrows, and a hard-edged translucent patch down the cheek.

## Root cause (exact)

In `MIID/miner/generate_variations.py` L1906-1930 the paste-back branches are ordered wrongly:

```python
if accessory_key or edit_tag.startswith("diffusion_bg_accessory"):
    gen_image = paste_back_face(gen_image, base_image, feather_px=16,
                                strength=0.88, inner_face=True)      # ← FULL RGB PASTE
elif face_changing:
    gen_image = paste_back_face(gen_image, base_image, feather_px=22,
                                strength=0.30, texture_only=True)    # ← safe path, never reached
```

Two compounding problems:

1. **`accessory_key` is tested before `face_changing`.** Whenever the parser sets `accessory_key`, a
   pose/expression variation takes the accessory branch. That branch has `texture_only=False`, so in
   `face_ops.py::paste_back_face` it falls through to the final *"Full paste"* line
   `out = orig * a + ed * (1.0 - a)` at strength **0.88** — literally alpha-blending the original
   frontal face over the turned generated head. That is the ghost.
2. **The paste mask is built from the ORIGINAL image.** In `paste_back_face`,
   `det = detect_face(edited if texture_only else original)` — with `texture_only=False` the mask is
   positioned by the ORIGINAL frontal landmarks and then applied to a head at a different angle, so the
   patch lands misaligned and its boundary is visible.

A third, separate contributor to blur/scale drift:

3. **`align_face_to_reference` scales by inter-ocular distance**, which is yaw-dependent. When the head
   turns, eye separation foreshortens, so `s = rs/os_ > 1` and the aligner *enlarges* the turned head to
   match a frontal reference — adding resampling blur and a size mismatch that the paste then doubles.

## Fix

### 1. Reorder the branches — geometry safety always wins
In `generate_variations.py` L1906-1930, test `face_changing` **first**:

```python
if face_changing:
    # pose/expression present → NEVER full paste, regardless of accessory
    gen_image = paste_back_face(gen_image, base_image, feather_px=22,
                                strength=0.30, texture_only=True)
    edit_tag += "+texture"
elif accessory_key or edit_tag.startswith("diffusion_bg_accessory"):
    gen_image = paste_back_face(gen_image, base_image, feather_px=16,
                                strength=0.88, inner_face=True)
    edit_tag += "+innerface"
elif ...
```
`is_face_changing_type()` already returns True for any type containing "pose" or "expression", so combos
are covered.

### 2. Restrict accessory parsing to `background_edit`
Per `MIID/validator/image_variations.py` L719, the validator appends an accessory **only** to
`background_edit`. Make the parser return `accessory_key=None` for every other type so it can never
influence pose/expression handling. Log the parsed value to confirm.

### 3. Make full paste structurally impossible when geometry differs
In `face_ops.py::paste_back_face`:
- Always derive the mask from the **edited** image (`detect_face(edited)`), never from the original —
  the mask must follow the geometry it is being applied to.
- Add a yaw guard: estimate head yaw for `original` and `edited` from the 5-point landmarks (e.g. the
  horizontal offset of the nose relative to the eye midpoint, normalized by eye distance). If
  `|yaw_edited - yaw_original|` exceeds a small threshold, **force `texture_only=True`** and log
  `pasteback_downgraded=yaw_mismatch`. Blending two different head angles must be unreachable.
- Cap `strength` for any non-`texture_only` paste at ≤ 0.9 only when the yaw guard passes.

### 4. Fix the alignment scale reference
In `face_ops.py::align_face_to_reference`, replace inter-ocular distance with a yaw-invariant measure:
- Use the vertical distance from the eye midpoint to the mouth midpoint (largely unaffected by yaw), or
  the detected bbox **height**, as the scale reference.
- Clamp the scale factor to a narrow band (e.g. `0.9 ≤ s ≤ 1.1`); if the computed scale falls outside,
  skip alignment rather than resampling the whole frame (that resample is a blur source).
- Prefer `cv2.INTER_LANCZOS4` over `INTER_LINEAR` for the warp to reduce softening, and skip the warp
  entirely when `|s - 1| < 0.01` and the translation is sub-pixel.

### 5. Handle "accessory required AND face changes" correctly
If a request ever combines an accessory with a face-changing edit, do **not** fall back to full paste.
Use `texture_only=True` for colour/skin consistency and rely on the generation to carry both the pose
and the accessory. Identity comes from generation, not from pixel blending.

### 6. Extend the QA gate to catch this automatically
`qa_halo_ghost()` already exists in `face_ops.py`. Make the ghost metric explicitly detect double
structure — e.g. compare edge maps of the output against the original's edge map warped into place; a
strong correlation at the *original's* eyebrow/hairline positions when the head has turned means a
ghost. Reject the candidate and fall back to the un-pasted generation when the ghost metric exceeds its
threshold, and log `Phase4QA | ghost=… action=reverted_to_generation`.

## Acceptance criteria
- No translucent face overlay, doubled hairline/eyebrows, or visible patch boundary on any
  `pose_edit*`, `expression_edit*`, or combined variation.
- Requested pose/expression changes remain visible (do not fix ghosting by suppressing the edit).
- `background_edit` quality does not regress: no halo, clean hair edges, harmonized colour, accessory
  still rendered when required.
- Full RGB paste never runs when the edited head's yaw differs materially from the original's.
- AdaFace stays above the 0.65 floor; if a texture-only path drops identity slightly, that is acceptable
  — identity is a 1e-5 tiebreaker while the visible artifact costs primary `validation_score`.

## Suggested order
Fix 1 and 2 first — they are a few lines and should remove most of the ghosting immediately. Then 3 and
4 (structural guarantees), then 5 and 6.

## Combo-edit identity (2026-09-01, do not revert)
`lighting_edit+pose_edit` and `pose_edit+expression_edit` must use milder pose/expression/lighting than the matching single-edit. Combo far pose is ~28–36° three-quarter (not 45–50° near-profile); combo medium pose ~18–24°. Retry identity misses with lower strength / one milder tier before giving up. Never SUBMIT_BEST under AdaFace 0.60. Do not restore the old combo poses.
