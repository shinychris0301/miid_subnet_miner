# Cursor task (v3): fix the VISUAL QUALITY of the SN54 miner's composited variations

You are in the `MIID-subnet` repo. A previous pass (v2) fixed scheduling and identity: the miner now
submits 3–6 variations per request and AdaFace scores are high (0.84–1.00). **That part is working — do
not regress it.**

The new problem is that the images are visually broken, so validator scores are still low. The identity
metric is passing for the wrong reason: the pipeline is literally pasting original pixels through a
crude geometric mask, which (a) leaves obvious compositing artifacts and (b) erases the edit that was
actually requested.

## Verified defects (confirmed by reading the code AND inspecting `/home/miner_image` runs 448–455)

**D1 — The subject mask is two hand-drawn ellipses, not a segmentation.**
`MIID/miner/face_ops.py::composite_subject_on_background` (L241) builds alpha from
`head_mask()` (L75, `cv2.ellipse` + dilated 5-point convex hull) unioned with a second body
`cv2.ellipse` (L265). Consequence, clearly visible in output:
- The ORIGINAL near-white studio background is retained *inside* the ellipse, so every
  `background_edit` shows a **white halo / oval "egg" vignette** around the head and shoulders, with the
  new background only appearing outside the oval.
- In `changed_449_0_background_edit.png` (AdaFace 1.0000) the oval boundary is unmistakable.
- Real hair strands, ear edges, and shoulder lines are cut by the ellipse instead of followed.

**D2 — Paste-back erases the requested edit and creates ghosting.**
`paste_back_face` (L183) alpha-blends the ORIGINAL face over a differently-posed generated face
(`pb_strength` 0.55–1.0, `generate_variations.py` L1785–1802). Consequence:
- `pose_edit` outputs show **no pose change at all** — the head is still perfectly frontal
  (`changed_455_3_lighting_edit_pose_edit.png`, `changed_455_5_pose_edit_expression_edit.png`).
  The miner is answering "change the pose" with "here is the original pose."
- Where the two faces don't align, the blend produces **double edges and a soft/blurry ghost** around
  hair, ears and jaw.
- So identity passes while prompt-adherence fails. That is a net loss on the validator's score.

**D3 — AdaFace 1.0000 is a failure signal, not a win.**
Run 449 `background_edit` logged `adaface=1.0000` with all four geometry deltas `0.0000`. That means the
face region is bit-identical to the input. The current gate treats this as the best possible result; it
should be treated as "no edit was applied" for any type whose face must change, and for background
edits it still demands a seamless composite.

**D4 — Variations of the same type are near-duplicates and ignore intensity.**
Measured pixel diff between the two `background_edit` outputs in the same request:
50–84% of pixels are **bit-identical** (run 454: 83.5%, run 455: 75.3%). In run 455 the requested
intensities were `light` and `far`, yet both scored exactly `adaface=0.9440` with identical geometry
deltas (`0.0001 / 0.0277 / 0.0270 / 0.0277`) — the intensity had no effect on the composite. Submitting
two near-identical images for two different requests invites a duplicate penalty.

**D5 — No lighting/color harmonization.**
The pasted subject keeps its original studio lighting regardless of the new background, so even where
the matte is clean the result reads as a cutout rather than a photograph.

## Implement the following

### Step 1 — Replace the ellipse mask with real segmentation + alpha matting (fixes D1)
In `MIID/miner/face_ops.py`:
- Add `subject_alpha(img) -> np.ndarray` returning a genuine soft alpha for the whole person
  (hair, ears, shoulders, clothing). Use a real matting/segmentation model rather than geometry.
  Acceptable approaches, in order of preference: a portrait matting model (MODNet / RVM), `rembg`
  (u2net / `u2net_human_seg`), a BiSeNet face-parsing model, or SAM with a face-derived prompt. Gate
  the choice behind `MIID_MATTING_BACKEND` and cache the loaded model like the other pipelines.
- Refine the boundary: build a trimap from the coarse mask (erode = FG, dilate = BG, band = unknown)
  and refine with guided-filter matting (`cv2.ximgproc.guidedFilter`) or closed-form matting, so
  individual hair strands survive.
- **Foreground color decontamination — this is what kills the white halo.** The seed background is
  near-white, so edge pixels are a mix of subject and white. After matting, recover true foreground
  colour with `F = (I - (1 - a) * B) / max(a, eps)` where `B` is the estimated original background
  colour (sample the seed's corner/border region), then composite `F * a + newBG * (1 - a)`. Do not
  composite the raw original pixels — that is what carries the white fringe.
- Keep `head_mask()` only for face-local operations; stop using ellipses for subject compositing.

### Step 2 — Harmonize the subject to the new background (fixes D5)
Add `harmonize_subject(subject_rgb, alpha, background_rgb)`: match the subject's colour temperature and
luminance distribution to the new plate (reinhard-style mean/std transfer in LAB restricted to the
alpha>0.5 region, plus a mild directional shading term consistent with the plate's bright side). Apply
it before the final composite. Preserve identity — do not touch geometry.

### Step 3 — Stop erasing the requested edit; add an "edit-applied" gate (fixes D2 + D3)
This is the most important behavioural change.
- **Do not blanket paste-back on `pose_edit` / `expression_edit` and their combos.** For those types
  the face is *supposed* to change. Restrict paste-back to skin texture/colour correction only, and
  never let it restore the original geometry.
- Preferred path for pose/expression: reenact the ORIGINAL face with LivePortrait (or equivalent),
  behind `MIID_REENACT=1`, so pose/expression genuinely change while identity comes from the original
  pixels. Fall back to diffusion + geometric alignment when weights are absent.
- Always run `align_face_to_reference` for scale/position, but align only — do not overwrite the
  generated pose.
- Add `edit_applied_score(original, candidate, var_type) -> float` in `face_ops.py` and gate on it
  alongside AdaFace:
  - `pose_edit`: measure head yaw/pitch change from landmarks; require a minimum change that scales
    with intensity (light < medium < far).
  - `expression_edit`: measure mouth/eye aperture and mouth-corner delta; require a minimum change.
  - `lighting_edit`: require a measurable luminance/colour-temperature change in the face region.
  - `background_edit`: require the background region to have changed substantially AND the subject
    region to be preserved.
- **Reject when `edit_applied_score` is below its floor, even if AdaFace is high.** Treat
  `adaface >= 0.999` on a face-changing type as an automatic `NO_EDIT_APPLIED` rejection.
- Log both numbers on the existing `Phase4Eval` line: `adaface=… edit_applied=… decision=…`.

### Step 4 — Make intensity real and stop near-duplicates (fixes D4)
- In the composite path, `intensity` must change the output: pick a background whose scene/depth/blur
  matches the requested distance (`light` = close/subtle change, `far` = clearly different scene), and
  scale relight strength with intensity. Assert in code that two different intensities cannot select
  the same background plate.
- Before submitting, compare each candidate against already-submitted candidates for the same request:
  if SSIM is above a threshold (or bit-identical pixel share exceeds ~40% outside the subject), pick a
  different background/seed and regenerate.
- Maintain a per-request set of used background plates so two `background_edit` requests never reuse one.

### Step 5 — Automatic visual QA so this cannot regress silently
- Extend the existing `/home/miner_image` archive: for every submitted variation also save the
  `original | candidate` side-by-side (`side_by_side` already exists at L374).
- Add cheap artifact metrics logged per variation:
  - **halo**: in a band around the alpha boundary, measure how many pixels match the ORIGINAL
    background colour rather than the new plate or the subject — must be near zero.
  - **ghosting**: double-edge/gradient-doubling response around the head contour — must be near zero.
  - Log as `Phase4QA | type=… halo=… ghost=… edit_applied=… adaface=…`.
- Fail the candidate if halo or ghosting exceed their thresholds.

## Acceptance criteria
- No visible oval seam, white fringe, or cutout halo in any `background_edit`; hair edges look natural
  against the new plate.
- `pose_edit` outputs show a measurable, visible pose change vs the original (and expression edits a
  visible expression change) while AdaFace stays above its floor. No double edges or blur.
- No submitted variation has `adaface >= 0.999` on a face-changing type.
- Two `background_edit` variations in one request use different backgrounds and are not near-duplicates.
- Composited subjects match the new background's lighting/colour — they read as photographs, not cutouts.
- Scheduling and submission counts from v2 are preserved (3–6 submissions/request, no request returns 0
  while time remained), and the S3 + drand path is untouched.

## New env flags (default safe)
`MIID_MATTING_BACKEND=modnet|rembg|bisenet|sam`, `MIID_MATTE_REFINE=1`, `MIID_DECONTAMINATE_FG=1`,
`MIID_HARMONIZE=1`, `MIID_EDIT_APPLIED_GATE=1`, `MIID_REENACT=0`, `MIID_DEDUPE_VARIATIONS=1`,
`MIID_QA_METRICS=1`.

Order of work: Step 1 and Step 2 first (they fix the most visible damage and touch only the composite
path), then Step 3 (biggest score impact but needs care), then Steps 4–5. Keep each commit runnable and
verify against the archived seeds in `/home/miner_image` before relying on live validator traffic.

## Combo-edit identity (2026-09-01, do not revert)
`lighting_edit+pose_edit` and `pose_edit+expression_edit` must use milder pose/expression/lighting than the matching single-edit. Combo far pose is ~28–36° three-quarter (not 45–50° near-profile); combo medium pose ~18–24°. Retry identity misses with lower strength / one milder tier before giving up. Never SUBMIT_BEST under AdaFace 0.60. Do not restore the old combo poses.
