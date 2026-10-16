# Cursor task (v4): re-prioritize the SN54 miner for the metric the validator ACTUALLY scores

You are in the `MIID-subnet` repo. Previous passes fixed scheduling (v2) and started fixing composite
quality (v3). Identity (AdaFace) is now high — **but the miner is optimizing the wrong objective.**
This task re-points the pipeline at the validator's real reward function.

**Everything below is derived from this repo's own validator code. Read these before changing anything:**
`MIID/validator/reward.py` and `MIID/validator/image_variations.py`.

---

## Ground truth: how the validator scores (do not guess — this is from the code)

**Reward split** (`reward.py` L44-50): miners get ~35% of emissions; of that **KAV (these images) = 10%**
and **UAV (reputation) = 90%**. So image quality drives only ~3.5% of subnet emissions. Optimize it, but
do not expect it alone to move rewards.

**KAV score formula** (`reward.py` L599):
```
rewards[i] = avg_validation_score_norm + avg_identity_preservation * 1e-5
```
- **Primary = `validation_score`**, an integer **0–5** from an external grading API, normalized ÷5.
  This measures *compliance with the requested variation* and image quality.
- **Identity preservation is a tiebreaker weighted 1e-5.** It is worth essentially nothing as score.
- **Identity only needs ≥ 0.6** to qualify (`quality_threshold`, default 0.6 — `reward.py` L620).
- **Missing submissions count as `validation_score=0` AND `identity=0`**, averaged over ALL requested
  types (`reward.py` L565-585). Skipping is the most expensive possible action.
- The grader may score **one randomly sampled variation** per miner (`score_sampled_only`, L536), so
  every variation must be good — consistency beats excellence in a few.
- Only the **top 50** miners with `avg_identity_preservation >= 0.6` receive rewards; below that, ~0.

**Mandatory accessory on every `background_edit`** (`image_variations.py` L719):
```python
if var_type == "background_edit":
    accessory = select_random_accessory()
    description = f"{description}. {accessory['description']}"
    detail = f"{detail}. Additionally, include: {accessory['detail']}"
```
Weights (`ACCESSORY_TYPES`, L175): **65% religious head covering** (hijab / turban / kippah / taqiyah,
spec says *"appropriate to subject"*), 10% brim hat (not baseball), 10% knit/winter hat, 5% bandana,
5% baseball cap, 5% headphones (headphones get a randomized style/colour/material detail string).

**Background environment semantics** (`BACKGROUND_ENVIRONMENT_TYPES`, L98): 70% indoor / 30% outdoor.
- indoor `light`: same indoor context, subtle wall/bokeh/texture change
- indoor `medium`: a different plausible indoor environment
- indoor `far`: clearly different indoor setting with distinct depth — **must stay fully indoors, no
  outdoor elements**
- outdoor `light` / `medium` / `far`: analogous, staying outdoors

---

## The core defect this task fixes

The v2/v3 composite path pastes the **original** subject onto a new background. Since every
`background_edit` request demands an accessory, **the composite deletes the very thing being graded.**
Current outputs show AdaFace 0.94–1.00 with no accessory present — near-maximal score on a 1e-5
tiebreaker, near-zero on the primary metric.

The miner also gates submissions at `MIID_ADAFACE_MIN=0.78/0.80` while the validator's floor is **0.6**,
so it throws away submissions that would have scored, and a skipped variation scores 0 on *both* metrics.

**New priority order: (1) apply the requested edit faithfully, (2) keep it visually clean, (3) keep
AdaFace above ~0.65. Never sacrifice (1) for (3).**

---

## Implement

### Step 1 — Parse and honour the full request (highest impact)
The validator sends `type`, `intensity`, `description`, and `detail`. `detail` carries the accessory and
the environment spec. Currently the composite path ignores them.
- Add a request parser that extracts: variation type(s), intensity, **required accessory** (match against
  the `ACCESSORY_TYPES` keys/detail text), and **indoor vs outdoor** + intensity semantics.
- Log the parsed requirements per variation so compliance is auditable:
  `Phase4Req | type=… intensity=… accessory=… env=indoor/outdoor`.

### Step 2 — Render the required accessory, gender-appropriately (fixes the biggest score leak)
- Every `background_edit` output MUST show the requested accessory.
- Use the seed filename `_m_` / `_f_` hint (already available as `subject_gender`) to choose an
  appropriate variant when the request is generic: for `religious_head_covering`, prefer
  turban / taqiyah / kippah for male subjects and hijab / headscarf for female subjects. The spec's own
  wording is "appropriate to subject" — a hijab on a male subject is a compliance failure.
- The accessory must survive compositing. Two acceptable designs:
  - **(preferred)** Generate the accessory with the subject via diffusion, then use identity tools
    (align + *partial* paste-back restricted to the inner face region only) so the head covering,
    hat, or headphones are NOT overwritten. The paste-back mask must exclude the accessory region.
  - Or composite the accessory as a separate layer fitted to the head pose/landmarks.
- Add a verification gate: confirm the accessory is actually present (e.g. a CLIP/VLM check against the
  requested accessory text, or a head-region change test vs the original). Reject and retry when absent.

### Step 3 — Fix the thresholds and stop skipping (immediate, large win)
- Default `MIID_ADAFACE_MIN` to **0.65** (and `MIID_ADAFACE_MIN_COMBO` to 0.65). Rationale: the validator
  qualifies at 0.6 and weights identity at 1e-5; a submitted 0.66 image scores vastly better than a
  skipped one, which zeroes the primary metric too.
- **Remove `SKIP_NO_PASS` as a terminal outcome.** Always submit the best available candidate for every
  requested type. Only skip if literally nothing was produced.
- Because grading may sample a single random variation, never leave a requested type unsubmitted.

### Step 4 — Make compliance, not identity, the retry trigger
- Retry when the **compliance** check fails (accessory missing, edit not applied, wrong indoor/outdoor,
  wrong intensity magnitude) — not when AdaFace is between 0.65 and 0.80.
- Keep `MIID_MAX_RETRIES_PER_VAR=1`. With identity de-prioritized, most retries disappear and the
  iteration rate drops on its own.
- Keep the `edit_applied_score` gate from v3 (pose/expression/lighting must visibly change) — it is
  now a *primary* metric check, not a nicety.

### Step 5 — Keep the v3 visual-quality work, subordinated to compliance
Carry forward (or complete) from `CURSOR_PROMPT_miner_v3_visual_quality.md`:
- Real segmentation + alpha matting instead of the two ellipses in
  `face_ops.py::composite_subject_on_background` (L241) — the current oval mask leaves a white halo.
- Foreground colour decontamination `F = (I - (1-a)B)/a` to remove white fringing.
- Lighting/colour harmonization to the new plate.
- No ghosting/double edges from misaligned paste-back.
**Constraint: none of these may remove or occlude the requested accessory.**

### Step 6 — Honour intensity, avoid duplicates
- `light` / `medium` / `far` must produce visibly different magnitudes, and indoor `far` must remain
  fully indoors (no outdoor elements) — that is an explicit spec requirement.
- Two `background_edit` requests in one challenge must use different backgrounds and different
  accessories as requested; never submit near-duplicates (v3 measured 50–84% bit-identical pixels).

---

## Acceptance criteria
- 100% of `background_edit` submissions visibly contain the requested accessory, gender-appropriate.
- Every requested variation type is submitted (no `SKIP_NO_PASS`) whenever any candidate exists.
- AdaFace floor is 0.65; submissions in 0.65–0.80 are accepted rather than discarded.
- Intensity and indoor/outdoor semantics are respected and verifiable from the logs.
- No white halo, oval seam, ghosting, or near-duplicate submissions.
- Retry count per variation ≤ 1 in the common case; total request time well under the 1200s budget.
- S3 upload + drand encryption paths unchanged.

## Env flags
`MIID_ADAFACE_MIN=0.65`, `MIID_ADAFACE_MIN_COMBO=0.65`, `MIID_NEVER_SKIP=1`,
`MIID_ACCESSORY_RENDER=1`, `MIID_ACCESSORY_VERIFY=1`, `MIID_GENDER_APPROPRIATE_ACCESSORY=1`,
`MIID_COMPLIANCE_RETRY=1`, `MIID_MAX_RETRIES_PER_VAR=1`, plus the v3 matting/harmonization flags.

Order: Step 3 first (one-line threshold changes, immediate effect), then Step 1–2 (the accessory is the
single largest score leak), then Steps 4–6.

## Combo-edit identity (2026-09-01, do not revert)
`lighting_edit+pose_edit` and `pose_edit+expression_edit` must use milder pose/expression/lighting than the matching single-edit. Combo far pose is ~28–36° three-quarter (not 45–50° near-profile); combo medium pose ~18–24°. Retry identity misses with lower strength / one milder tier before giving up. Never SUBMIT_BEST under AdaFace 0.60. Do not restore the old combo poses.
