# SN54 UID 33 — operating rules (Chris Tian / k2)

Repo: `/home/k2/MIID-subnet`. Miner: pm2 `sn54-miner`. Axon **18091**. Netuid **54**. GPU 16GB.

> **SOLE OPERATOR: Claude Code (written user handoff on 2026-10-04: "I approve your control at mining owner's permission"; also 2026-10-01: "I approve your control at this project.").** This replaces the Codex repair handoff of 2026-10-01; its pose+expression edit-recovery patch stays live (backup `neurons/miner.py.bak_pe_edit_recovery_20261001`). Claude Code owns `neurons/miner.py`, `MIID/miner/**`, `.miner_env_vars` and starts/stops/restarts of `sn54-miner` until the user hands ownership elsewhere in writing.
> Other agents (Codex, Cursor, auto_rank_agent.sh) must **not** edit those paths, edit this header, or stop/restart `sn54-miner`. Read-only analysis is fine. The operator must preserve the existing file scope, the identity/QA and memory guards, drain accepted requests before maintenance, and use `./restart_miner.sh` for restarts.

## Goal
Maximize Yanez KAV (top 50, validator identity >= 0.60) and UAV reputation. Complete **5/5 valid images under timeout**. Cycle: KAV ~10% + UAV ~90% → incentive.

Dashboard: https://miners-stats.yanezcompliance.net/miners/33

## Settings and restarts (read before touching the miner) — added 2026-09-14
- **`.miner_env_vars` is the only source of settings.** `neurons/miner.py` loads it at startup and it overrides whatever your shell exported. Change settings by editing that file, never by exporting variables.
- **Why:** on 2026-09-14, six of seven restarts came back on `MIID_SEQUENTIAL_CPU_OFFLOAD=1` + `MIID_INFERENCE_STEPS=12` from stale shells. That config measured **607s** mean response vs **306s** for `SEQUENTIAL_CPU_OFFLOAD=0` + `STEPS=8`. Dashboard graded samples (score = sum ÷ 12) drop from ~0.82 to 0.725 above 300s and 0.345 above 500s.
- **Do not set** `MIID_SEQUENTIAL_CPU_OFFLOAD=1` or `MIID_INFERENCE_STEPS` above 8 without measured `Phase4Complete elapsed_s` evidence.
- **Restart only with `./restart_miner.sh`.** It waits for the in-flight challenge to finish, sets allocator env that must exist at process start (OOM kills at 28-35 GB on 2026-09-14), restarts, and saves the PM2 dump. A bare `pm2 restart` drops those settings.
- **Last-resort fill** (`MIID_LAST_RESORT_FILL=1`) runs after all normal attempts and still requires face detection, identity ≥ 0.50, and the required QA block. Do not remove it: an empty slot scores exactly 0; rescued fills graded +0.6/+0.6/+0.6/−0.2 on 2026-09-14.
- **Dashboard fields are sums ÷ 12**, not rates: `num_submitted` = graded samples ÷ 12, not a fill ratio. Use `Phase4Complete ratio=` in `miner.log` for fill rate.

## BOARD package (2026-09-07) — id_avg/nsub gap close

**Cause:** Local 4–5/5 ≠ paid score. Empties from PE `fail_edit_skip` (edit~0.006) + combo IdentityBlock (~0.55–0.58) zero slots; board id_avg averages zeros → ~0.24–0.48 vs tops ~0.79–0.86.

**APPLY once (≤4):**
1. Soften combo PE/LP/LE identity recovery → aim ada≥0.65 (milder pose 10–14°, higher FaceID, softer demote *0.88).
2. PE identity-safe VISIBLE retry: edit≥0.08 while holding ada≥0.65 (stop fail_edit empty when possible).
3. Prefer submit candidates ada 0.68–0.78 with edit≥0.08 over borderline 0.60–0.64.
4. ADAFACE_ABSOLUTE_MIN stays **0.60**. Backups `*.bak_board_20260907`.

## ONE PLAN package (2026-09-06 ~13:40 ET) — top-reward gap close

**Board:** UID33 score 0.30 / id 0.40 / nsub 0.58 / reward 0.093 rank~78. Tops: nsub~1.0 id~0.79–0.86 reward 0.45–0.69. Top10 BG_edit val>0 **80%**; BG_in/out val=0 for everyone (tops still submit). Local empties: bg_too_similar 5, below_min 4, timeout 3, le_too_similar 2, fail_edit 2.

**APPLY once (≤4 coordinated):**
1. **BgHighAdaSubmit** — if ada>0.78 but edit≥0.35 and ada≤0.90, SUBMIT (tops pattern) instead of empty.
2. **LeHighAdaSubmit** — if ada>0.78 but edit≥0.08 and ada≤0.86, SUBMIT.
3. **BG_edit CLEAR first-pass** + softer first paste 0.42; BG_out identity paste 0.78; BG_edit id paste 0.66.
4. **PE visible retry** — FACE-EDIT VISIBLE (~14–18°) edit≥0.08; demote *0.80 not *0.70.

**NOT:** skip-first, 20 tiny restarts, fake screen_replay, lower ADAFACE_ABSOLUTE_MIN (stays **0.60**). Backups `*.bak_plan_20260906`.



## BG_out identity-first (2026-09-06 ~10:25 ET) — fix IdentityBlock ~0.47–0.54

Proof after bak_stable: avg ~4/5; F1–F2 BG_out IdentityBlock ada~0.47–0.54; F3 BG_out PASS 0.64 via `innerface_bg_id`.

**APPLY (background_out only — do not nuke mid-band BG_in):**
1. When ada<0.58 / identity gate: stronger identity-first retry — more face lock (`innerface_bg_id` paste **0.74**) + **milder outdoor replace** on retry1 (not FULL SCENE REPLACE).
2. `bg_force_one_identity` always fires for BG_out below_min (identity gate / ada<0.60 / score missing).
3. Keep `ADAFACE_ABSOLUTE_MIN=0.60`. Backups `*.bak_bgout_20260906`.

## Stabilize midband (2026-09-06 ~09:45 ET) — bipolar fix after bak_midband

Proof after bak_midband (~08:58): Fill1 5/5 BG mid 0.67/0.62; Fill2–3 both 2/5 bipolar first-pass ada~0.50 identity kill OR ~0.87 TooSimilarSkip; PE fail_edit/below_min; LE TooSimilar.

**APPLY stabilize (not more nuclear BG):**
1. **BG first-pass:** milder than AGGRESSIVE midband — STABLE CLEAR SCENE REPLACE aim **0.65–0.75**. Adaptive innerface: first-pass paste 0.46/0.50 (`innerface_bg_stable`); ada<0.58 identity path `edit_boost=-1` + paste 0.58/0.62 (`innerface_bg_id`); ada>0.78 MORE scene + skip paste. Force both escalate paths.
2. **PE:** after fail_edit/below_min — identity-preserving visible edit (closed-mouth + small pose 10–14°/8–12°); demote scale *0.70 not *0.48; FACE-EDIT STABLE RETRY. Aim ada≥0.60 edit≥0.05.
3. Skip last resort; `ADAFACE_ABSOLUTE_MIN=0.60`; no fake photos; no secrets. Backups `*.bak_stable_20260906`.

## Midband first-pass (2026-09-06 ~08:20 ET) — land ada 0.60–0.78 so PASS not skip
- Score slid 0.417@5:12 → 0.117@8:12; Phase4 mostly 4/5 from bg_too_similar_skip / le_too_similar_skip (ada 0.79–0.86). Recover gates correctly skip ada>0.78 but first-pass never entered mid-band.
- **BG first-pass:** stronger SCENE REPLACE especially BG_out/edit — concrete outdoor/scene dest (like BG_in), AGGRESSIVE mid-band lead; aim first ada ~0.65–0.72.
- **LE first-pass:** stronger KEY/FILL lighting delta (LE+pose/LE+expr/single); expression stays mild for identity.
- Keep recover submit for mid-band after escalate; keep *TooSimilarSkip if still >0.78; never ada<0.60; never edit≈0.01. Floor ADAFACE_ABSOLUTE_MIN=0.60. Backups `*.bak_midband_20260906`.

## Fill fix (2026-09-05 ~21:15-21:27 ET) — PASS mid-band before *Skip empties
- Score tanked to ~0.15 (8:12 PM ET) from fail_edit_skip / bg_too_similar_skip / le_too_similar_skip empty slots (3-4/5). Skips remain correct vs FAIL_EDIT but starve nsub.
- LE hole: ada 0.78-0.82 could PASS local gate (ADAFACE_MAX=0.82) then _do_submit hit le_too_similar_skip. Now RETRY_LE_TARGET_HIGH escalates MORE first.
- PE/LE NO_EDIT after identity demote: crushed strength_scale 0.12-0.31 stayed invisible. Retry floor FACE_NO_EDIT_SCALE_FLOOR=0.88, tier shift +2, stronger FACE-EDIT escalate prompt; keep identity demote for ada<0.60.
- BG_out/edit: escalate scale up to 1.75 + outdoor dest swap (_BG_OUT_ESCALATE_DESTINATIONS). Skip gates last resort. ADAFACE_ABSOLUTE_MIN=0.60. Backups *.bak_fill_20260905.

## Hard constraints (do not violate)
1. **Never submit AdaFace < 0.60.** Keep `ADAFACE_ABSOLUTE_MIN = 0.60` in `neurons/miner.py`. Preserve **Phase4IdentityBlock**. No `SUBMIT_BEST` of rejects / below-floor faces. Missing a slot scores 0, but submitting identity < 0.60 is worse (validator FAIL_ID / reputation hit).
2. **Model:** prefer **`MIID_MODEL=flux_klein`** (16GB + speed). Revert **`pulid_flux2` only if identity collapses** (repeated Phase4IdentityBlock / id_avg << 0.60 after flux_klein retries). Do not toggle models on a 40–50 min query gap.
3. **Do not fake IOTD / screen_replay photos.** `screen_replay` only via `submit_real_photo.py` after a real capture of current IOTD from `MIID/miner/real_image_miner_guide/seeds/`. If `screen_replay.json ready=false`, skip — never synthesize a fake photo.
4. **Do not restart the miner** for a 40–50 minute query gap. Leave `sn54-miner` running; axon 18091.
5. **Do not git reset / discard** Chris’s local miner commits. No `git checkout -- neurons/miner.py`, no hard reset, no force-push. Diff first; smallest patch only.
6. Skip generation if **<120s** remain in the request timeout.
7. **Combo-edit identity (do not revert).** `lighting_edit+pose_edit`, `lighting_edit+expression_edit`, and `pose_edit+expression_edit` MUST use milder pose/expression/lighting than the matching single-edit. On `pulid_flux2` the prompt is the only magnitude control (numeric strength is ignored). Combo far pose is ~18–24° three-quarter (identity-safe; never 45–50° near-profile); combo medium pose ~12–18°; demote further on identity fail (~14–20° far / ~10–14° medium). Soften PE/LP for ada ≥ 0.65. Combo far LE/PE expression is a clear closed-mouth milder smile, not a pronounced/open-mouth redraw. If AdaFace < 0.60, retry with lower strength / one milder expression wording tier before giving up. Never `SUBMIT_BEST` under 0.60. Do not restore the old 45–50° combo poses.


## Files you may patch
- `neurons/miner.py`
- `MIID/miner/generate_variations.py`
- `MIID/miner/image_generator.py`
- `MIID/miner/ada_face_compare.py`

Do not change validator, axon, S3, wallet, or env secrets. Backup before risky edits: `neurons/miner.py.bak_submit_best_20260901` is the **pre-0.60 SUBMIT_BEST era (min 0.40)** — do **not** restore it over the 0.60 floor.

## Ops facts
- Env: `.miner_env_vars` currently has `MIID_MODEL=pulid_flux2` (identity collapsed on flux_klein; keep pulid_flux2 until identity recovers, then prefer flux_klein).
- Completeness: first-pass all 5, retries if time remains, encrypt_reserve ~90s.
- If Codex overwrites `miner.py`, restore **only** the 0.60 floor + Phase4IdentityBlock from current intent, not from the 0.40 backup.

## When invoked
Read recent `Phase4Complete` / AdaFace lines (pm2 `sn54-miner` or repo `miner.log`) and/or dashboard JSON. One decision: HOLD | PATCH (one type) | OPS. Smallest diff. Stop.


## Reward fix (2026-09-05 ~18:40 ET) — close FAIL_EDIT SUBMIT_BEST holes
- **Board last 4h:** score 0.22–0.42, id_avg 0.39–0.56 (<0.60), nsub ~0.55–0.75/5, final_reward_scaled ~0.10–0.22 but **no KAV payout** (top50 requires identity≥0.60; score~0.3 fails).
- **Killers:** (1) SUBMIT_BEST with edit_applied ~0.02–0.05 / LE ada>0.78 → validator FAIL_EDIT (live 18:36 PE SUBMIT_BEST edit=0.0132 after NO_EDIT_APPLIED); (2) BG val=0 on background_in/out/edit; (3) PE IdentityBlock ada 0.53–0.58; (4) incomplete nsub.
- **A) FAIL_EDIT skip (highest EV):** `_do_submit` now blocks like BgTooSimilarSkip — LE ada>`TARGET_MAX_LE` 0.78 → `Phase4LeTooSimilarSkip`; LE/BG/PE/LP with edit_applied < `EDIT_APPLIED_SUBMIT_MIN` 0.08 (BG <0.35) → `Phase4FailEditSkip`. Prefer empty slot over FAIL_EDIT upload.
- **B) PE one more identity-first demote:** first-pass far ~12–16° (was 14–20); medium ~8–12°; demote 8–12 / 6–10; PE initial_retry_scale 0.52; strength caps softer. Floor `ADAFACE_ABSOLUTE_MIN=0.60` sacred. No fake screen_replay. Backups `*.bak_reward_20260905`.

## Balance fix (2026-09-04 afternoon) — visible BG without identity collapse + PE identity-safe
- Morning FAIL_EDIT patch (bak_bgedit_20260904) made backgrounds MUCH stronger (FULL REPLACE / DRAMATIC). Yanez then showed soft score with identity collapse (id_avg ~0.15–0.334). Stronger BG overshot AdaFace.
- **Backgrounds = visible CLEAR scene change WITHOUT identity collapse.** Drop nuclear "DRAMATIC FULL LOCATION SWAP" / over-aggressive REPLACE first-pass wording. Keep escalate-on-TOO_SIMILAR for MORE scene change when id > ~0.78 (`ADAFACE_TARGET_MAX_BG=0.78`). Accept band roughly **0.60–0.78**. Never submit AdaFace < 0.60.
- **PE stays identity-safe:** combo far pose ~20–28° three-quarter (evening soften from 24–32; never restore 45–50°); soft closed-mouth milder smile; demote pose+expression on identity fail. LP uses the same milder combo pose caps.
- **Lighting+expression:** keep milder closed-mouth expression; make LIGHTING more visible (key/fill). Do not restore 45–50° combo far pose.
- Never lower `ADAFACE_ABSOLUTE_MIN = 0.60`. Model stays `pulid_flux2` until identity recovers.

## Rank blockers
1. Pipeline dead / sub < 0.5 → completeness only.
2. lighting+pose FAIL_EDIT or IdentityBlock → milder combo pose (not stronger). Never revert combo softening / never restore 45–50°.
3. background_in/out/edit FAIL_EDIT → CLEAR visible scene change (not nuclear DRAMATIC). If id high (~0.78+) with val<=0 → BG escalate. If identity collapsed from strong BG → soften first-pass, keep floor 0.60.
4. pose+expression / lighting+expression MIXED → both-gates; softer closed-mouth expression on LE/PE; PE pose identity-safe (~20–28° far); LE lighting more visible (key/fill), not stronger expression. Backlog waiters=2 must still allow one priority retry when rem allows.
5. Incomplete 4/5 because IdentityBlock → improve that type’s identity **without** lowering the 0.60 floor.
6. Score volatile, types mostly pass → HOLD; human does real IOTD photos.

FAIL_EDIT = val<=-0.6 and id>=0.60. FAIL_ID = val<=-0.6 and id<0.55.

## Score fix (2026-09-04 evening) — backlog retries + BG mid-band + PE/LE soften
- **Cause of 18:16 ET Phase4Complete 1/5:** hard seed + `Phase4Backlog waiters=2` aborted ALL retries → forced first-pass best (PE IdentityBlock ~0.50; outdoor BG SUBMIT_BEST 0.920 TOO_SIMILAR).
- **A) Backlog:** allow **one** bounded priority retry when `waiters` is 1..3 **and** `rem >= required` (elapsed < 65% timeout). Do **not** abort every retry just because waiters=2; still cap to one so the queue is not starved.
- **A) PE/LE/LP soften:** combo far pose ~**20–28°** (was 24–32); medium ~**14–20°**; identity-fail demote ~16–22° far / ~12–16° medium. Soft closed-mouth milder smile. Aim combo identity **≥ 0.65** without losing edit visibility. Never restore 45–50°.
- **B) Backgrounds:** keep **CLEAR** scene change (not DRAMATIC). First-pass wording aims AdaFace mid-band **0.60–0.78**. On TOO_SIMILAR / ada>~0.78 escalate **MORE** scene change; on identity fail / ada<0.60 demote milder. Never `SUBMIT_BEST` below `ADAFACE_ABSOLUTE_MIN=0.60`.
- Runtime env stays `MIID_ADAFACE_MIN=0.65` / `COMBO=0.65`. Model `pulid_flux2`. Floor 0.60 sacred. No fake screen_replay.

## BG_in fix (2026-09-05 ~16:45 ET) — stronger indoor SCENE REPLACE + aggressive escalate dest
- Dual-fix 4/5×2: PE PASS (0.62/0.71); BG_out PASS ~0.76; missing BOTH times `background_in` `bg_too_similar_skip` after escalate (0.80→0.79→0.84 / 0.82→0.79→0.82). Cause: first-pass indoor near-copy + 0.88 innerface face-lock; escalate only nudged. **BG_in only:** stronger first-pass ROOM/BUILDING REPLACE (aim ada 0.65–0.72), indoor scene_lock for accessory path, lighter/no innerface on escalate, concrete dest swap on TOO_SIMILAR. Keep skip if still >0.78; never SUBMIT_BEST BG >0.78 or <0.60. PE untouched. Floor 0.60. Backups `*.bak_bgin_20260905`.

## Dual fix (2026-09-05 ~15:50 ET) — PE aggressive identity demote + BG force-one escalate
- Post-verify 1/3 (≥4/5): BG skip ada 0.8606; PE IdentityBlock 0.5090. **PE/LE identity_fail:** extra tier drop (shift=-2), strength_scale×0.48, aggressive expression→light; far pose stays 14–20° (demote 10–14° only; never restore strong pose); rank hard floor 0.60. **BG:** when ada>0.78 / RETRY_BG_TARGET_HIGH, force ≥1 escalate before Phase4BgTooSimilarSkip even under waiters 1–3 (rem ok); first-pass still aims 0.65–0.72. Floor 0.60 sacred. Backups `*.bak_dual_20260905`.

## Score fix (2026-09-05 ~15:00 ET) — PE milder + BG first-pass mid-band 0.65–0.72
- **Post-13:01 restart diagnosis:** rounds often 3/5. Killers: PE IdentityBlock ada 0.47–0.59; BgTooSimilarSkip on first-pass/retry ada ~0.79–0.89 (empty slot). Dashboard UID33 score ~0.18 rank ~88; top50 cutoff ~0.42; top id≥0.6 miners ~0.51–0.55 with val>0 on background_edit + LE+PE + LE+LP.
- **A) PE/LP:** first-pass combo far pose ~**14–20°** (was 18–24); medium ~**10–14°**; identity-fail demote ~10–14° far / ~8–12° medium. PE initial_retry_scale 0.58; softer PE strength caps; EXPR/COMBO id_weight 1.45/1.40. Aim first-pass PE ≥0.65 more often. Never restore 45–50°.
- **B) BG:** stronger CLEAR first-pass **SCENE REPLACE** aiming AdaFace **0.65–0.72** (was landing ~0.84 → skip). BG strength ladder light/med/far 0.68/0.84/0.95; `MIID_BG_ID_WEIGHT=1.05`. Keep skip if still >0.78 after retries; never SUBMIT_BEST BG <0.60 or >0.78.
- Floor `ADAFACE_ABSOLUTE_MIN=0.60` sacred. Model `pulid_flux2`. Retries=2 + per-slot backlog. No fake screen_replay. Backups `*.bak_top_20260905`.

## Score fix (2026-09-05 noon) — BG no near-copy submit + PE retries=2 + mid-band
- **Diagnosis:** dashboard 0.617→0.133; local often 4–5/5. BG FAIL_EDIT val=0 with id 0.69–0.83; local SUBMIT_BEST BG at ada 0.81–0.88 (> `TARGET_MAX_BG` 0.78); 214× `RETRY_BG_TARGET_HIGH` today. PE IdentityBlock ada 0.49–0.59; `MIID_MAX_RETRIES_PER_VAR=1` starved PE.
- **A) Backgrounds:** stronger CLEAR first-pass aiming mid-band **~0.65–0.75** (not DRAMATIC). Escalate MORE scene change on TOO_SIMILAR / ada>~0.78. **Never `SUBMIT_BEST` BG when ada > 0.78** — leave unfilled rather than FAIL_EDIT near-copy (`Phase4BgTooSimilarSkip`). Face identity floor stays **≥ 0.60**.
- **B) PE/LP:** soften further for ada ≥ 0.65 — combo far pose ~**18–24°** (was 20–28); medium ~**12–18°**; demote ~14–20° far / ~10–14° medium. Soft closed-mouth expression. Never restore 45–50°.
- **C) Backlog retries (2026-09-05 ~13:00 ET live):** waiters 1..3 now allow per-slot max_retries=2 (was one shared `backlog_retry_used` that starved PE/LP/BG with rem>700 → 2/5). Heavy waiters≥4 keeps one shared. Floor 0.60 unchanged.
- **C) Retries:** `MAX_RETRIES_PER_VAR` reads `MIID_MAX_RETRIES_PER_VAR` (default 2); set env **=2** (was 1).
- Floor `ADAFACE_ABSOLUTE_MIN=0.60` sacred. Model `pulid_flux2`. No fake screen_replay. No 0.40 SUBMIT_BEST restore.
