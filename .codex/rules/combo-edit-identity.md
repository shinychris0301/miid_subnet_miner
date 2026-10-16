# Combo-edit identity (do not revert) — SN54 UID 33

`lighting_edit+pose_edit`, `lighting_edit+expression_edit`, and `pose_edit+expression_edit` MUST use milder pose/expression/lighting than the matching single-edit.

- On `pulid_flux2` the prompt is the only magnitude control (numeric strength is ignored).
- Combo far pose: ~18–24° three-quarter, both eyes visible — never 45–50° near-profile.
- Combo medium pose: ~12–18°. On identity fail demote further (~14–20° far / ~10–14° medium). Soften PE/LP for ada ≥ 0.65.
- Keep lighting+pose on the same milder combo pose caps; never restore 45–50°.
- Combo far expression (LE and PE): soft closed-mouth milder smile, not a pronounced/open-mouth redraw. Light PE pose 10–12° can stay.
- If AdaFace < 0.60, retry with lower strength / one milder intensity tier before giving up. On LE/PE identity fail, also demote expression wording one tier if not already light.
- Never `SUBMIT_BEST` under `ADAFACE_ABSOLUTE_MIN = 0.60`.
- Do not restore the old 45–50° combo poses or raise combo strength back to single-edit levels.

## Score fix (2026-09-04 evening) — backlog + BG mid-band
- **Backlog:** when `waiters` is 1..3 and `rem >= required`, allow **one** bounded priority identity/edit retry. Do not abort all retries just because waiters=2 (that forced first-pass PE IdentityBlock / BG TOO_SIMILAR SUBMIT_BEST at 18:16 ET).
- **Backgrounds:** CLEAR scene change (not DRAMATIC). Aim first-pass AdaFace mid-band ~0.60–0.78. On TOO_SIMILAR / ada>~0.78 escalate MORE scene change; on identity fail demote milder. Never submit < 0.60.
- Soften PE/LE/LP for identity ≥ 0.65 without losing edit visibility. Model stays `pulid_flux2`. Floor 0.60 sacred. No fake screen_replay.

## Score fix (2026-09-05 noon) — BG skip near-copy + retries=2
- **Backgrounds:** stronger CLEAR first-pass mid-band ~0.65–0.75. On TOO_SIMILAR / ada>~0.78 escalate MORE. **Never submit BG when ada > 0.78** (leave unfilled vs FAIL_EDIT near-copy). Floor 0.60 sacred.
- **Retries:** `MIID_MAX_RETRIES_PER_VAR=2` in env and code (was 1).
- Model `pulid_flux2`. No fake screen_replay. No 45–50° / no 0.40 SUBMIT_BEST restore.

