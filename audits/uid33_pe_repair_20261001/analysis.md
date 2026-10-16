# SN54 UID 20 comparison and UID 33 corrective action

This analysis separates your miner's failures from a shared dashboard failure and identifies a specific pose plus expression retry defect. The operational decision is **PATCH one type**. Following the written October 1 ownership handoff, Codex deployed the reviewed retry patch and safely restarted the miner. Deployment verification passes; image quality and reward improvement require additional measurement. See [deployment.md](deployment.md) for live results.

Three problems explain substantially more than another general prompt adjustment: your miner returned 33 consecutive empty requests when its offline model cache was unavailable; the latest dashboard records zero grades and zero reward across every listed miner; and your pose plus expression retry budget can stop on an identity-safe fallback that still lacks a requested edit. The cache currently passes a disk check and generation has recovered. The shared dashboard failure cannot be repaired in your generation code. The retry defect is the narrow change deployed here.

The evidence includes 24 hourly dashboard rows each for UID 20 and UID 33, the latest complete miner board, 134 local completion records, 930 evaluated image candidates, the actual generation and reward code, saved image comparisons, and a read-only chain snapshot. Public dashboard snapshots, filtered local records, a reproducible summary script, the patch, and deployment hashes are in this directory. The isolated checks in `test_recovery_branch.py` use the deployed source and its exact pre-repair backup. Raw settings and credentials are excluded.

The original operator restriction was superseded for this repair by your written instruction, “I hand miner ownership to Codex for this repair.” The scoped handoff is recorded in `AGENTS.md`. Existing local changes were preserved, and the exact previous miner source was backed up before deployment.

The latest [complete dashboard snapshot](https://miners-stats.yanezcompliance.net/miners_stats), timestamp `2026-10-01T09:12:03`, contains 244 miners. Every listed miner has zero score, zero graded submissions, and zero scaled reward. Of those rows, 243 share that timestamp; one is older. Both [UID 20](https://miners-stats.yanezcompliance.net/miners/20) and [UID 33](https://miners-stats.yanezcompliance.net/miners/33) also have four consecutive latest hourly rows with empty validator breakdowns. This is evidence of a shared grading, ingestion, or reporting problem. The public API does not distinguish which service failed, and it does not prove that chain emissions stopped.

The dashboard timestamps omit a timezone. If they are UTC, the latest row corresponds to October 1 at 5:12 AM Eastern. Comparisons below use the exact raw timestamps rather than silently mixing them with the miner's local log clock.

For a fairer comparison, these four matching dashboard windows precede the common zero-grade period: October 1 raw timestamps `01:12:03`, `02:12:02`, `03:12:02`, and `04:12:02`. Their hourly averages are:

| Metric | UID 20 | Your UID 33 |
| --- | ---: | ---: |
| Validation score | 0.396 | 0.267 |
| Identity preservation including absent grades | 0.732 | 0.561 |
| Graded coverage field | 0.875 | 0.750 |
| Response time in seconds | 142.3 | 218.0 |

The graded coverage field is graded samples divided by 12 under your documented dashboard convention. It is not the fraction of five generated images that were submitted. These windows also overlap, so their averages are descriptive rather than four independent experiments. The lower identity average partly reflects missing grades, not just weaker identities in the images that arrived.

The public API exposes UID 20's grades, identities, response times, and hotkey. It does **not** expose its generated images, source code, model, prompts, hardware, retry count, or identity adapter. A public source search did not identify a verified UID 20 implementation. Consequently this analysis extracts demonstrated performance patterns rather than claiming to have reverse engineered its private generation pipeline.

I removed repeated dashboard entries using `(validator prefix, variation type, validation score, identity score)` as a signature. This yields 96 distinct signatures for UID 20 and 32 for UID 33. Because there are no challenge or submission IDs, identical separate observations could be collapsed. The table is descriptive and the unequal samples are not a controlled comparison of identical seeds.

| Variation | UID 20 signatures | UID 20 mean grade | UID 20 mean identity | UID 33 signatures | UID 33 mean grade | UID 33 mean identity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Background edit | 6 | 0.800 | 0.930 | 0 | — | — |
| Background indoor | 17 | 0.400 | 0.892 | 7 | 0.343 | 0.771 |
| Background outdoor | 16 | 0.500 | 0.924 | 5 | 0.280 | 0.822 |
| Lighting and expression | 21 | 0.695 | 0.782 | 9 | 0.644 | 0.763 |
| Lighting and pose | 22 | 0.864 | 0.764 | 5 | 0.680 | 0.679 |
| Pose and expression | 14 | 0.829 | 0.744 | 6 | 0.800 | 0.674 |

UID 20's lighting and pose results are particularly strong: 18 of 22 signatures have grade 1.0. Pose and expression has grade 1.0 in 12 of 14 signatures. Your small set of graded pose and expression submissions also performs fairly well, but with lower identity. That does not establish that pose and expression is the dominant *graded score* deficit. Its local rejection rate and reliance on fallback submissions establish it as a concrete recovery problem.

The background comparison contradicts the old assumption that high face similarity necessarily means an edit failed. UID 20 has five fully graded background-edit signatures with identity above 0.90. Its background identity averages are much higher than yours. The transferable lesson is to judge scene changes separately from face preservation. It is not evidence to remove scene/accessory QA, and it is not a verified recipe for UID 20's model. Your code already contains scene checks and high-identity exceptions, although some prompts still ask for an AdaFace target around 0.65–0.75. Background prompt and upper-band calibration should be a separate measured change after this single-type patch.

Your current generation pipeline resolves `MIID_MODEL=pulid_flux2`, loads the cached `black-forest-labs/FLUX.2-klein-4B` snapshot, and uses eight denoising steps. Hybrid GPU placement keeps transformer and VAE resident while streaming the text encoder with its input embedding pinned. Recent log timing is approximately 18–19 seconds per generation. There is no recent meta-tensor exception in the examined interval, so reverting the repaired placement on the basis of old comments would be unjustified.

Critically, `_load_pulid_flux2` constructs a base `Flux2KleinPipeline`; it loads no PuLID or FaceID adapter. Its generator accepts `id_weight` but ignores it. Numeric guidance is also ignored by this distilled model, and the pipeline has no numeric image-edit strength input. Therefore raising `MIID_EXPR_ID_WEIGHT`, `MIID_COMBO_ID_WEIGHT`, or bookkeeping strength alone cannot repair identity. Prompt wording, reference images, generation routing, and postprocessing are the controls that actually affect these outputs. The official [model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) supports image editing and multiple references; it does not imply that your loader uses a face-recognition adapter.

Each request generates a first candidate for all five slots before gate-directed retries. Lighting combinations use a diffusion geometry/expression edit with inexpensive lighting treatment; pose and expression uses one combined diffusion pass. Background paths parse the requested environment and accessory, generate the scene, and apply identity postprocessing. Candidate evaluation checks AdaFace, detected face geometry, visible edits, artifacts, accessories, scene change, and duplicates. Combination edits have separate original-intensity component floors. Candidates that pass are encrypted and uploaded. Fallbacks retain face detection, the identity floor, and required structural QA, but last-resort fill intentionally bypasses edit-strength and identity-band gates.

The local completion record explains an important part of the previous collapse. From September 30 local log time `05:47:44` through `11:50:52`, 825 first-pass attempts failed with `LocalEntryNotFoundError`: requested model files could not be found in the offline cache. Thirty-three requests returned 0/5. Increasing retries could not help because each attempt hit the same unavailable files. The underlying cache path or provisioning event is not established by those exceptions alone.

The model is available now. A read-only check successfully resolved the model index from revision `e7b7dc27f91deacad38e78976d1f2b499d76a294`, found scheduler, tokenizer, text encoder, transformer, and VAE directories, and found no broken snapshot symlinks or missing indexed safetensor shards. This is a disk check, not a new model load. Repaired cache availability explains why generation resumed; another cache download or miner restart is unnecessary at present. For future maintenance, the operator should perform this offline cache check before serving accepted requests after a restart.

After recovery, the captured 68 completed requests have:

| Local measurement | Result |
| --- | ---: |
| Full 5/5 requests | 56 of 68 |
| Total slot fill | 323 of 340, or 95.0% |
| Median elapsed time | 266 seconds |
| Mean elapsed time | 316.8 seconds |
| Mean time remaining at completion | 883.2 seconds |

Thus the miner is currently productive. There are still identity misses and time overhead, but the latest universal dashboard zeros cannot be explained by your miner being unable to generate anything.

Pose and expression nevertheless consumes substantial unsuccessful work: of 263 local evaluations, 201 received `REJECT_ADAFACE`, 28 `NO_EDIT_APPLIED`, two `REJECT_TOO_SIMILAR`, and only 32 passed. These are correlated retry candidates, not independent challenges. Of 87 captured final pose and expression submissions, 32 passed normally, 21 used `SUBMIT_BEST`, and 34 used last-resort fill. Saved comparisons show facial-detail drift in some outputs and little visible head turn in some others; that is a qualitative observation, not a substitute for validator grading.

There is a specific retry-control failure. After one budgeted retry, the budget considers a detected face at identity ≥0.60 with required structural QA to be a rescuable fallback. That can be true even when pose or expression fails its original visibility floor. The loop then stops, despite remaining request time and a global ceiling of four retries, and later submits the candidate through last-resort fill.

Eleven historical request records show identity-safe candidates after the first retry with neither candidate delivering both edits. For example, the September 30 local `01:38:05` request ended with pose score 0.035 against floor 0.14, expression 0.4143 against floor 0.40, and identity 0.6238. It was submitted as last resort. Keeping that fallback avoids an empty slot, but abandoning the opportunity to repair its missing pose can still produce a poor grade. The public grade records cannot be joined to this exact request because they omit challenge IDs.

The deployed [patch](pose_expression_recovery.patch) gives this situation **one additional pose and expression attempt**. It applies only when a structurally safe fallback exists, every such fallback is missing at least one requested component, the next retry is exactly one beyond the per-type budget, and there is no queued GPU request. Existing remaining-time, elapsed-time, global retry-ceiling, identity recovery, submission, and last-resort logic still govern the attempt. The original safe fallback remains available if the new generation fails.

This is a deployed corrective change whose effect on rewards has not been measured. It creates one opportunity to deliver both attributes; it does not guarantee success or higher identity. It can add one generation plus evaluation cost to qualifying idle requests. Low-identity recovery already continues under existing logic, so the patch does not add another blanket identity retry or claim to solve all 201 rejected candidates. It does not change backgrounds, lighting combinations, model weights, settings, or capture workflows.

Validation includes 13 tests that execute the actual staged retry-budget branch with inert logging and QA dependencies. They reproduce the early stop, require both edits on the same candidate, preserve existing low-identity and QA recovery, prohibit the extra attempt when requests are queued, bound the extra attempt, and retain candidate data. An AST comparison verifies that the rest of the miner is unchanged after removing the intended helper and restoring the budget branch. Full staged syntax parsing and `git apply --check` pass. No second GPU pipeline was loaded for validation. Post-deployment validator requests are described separately in [deployment.md](deployment.md). A simple 120-second guard is exercised in the test harness; preservation of the real production deadline logic is established by the AST comparison.

The [local reward implementation](/home/k2/MIID-subnet/MIID/validator/reward.py:240) ranks validation score with an identity tiebreak, caps eligibility at the top 50, and applies the identity threshold of 0.60. Eligibility is evaluated per validator round; a dashboard hourly identity average is not a direct round-level decision. Missing grades contribute zeros to displayed averages. The reputation stage allocates default data-miner shares of 10% to KAV and 90% to UAV, so a generation improvement alone does not establish recovery of the much larger reputation component. The API does not expose the reputation snapshot needed to diagnose your UAV standing. Your screen-replay configuration currently has `ready=false`; no synthetic capture or false metadata was produced.

At chain block 9,187,178, UID 33 had zero incentive and zero consensus; UID 20's incentive was approximately 0.0000916. UID 33's raw metagraph emission field was nevertheless nonzero, approximately 0.001508, compared with UID 20's 0.013586. These fields are retained as raw chain evidence and are not converted into daily TAO earnings or wallet credits. This check supports your concern about incentive while avoiding the false claim that a dashboard zero proves literally no daily payment.

Deployment followed the written handoff, exact-source backup, baseline and patch checks, accepted-work drain, and prescribed `./restart_miner.sh`. The effect must now be measured over comparable active challenges, with the initial target of at least 30 completed requests: compare pose and expression normal passes and component failures, retain at least the current 95% slot fill, and examine total latency and validator grades once grading resumes. Stop or revert the narrow change if it costs fill or substantial latency without improving delivered edits. Thirty requests are an initial operational check, not statistical proof.

The patch is now live and reviewable. The shared dashboard failure, inaccessible UID 20 implementation, unobserved reputation snapshot, and unmeasured generated-image effect remain explicit limits.

To reproduce the saved comparisons, run `python3 /home/k2/MIID-subnet/audits/uid33_pe_repair_20261001/summarize_evidence.py`. To run the isolated branch checks, run `python3 /home/k2/MIID-subnet/audits/uid33_pe_repair_20261001/test_recovery_branch.py`. The patch was prepared against the exact current local miner file, including the existing operator's uncommitted QA and traceback changes; it is not based on an older backup.
