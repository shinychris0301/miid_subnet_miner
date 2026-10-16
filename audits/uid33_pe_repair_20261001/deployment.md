# UID 33 pose and expression repair deployment

The reviewed patch is deployed in `neurons/miner.py`. Your written October 1 ownership handoff is recorded in `AGENTS.md`, and the previous miner source is preserved in `neurons/miner.py.bak_pe_edit_recovery_20261001`.

The change permits one additional pose and expression retry when an existing fallback passes identity, face detection, and required QA but no safe candidate satisfies both requested component visibility floors. It applies only when the GPU queue is empty. It retains the existing fallback and the normal deadline and retry ceiling checks.

All 13 isolated branch checks pass, the deployed file matches the reviewed staged source, and an AST comparison confirms preservation of the remaining miner logic. The offline cached model index, components, and indexed weight shards pass inspection. The existing model and eight-step settings are unchanged, and the 0.60 identity floor remains in force.

Before maintenance, all 15 requests accepted by the running process had completed. Two consecutive drain checks found no active generation or queued accepted work. Deployment used `./restart_miner.sh`. Its first call stopped the old process but hit a stale PID state in PM2; a second call after the old PID exited successfully relaunched the miner and saved PM2 state. The new process is PID 226375 and listens on axon 18091. Startup logs confirm that the axon is serving.

The first post-deployment validator request completed at local `07:13:52`, submitting 4/5 images in 383 seconds with 817 seconds remaining. There were no generation exceptions. Pose and expression submitted an identity-safe candidate at AdaFace 0.6018, pose score 0.2894 against floor 0.14, and expression score 0.6151 against floor 0.40. It satisfied both component floors, so the patched branch correctly did not add an attempt. The missing slot was lighting and pose, whose existing recovery exhausted its attempts below the identity floor. No qualifying edit-recovery opportunity has been observed yet; image quality and reward benefit remain unmeasured. One request does not establish a change from the historical 95% fill rate.

Final process inspection confirms PID 226375 online with one restart, listening on axon 18091, and the settings and deployed source hashes unchanged. The one accepted request has completed. The temporary observation process was stopped; the miner remains running.

The public dashboard snapshot at raw timestamp `2026-10-01T10:12:02` still contains 244 miners with zero scores and scaled rewards, so it currently provides no useful reward comparison. This is not proof of zero wallet payment. Neither the shared reporting issue nor the UAV reputation component is resolved by this retry patch.

Recalculate the post-deployment measurements from current logs with:

```sh
python3 audits/uid33_pe_repair_20261001/measure_requests.py
```

The tool reads only log bytes since deployment, saves filtered evidence in `live_measurement.json`, checks source and settings hashes, and reports fill, latency, pose and expression final decisions, and actual extra-retry events. It detects a truncated log; archive the deployed interval if logs rotate. It does not load a model or operate PM2. The initial assessment target is at least 30 completed requests with qualifying recovery events. Compare component delivery, normal passes, fill and latency; seek validator confirmation when grading returns. An observational comparison still cannot prove a causal reward gain.

Run `python3 audits/uid33_pe_repair_20261001/test_recovery_branch.py` to reproduce the 13 isolated checks against the deployed source and exact backup. Run `python3 audits/uid33_pe_repair_20261001/summarize_evidence.py` to reproduce the historical comparison. Full findings and their limits are in [analysis.md](analysis.md).

See `deployment.json` for the source hash, runtime checks, and restart evidence. The reviewed change is in `pose_expression_recovery.patch`. No validator, axon configuration, S3, wallet, environment secret, or real-photo workflow was modified.
