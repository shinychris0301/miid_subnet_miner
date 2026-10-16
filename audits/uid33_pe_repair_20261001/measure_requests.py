"""Read post-deployment miner events without loading a model or touching PM2.

Run again after at least 30 completed requests to assess the retry change.
Only filtered scores and timing are saved; prompts and images are excluded.
"""
import datetime
import collections
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
deployment = json.loads((ROOT / "deployment.json").read_text())
log = REPO / "miner.log"
offset = deployment["restart_log_offset"]
if log.stat().st_size < offset:
    raise SystemExit("miner.log rotated or shrank; archived logs are needed for this deployment.")

ansi = re.compile(r"\x1b\[[0-9;]*[mK]")
active = None
completed = []
components = {}
errors = []
recoveries = []
with log.open("rb") as handle:
    handle.seek(offset)
    for raw in handle:
        if len(raw) > 5000 or not raw.endswith(b"\n"):
            continue
        line = ansi.sub("", raw.decode(errors="replace")).strip()
        if "Phase 4: generate (priority-first" in line:
            active = {"started_local": line[:19], "evals": [], "finals": [], "recovery": []}
            components = {}
        elif "Phase4EditGate |" in line and active is not None:
            variation = re.search(r"type=([^ |]+)", line).group(1)
            components[variation] = {
                name: {"score": float(score), "floor": float(floor)}
                for name, score, floor in re.findall(r"([a-z_]+):([0-9.]+)/([0-9.]+)", line)
            }
        elif "Phase4Eval |" in line and active is not None:
            event = {key: value.strip() for key, value in re.findall(r"\b(\w+)=([^|]+)", line)}
            event.update(timestamp_local=line[:19], components=components.get(event["type"], {}))
            active["evals"].append(event)
        elif "Phase4PEEditRecovery |" in line:
            event = {"timestamp_local": line[:19], "detail": line.split("Phase4PEEditRecovery", 1)[1].strip()}
            recoveries.append(event)
            if active is not None:
                active["recovery"].append(event)
        elif "Phase4Final |" in line and active is not None:
            event = dict(re.findall(r"\b(\w+)=([^ ]+)", line))
            event["timestamp_local"] = line[:19]
            active["finals"].append(event)
        elif "Phase4Pass" in line and "| error" in line:
            errors.append(line[:2000])
        elif "Phase4Complete | submitted_count=" in line and active is not None:
            event = dict(re.findall(r"\b(\w+)=([^ ]+)", line))
            active.update(completed_local=line[:19], submitted=int(event["submitted_count"]),
                          requested=int(event["requested_count"]), elapsed_s=float(event["elapsed_s"]),
                          remaining_s=float(event["remaining_s"]), missing=line.split("missing=", 1)[-1])
            completed.append(active)
            active = None

pe_finals = [event for request in completed for event in request["finals"]
             if event.get("type") == "pose_edit+expression_edit"]
summary = {
    "observed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "completed_requests": len(completed),
    "initial_30_request_target_met": len(completed) >= 30,
    "full_requests": sum(request["submitted"] == request["requested"] for request in completed),
    "slot_fill_fraction": (sum(request["submitted"] for request in completed)
                           / sum(request["requested"] for request in completed)) if completed else None,
    "mean_elapsed_s": statistics.mean(request["elapsed_s"] for request in completed) if completed else None,
    "median_elapsed_s": statistics.median(request["elapsed_s"] for request in completed) if completed else None,
    "completed_requests_with_extra_PE_retry": sum(bool(request["recovery"]) for request in completed),
    "extra_PE_retry_events": len(recoveries),
    "PE_final_decision_counts": dict(collections.Counter(event["decision"] for event in pe_finals)),
    "mean_PE_final_identity": statistics.mean(float(event["adaface"]) for event in pe_finals)
        if pe_finals else None,
    "generation_error_count": len(errors),
    "deployed_source_unchanged": hashlib.sha256((REPO / "neurons/miner.py").read_bytes()).hexdigest()
        == deployment["deployed_source_sha256"],
    "settings_file_unchanged": hashlib.sha256((REPO / ".miner_env_vars").read_bytes()).hexdigest()
        == deployment["unchanged_env_sha256"],
}
result = dict(summary=summary, requests=completed, active_request=active,
              pe_edit_recovery_events=recoveries, generation_errors=errors)
destination = ROOT / "live_measurement.json"
destination.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print("Saved filtered request evidence to", destination)
