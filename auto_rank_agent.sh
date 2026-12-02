1. fetch_metrics → uid33_latest.txt  (fail → log and exit)
2. need_patch.py → 0 or 1
3. if 0: log HOLD; exit
4. if last patch < 2h: log WAIT; exit
5. git status clean enough to commit
6. codex exec --full-auto + AGENT.md + metrics
7. if git diff nonempty: commit + restart_miner.sh
8. write LAST_PATCH_TS
