# Background continuation of the preserved research portfolio

`scripts/run_next_iteration_after_current.py` runs only in a new immutable
release under `/AIRvePFS/dair/zcy-data/nfl-trajectory/releases` on authorized
SSH host `t_a800`. It performs no local GPU work. The predecessor is fixed by
root, 36-job count, plan identity and SHA256 in
`research/next_iteration/predecessor.json`. All earlier frozen/no-player,
geometry, generation and path jobs complete first under their existing commands.

The controller then verifies completed status, budgets, immutable launch
records, source snapshots and result/checkpoint/prediction hashes. It creates
a separate two-pass CUDA preflight for every one of the 22 new configurations:
128 training plays, 32 validation plays, batch64, seed0, EMA0.9 from pass zero.
Each preflight checks four unskipped optimizer/EMA updates, complete live state,
exact cached-subset keys/labels, finite coordinates and saved-score arithmetic.
CPU analysis against the independently read full raw validation remains a
separate step; preflight is not generalization evidence or full CUDA replay.

The next full round runs from scratch for 120 passes on the existing complete
split, batch64. Source/plan/cache hashes bind preflight to full admission. Per
model family, the largest measured allocation gets 30% headroom plus1536MiB,
rounded upward to256MiB. Allocation can change with later data layouts or other
users; it is a checked admission threshold, not an external memory reservation.
Each launcher owns at most one job per GPU. Both keep 15-second per-job logs and
resource snapshots; controller state updates every30seconds. GPU inventory
refreshes before assignments, including on busy cards with sufficient memory.

A shared exclusive controller lock prevents concurrent next-round schedulers.
A persistent owner record is written before launching detached processes and
remains unresolved on failure, timeout or interruption. Releasing a lock after
a crash does not authorize replacement scheduling: the owner record requires
explicit recovery of recorded processes and the original root. Jobs are never
silently restarted, overwritten or cancelled. The full launcher must complete
a bounded startup handshake; controller stays alive monitoring the round.
The default72-hour deadline stops the controller with retained evidence, not
trainer processes. A failure needs inspection, not another fresh controller.

Example, after deploying the frozen release and checksum-identical cache:

```bash
.venv-neural/bin/python -u scripts/run_next_iteration_after_current.py \
  --current-root /AIRvePFS/dair/zcy-data/nfl-trajectory/releases/research-9ac4b83/out/neural/remote_a800_full_round
```

Launch under a detached process with its stdout/stderr redirected to an
explicit workspace log. The deployment receipt records exact command, process,
release commit, bundle checksum and paths. Artifacts under
`out/neural/next_iteration_remote/` include `controller_status.json`, preflight
and full plans/logs, preceding acceptance and new memory profiles. Remote
`.next_iteration_owner.json` records ownership, without credentials.

Independent read-only review found six concrete issues across two passes:
duplicate controller ownership, incomplete source/settings binding, unanchored
predecessor, unchecked launcher startup, release of failed ownership while
detached jobs live, and cache changes between phases. All have explicit guards.
Final bounded CPU controller/launcher checks:153passed in1.81seconds, with no
actual GPU, SSH or child-training calls in those tests. Real remote completion
and CUDA behavior remain observable runtime checks.
