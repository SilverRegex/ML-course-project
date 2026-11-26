# Remote storage incident and partial recovery

At 2026-11-26 10:23 Beijing time, live inspection found that the original
launcher and continuation controller had exited after `ENOSPC` errors around
00:04. All eight then-active trainers also exited with write errors. GPU use by
other processes must not be interpreted as continued project training.

The mount currently reports about 1.9 TiB available. The precise cause of the
earlier write failure (transient capacity, quota, or another storage limit) is
not established. No quota utilities are available on the host.

`storage_cleanup.json` records removal of 12,468,848,092 bytes of historical
selected-artifact copies and incomplete partial files. For each of 18 existing
runs, the latest committed state was SHA256 verified and loaded with
`weights_only=True`; all selected artifacts referenced by that state were
verified and retained. Top-level checkpoints, predictions, logs, configuration,
source snapshots and latest training states were retained. Historical selected
checkpoints are no longer all available; their epoch metrics remain in logs.
This cleanup reduces storage; it does not repair the future retention policy.

The original launcher was restarted using the exact archived launch command
plus `--resume` (PID 103174). Two preceding attempts failed argument/identity
validation before training. The latest copied `state.json` reports 10 complete,
6 running, and 20 failed. Six previously unstarted jobs were launched:
geometric direct/no-interaction, conditional flow/diffusion, recurrent no-RoPE,
and recurrent Muon. Their first full pass was not yet verified at this snapshot.

The 20 failed statuses consist of eight interrupted trainers (complete latest
states retained) and twelve unstarted jobs whose pre-existing `.source`
directories cause `FileExistsError`. They require explicit recovery; no
training-quality failure should be inferred. The next-round controller remains
stopped and cannot proceed until predecessor recovery is resolved. Do not
delete its ownership records or launch a competing controller.

Completed results still favor the champion Huber control (0.477875123557).
The dual-auxiliary reconstruction scores 0.497623292679 versus its primary-only
control's 0.510318452415. These are selected local coordinate RMSE in yards,
weeks 1–16 training / 17–18 validation, 120 passes, seed 0; validation has already
been inspected. No new candidate has established superiority over the champion.
