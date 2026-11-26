# Storage and scheduler incident recovery

The 2026-11-26 recovery uses `scripts/recover_remote_round.py` against the frozen
36-job round. It takes the original launcher lock, preserves original source,
plan, launch records, model hyperparameters, outputs, and completed results.
Its separate ledger records live-process adoption, every continuation command,
process creation identity, orphan snapshot hashes, quarantine paths, and cleanup.
The old scheduler must first be stopped by verified command/PID/create time;
trainer children are independent sessions and remain running.

Eight interrupted trainers continue from their last verified complete pass
using exactly their original command plus `--resume`. Physical GPU assignment
and recorded environment remain fixed. New files from an uncommitted pass are
quarantined before continuation. The trainer rechecks source/data/config/state
identities, restores optimizer/EMA/RNG, and records discarded uncommitted epoch
log entries. Complete CLI CUDA continuation is not certified bitwise equal.

Twelve never-launched jobs have incomplete source snapshots without manifests.
They are explicitly hashed and quarantined rather than silently reused. Their
first launches retain the frozen original sources and plan configuration.
Five healthy trainers are adopted without restarting. The unstable Muon job
was deliberately stopped and remains failed with the incident evidence; it is
not silently retuned or counted as successful. A revised optimizer recipe will
use a separately named experiment and explicit numerical checks.

For active old trainers, the recovery controller prunes only selection
directories strictly older than the observed committed pass, excluding all
artifacts referenced by that state. All selected files are hash checked before
cleanup. Top-level best models, predictions, logs, sources, latest state, and
in-flight/current/future directories remain. New training-state code performs
this retention after atomic pointer publication. A failed pointer replacement
must leave prior selected artifacts available.

The recovery controller does not automatically retry its own failures. If it
exits, trainer children may survive; inspect them and its ledger before any
replacement scheduling. The next-iteration controller stays blocked by failed
predecessor jobs. Its old owner record must remain until explicitly reconciled.
The original filesystem ENOSPC cause is not established: global free-space
figures are not sufficient evidence of a user quota or a full storage target.

The second controller revision supports `--resume-ledger`, adopting original
and exact logged `--resume` processes by PID creation time and command. A live
handoff from PID125747 to PID25864 successfully retained all eight trainer
processes. Individual inventory, completion, retention and state-publication
errors are recorded without silently treating them as completion. Final failed
jobs produce a nonzero exit. Launch setup failure before/around process creation
still requires inspecting the ledger and live process inventory; this is not
an automatic retry service. The next research controller is deliberately still
blocked on the explicitly failed original Muon configuration, pending recorded
experiment disposition rather than pretending all36 jobs succeeded.

Crash-window hardening (`6829e69`) additionally publishes a durable launch intent
before log creation or `Popen`. Restart can reconcile a spawn without a process
receipt using the exact command, GPU environment, creation time, and output;
missing/ambiguous attempts fail per job without duplicate launch. Immutable
JSON publication now uses a synced temporary file and atomic no-overwrite hard
link, so a partial write cannot leave a visible truncated intent/receipt.
Original-process adoption does not consume its one explicit continuation.
The v3 monitor (PID40868) successfully adopted the same eight live trainers at
11:31 Beijing. Seventeen targeted recovery tests passed; the earlier 1887-test
full regression predates these last crash-window changes.
