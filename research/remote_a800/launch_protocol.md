# Remote A800 launch protocol

The user authorized all t_a800 cards with enough remaining VRAM. Local GPUs remain unused. Necessary files were copied, not moved, into /AIRvePFS/dair/zcy-data/nfl-trajectory. The copied Python3.13/PyTorch2.6 CUDA12.4 environment and199MB cache are checksum verified. No credentials/global profiles were copied or changed.

The preflight checkout recorded bc9e00e. The full training checkout is releases/research-9ac4b83 at commit bc92b32; the controller-only addition did not change training source bytes. Initial local CPU regression:1571passed,45opt-in-skipped,30.50seconds. Remote driver535.129.03 must pass actual CUDA smoke; CPU evidence does not certify it.

Preflight has 22 representative configurations, 128 training plays / 32 validation plays, two passes, batch 64, seed 0, EMA 0.9 starting at the first pass. These smoke scores are not method-selection evidence. Every complete configuration is checked for finite coordinates, saved full states, source/dependency hashes and actual GPU peak.

The full queue contains 36 runs: six best-only legacy interruptions restarted from seed 0 in new directories, six deferred selective runs, and 24 current mechanisms/controls. Full runs use weeks1–16training,17–18validation,120 passes, batch 64, complete 62,758 targets. The already-inspected temporal validation is not an untouched test. Old complete scores and checkpoints are preserved.

The launcher refreshes inventory before each assignment, admits busy-compute sharing with --max-utilization 100 --idle-seconds 0, and reserves one job per card inside its queue. Per-job VRAM thresholds use measured short-run peaks plus margin. No other user process is killed. New training states save optimizer/EMA/RNG for exact continuation; the six old best-only states cannot resume exactly.

Logs: remote logs/preflight_launcher.log,logs/generative_cuda_tests.log, and checkout out/neural/remote_a800_preflight/{logs,state.json,monitor.jsonl}. Run receipts are copied back to research/remote_a800. Further official submissions are outside this launch.

Initial full-queue receipt: pid 115252, eight active cards, zero failed jobs and zero observed skipped optimizer steps. As of the first monitoring window all eight completed at least one pass. Estimated first-wave runtimes are about 1.5–2.5 hours for most models, about 5 hours for dynamic relation models, subject to shared load. Generative CUDA sampler/optimizer replay passed 6 tests; exact CUDA full trainer pass-boundary continuation is not yet certified. CPU end-to-end continuation evidence is separate.
