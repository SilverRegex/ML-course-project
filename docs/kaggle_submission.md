# Kaggle submission workflow

The competition is `nfl-big-data-bowl-2026-prediction`. The local official
gateway accepts a prediction callback returning an x/y dataframe in request
order and generates `submission.parquet`. Official scoring reruns a saved
Kaggle notebook version on hidden data. A public mock file checks the interface,
not the hidden score.

## Authentication and account state

Kaggle CLI 2.2.5 is installed in the workspace's `.venv-neural`. Its Python
package currently needs `six` in addition to its declared dependencies; the
serving dependency file pins that requirement. Configure an existing Kaggle
API token through the environment, or use the CLI's OAuth login according to
the official documentation. Do not put credentials in the repository.

The account must accept the competition rules on Kaggle before submitting.
Read submission limits and the competition's late-submission availability before
uploading. GitHub authentication is independent of Kaggle authentication.

## Staging and verification

Stage the completed all-week model with the actual account username:

```bash
.venv-neural/bin/python scripts/prepare_kaggle_bundle.py \
  --run out/neural/final_all_data_seed0 --kind reference \
  --output runtime/kaggle/final_seed0 --owner YOUR_USERNAME
```

The generated model dataset contains its pinned champion source, required
project modules in a top-level `code.zip`, checkpoint, training conditions and checksums. Kaggle
expands that archive into `code/src/`; the entry point supports both layouts,
reconstructing the deterministic archive to verify its original digest. The notebook
metadata requests a private GPU kernel with Internet disabled. Dataset creation
is private by default. Preserve attribution to the archived author and verify
the dataset metadata's license selection before any public redistribution.
The top-level archive avoids the CLI's default behavior of skipping subdirectories.

Verify locally in a fresh output directory, using the official public gateway:

```bash
NFL_MODEL_BUNDLE=/absolute/path/to/runtime/kaggle/final_seed0/dataset \
NFL_COMPETITION_DATA=/absolute/path/to/data/raw \
no_grpc_proxy=localhost,127.0.0.1,::1 \
  .venv-neural/bin/python submissions/kaggle_inference.py
```

The loopback exception is needed when the server environment has proxy
variables. It changes only the launched process environment. The produced
`inference_environment.json` records the actual libraries and device; Kaggle's
runtime may differ from the local pinned training environment.

## Upload and score

After authentication and local verification, use the staged paths:

```bash
.venv-neural/bin/kaggle datasets create -p runtime/kaggle/final_seed0/dataset
.venv-neural/bin/kaggle kernels push -p runtime/kaggle/final_seed0/notebook
.venv-neural/bin/kaggle kernels status YOUR_USERNAME/nfl-course-trajectory-model-inference
.venv-neural/bin/kaggle competitions submit nfl-big-data-bowl-2026-prediction \
  -k YOUR_USERNAME/nfl-course-trajectory-model-inference \
  -v SUCCESSFUL_VERSION -f submission.parquet \
  -m "Full labeled-data fit; fixed budget from temporal validation"
.venv-neural/bin/kaggle competitions submission SUBMISSION_REF
```

Wait for the exact kernel version to complete successfully before submitting.
Save its version, dataset version, bundle hashes, submission reference, response,
status and scores in the research artifacts. Do not overwrite model selection
results with a leaderboard score. The official CLI reports separate public and
private fields when those scores are available; an empty private field is not a
zero score.

References: [official competitions commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md),
[notebook submission tutorial](https://github.com/Kaggle/kaggle-cli/blob/main/docs/tutorials.md),
[authentication documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md).

## Recorded delivery and resumable commands

On November 25, 2026 the account `gladiabotz` authenticated successfully. The
user explicitly authorized storing their token in `~/.kaggle/access_token`
with owner-only permissions. No token is stored in this repository. The account
had already joined the competition. The competition metadata returned a daily
limit of 5; the account submission-limits endpoint returned 100 currently
allowed submissions. Actual late-submission acceptance is determined by the
submission receipt, rather than either limit alone.

The private dataset `gladiabotz/nfl-course-trajectory-model`, version 1,
contains the completed 97-pass all-label model. Delivery records are under
`research/kaggle_submission/20261125_final_seed0/`. The model checksum is
`aa5c48bbba9507ca56192c709e356dfe770db1c91b3306f59cfe540a376d34a7`.

The ordinary CLI upload stalled after its local progress bar reached 100%.
The storage server had actually accepted only 17,301,504 of 20,137,858 bytes.
`scripts/upload_kaggle_dataset.py` retains the official resumable protocol,
adds request timeouts, and stores temporary state inside the workspace. It
successfully resumed the remaining bytes and created the private dataset:

```bash
.venv-neural/bin/python -u scripts/upload_kaggle_dataset.py \
  --dataset runtime/kaggle/gladiabotz_final_seed0/dataset \
  --receipt research/kaggle_submission/20261125_final_seed0/dataset_create.json
```

Do not rerun dataset creation after a successful receipt. The following command
resumes the Notebook/competition stages using their saved receipts, so a restart
does not create another Notebook version or competition submission:

```bash
.venv-neural/bin/python -u scripts/submit_kaggle.py \
  --bundle runtime/kaggle/gladiabotz_final_seed0 \
  --records research/kaggle_submission/20261125_final_seed0 \
  --output runtime/kaggle/gladiabotz_final_seed0/kernel_output \
  --local-submission out/neural/gateway_final_all/submission.parquet \
  >> logs/reproduction/kaggle_final_submit.log 2>&1
```

The script requests a fixed dataset version, waits for the exact Notebook version,
downloads its public mock predictions, checks every request ID and requires
coordinates to agree with verified local serving within 0.001 yards. Only then
does it create the official code submission and poll its public/private score
fields. Public mock verification remains distinct from hidden-data scoring.
The saved original receipts retain the API's `/code/owner/slug` reference form;
the CLI uses `owner/slug`. Eleven focused checks cover staging, resumable
uploads, prediction agreement, fixed versions and duplicate-submission
prevention. A twelfth check covers Kaggle's automatic ZIP expansion. The server
metadata displays the dataset slug without its version even after a versioned
push; the bundle's immutable model/code digests remain the enforced guarantee.

Notebook version 1 was superseded before competition submission because the
dataset file listing exposed automatic ZIP extraction. Version 2 uses the
compatible entry point and its remotely downloaded source matches the repository
exactly. The full public gateway also passed locally with that extracted layout:
5,837 requested IDs in exact order, finite predictions, and a maximum coordinate
difference of 0.0000057103 yards against the previously verified GPU output.
These are interface and numerical checks, not an official score.

GPU Notebook version 2 stayed queued. The identical model was therefore run in
the private CPU Notebook `gladiabotz/nfl-course-trajectory-model-cpu-inference`.
CPU version 1 exposed Kaggle's current competition mount under
`/kaggle/input/competitions/`; version 2 supports this path and the earlier
mount. Its public gateway run completed successfully. All 5,837 requests were
covered, with a maximum coordinate difference of 0.0000076137 yards from the
verified local GPU output. Remote versions were PyTorch 2.11.0+cpu, NumPy 2.1.3,
pandas 2.3.3, Polars 1.35.2 and PyArrow 23.0.1. The remote source was downloaded
and matched the repository exactly.

Kaggle accepted CPU Notebook version 2 as official submission **58873688** on
November 25, 2026 at 07:08:19 UTC. This is direct confirmation of late-submission
availability for this account. Scoring completed about 8.6 minutes later with
**private RMSE 0.47854 yards**, status `COMPLETE`, and no error. The public-score
field is `0.00000`. Its interpretation is not established by the API receipt;
it is preserved without treating it as zero prediction error. Detailed receipts and runtime logs
are in `research/kaggle_submission/20261125_final_seed0/cpu_alternative/`.
The live log is `logs/reproduction/kaggle_cpu_final_submit.log`. To resume
polling, use the earlier command with `gladiabotz_cpu_final_seed0` in both
runtime paths and add `/cpu_alternative` to the records path. Do not start the
GPU submission runner as well: the existing CPU submission already evaluates
the same model. Fourteen focused delivery tests now pass, including both
competition mount layouts. The concise final record is
`research/kaggle_submission/20261125_final_seed0/official_result.json`. No
additional submissions were made after this result and no ranking is inferred
from the historical leaderboard.
