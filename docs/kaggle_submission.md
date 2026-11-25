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
project modules in a top-level `code.zip`, checkpoint, training conditions and checksums. The notebook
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
