# Standalone CPU inference for the 0.472960-yard development candidate

The [reviewed payload](../../runtime/energy_delivery/role-energy.zip) contains the inference modules and three trained weight files. The archive is 18,793,326 bytes, SHA-256 `f98d63b5f2f419eef08f2de3ba08c6afed8bafd463e0358e3e96c38b4dfcb5e7`. Two builds were byte-identical. A fresh Python process using isolated mode and one Torch thread ran the extracted files with the unmodified evaluator and the two public mock CSVs. Its IDs, row order, dtypes and both coordinates matched the repository's accepted forecast exactly on all 5,837 requests in 143 plays. No training cache, weekly target files, or archived predictions were placed in the extracted project. The scorer in the parent process compared the completed output to the existing mock artifact. No official score or submission is implied. [Validation receipt](receipt.json) · [Model and development scores](../role_corridor_energy/README.md)

Extract the archive into an empty directory. The command below uses the Python environment identified in the archive's manifest and a separately supplied directory containing the official `kaggle_evaluation` package and its input CSVs. Run in a fresh writable directory to keep the gateway output separate from the payload. Dependencies and official evaluator are not included in the ZIP.

```bash
CUDA_VISIBLE_DEVICES='' no_grpc_proxy=localhost,127.0.0.1,::1 python -I /path/to/extracted/serve.py /path/to/competition --local
```

To rebuild from the project root, first obtain the hash-pinned role backbone from the [role-model study](../role_corridor/README.md). The two smaller trained heads are versioned. Then run `.venv-neural/bin/python research/energy_delivery/build.py <new.zip>` and `.venv-neural/bin/python research/energy_delivery/verify.py <new.zip> <fresh-verification-directory>`; the second command also needs the existing local gateway replay. The verification was performed in the recorded local environment, not on a second hardware platform.
