"""Archive public candidate source without executing it; requests have deadlines."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CANDIDATES = [
    "hengzheng/ntl-684-fork-native-0-45",
    "hengzheng/ntl-684-fork-native-cent-0",
    "aaronfalloon/nfl-lstm-seq2seq",
    "atl132/nfl26-sttransformer-pipeline",
]


def pull(ref):
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    owner, slug = ref.split("/")
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = owner, slug
    with kaggle.api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.get_kernel(request)
    metadata = response.metadata.to_dict()
    if response.metadata.is_private:
        raise ValueError("Candidate is not public")
    source = response.blob.source.encode("utf-8")
    if len(source) > 2_000_000:
        raise ValueError("Candidate exceeds bounded source size")
    folder = ROOT / "vendored" / owner / slug
    folder.mkdir(parents=True, exist_ok=True)
    notebook = response.metadata.kernel_type.lower() == "notebook"
    path = folder / ("source.ipynb.gz" if notebook else "source.py")
    path.write_bytes(gzip.compress(source, mtime=0) if notebook else source)
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    if notebook:
        cells = json.loads(source)["cells"]
        code = []
        for index, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                text = cell.get("source", "")
                text = text if isinstance(text, str) else "".join(text)
                code.append(f"# Original notebook cell {index}\n{text}")
        text = "\n\n".join(code) + "\n"
        (folder / "source.py").write_text(text)
    else:
        text = source.decode()
    snippets = [{"line": number, "text": line[:350]} for number, line in enumerate(text.splitlines(), 1)
                if re.search(r"nfl-big|nfl2026|nfl-2026|NoFreeLunch|tomyanabe|yuanzhe|hengzheng|Muon|RoPE|rotary|decoder|competition|kaggle/input|def train|class.*Model", line, re.I)]
    record = {
        "ref": ref, "url": f"https://www.kaggle.com/code/{ref}",
        "version": response.metadata.current_version_number,
        "kernel_id": response.metadata.id,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "operation": "authenticated read-only get_kernel, the SDK operation used by kernels_pull",
        "source_file": str(path.relative_to(ROOT)), "source_bytes": len(source),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "metadata_file": str((folder / "metadata.json").relative_to(ROOT)),
        "metadata_sha256": hashlib.sha256((folder / "metadata.json").read_bytes()).hexdigest(),
        "source_executed": False, "license": "unknown; absent from SDK metadata",
        "competition_sources": metadata.get("competitionDataSources", metadata.get("competition_data_sources")),
        "snippets": snippets[:100],
    }
    (folder / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"succeeded": True, "ref": ref, "bytes": len(source), "version": record["version"]}))


def execute(ref):
    try:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--one", ref],
                                text=True, capture_output=True, timeout=35)
        if result.returncode:
            return {"ref": ref, "succeeded": False, "exit_code": result.returncode}
        return json.loads(result.stdout.splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"ref": ref, "succeeded": False, "error": "35-second timeout"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one")
    args = parser.parse_args()
    if args.one:
        try:
            pull(args.one)
        except Exception as error:
            print(json.dumps({"succeeded": False, "ref": args.one,
                              "error_type": type(error).__name__,
                              "http_status": getattr(error, "status", None)}))
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(execute, ref) for ref in CANDIDATES]
        records = [future.result() for future in as_completed(futures)]
    (ROOT / "pull_summary.json").write_text(json.dumps(records, indent=2) + "\n")
    for record in records:
        print(record, flush=True)


if __name__ == "__main__":
    main()
