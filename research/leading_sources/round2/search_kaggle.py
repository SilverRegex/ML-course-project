"""Bounded, authenticated public kernel discovery; never executes notebooks."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
COMPETITION = "nfl-big-data-bowl-2026-prediction"
AUTHORS = ["yuanzhezhou", "hengzheng", "quincyqiang", "wisley1024",
           "sayoulala", "takoihiraokazu", "tomyanabe"]


def one_query(arguments):
    import kaggle

    try:
        kernels = kaggle.api.kernels_list(**arguments)
        records = []
        for kernel in kernels or []:
            record = {name: getattr(kernel, name, None) for name in (
                "ref", "title", "author", "id", "current_version_number",
                "last_run_time", "total_votes", "is_private", "language",
                "kernel_type", "license_name", "license",
            )}
            records.append(record)
        print(json.dumps({"request_succeeded": True, "count": len(records),
                          "kernels": records}, default=str))
    except Exception as error:
        # Exception bodies can contain request internals; retain only safe status.
        print(json.dumps({"request_succeeded": False,
                          "error_type": type(error).__name__,
                          "http_status": getattr(error, "status", None)}))


def execute(label, arguments):
    started = datetime.now(timezone.utc).isoformat()
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--one", json.dumps(arguments)],
            capture_output=True, text=True, timeout=35, check=False,
        )
        if result.returncode:
            response = {"request_succeeded": False, "exit_code": result.returncode}
        else:
            response = json.loads(result.stdout.splitlines()[-1])
    except subprocess.TimeoutExpired:
        response = {"request_succeeded": False, "error_type": "35-second timeout"}
    raw = json.dumps(response, sort_keys=True, default=str).encode()
    record = {"label": label, "started_at_utc": started, "arguments": arguments,
              "operation": "authenticated kaggle.api.kernels_list",
              "response_sha256": hashlib.sha256(raw).hexdigest(), **response}
    destination = ROOT / "queries" / f"{label}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"{label}: success={response['request_succeeded']}, "
          f"count={response.get('count', 'unavailable')}", flush=True)
    for kernel in response.get("kernels", []):
        print(f"  {kernel['ref']}: {kernel['title']}", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one")
    parser.add_argument("--phase", choices=["authors", "titles"], default="authors")
    args = parser.parse_args()
    if args.one:
        one_query(json.loads(args.one))
        return
    if args.phase == "authors":
        tasks = [(f"author_{author}", {"user": author, "page": 1, "page_size": 100})
                 for author in AUTHORS]
        # A known public author's listing provides an access/filter sanity check.
        tasks.append(("positive_control_chack3", {"user": "chack3", "page": 1, "page_size": 100}))
    else:
        terms = ["2nd", "3rd", "4th", "5th", "NoFreeLunch", "T0m", "Muon", "RoPE", "decoder"]
        tasks = [(f"competition_title_{term.lower()}", {
            "competition": COMPETITION, "search": term, "page": 1, "page_size": 100,
        }) for term in terms]
        tasks += [("competition_unfiltered", {"competition": COMPETITION,
                   "page": 1, "page_size": 100, "sort_by": "voteCount"})]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(execute, label, arguments) for label, arguments in tasks]
        records = [future.result() for future in as_completed(futures)]
    (ROOT / f"{args.phase}_summary.json").write_text(json.dumps(records, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
