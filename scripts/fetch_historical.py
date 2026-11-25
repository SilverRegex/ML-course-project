"""Acquire only the official 2021 competition's 2018 week-one tracking pilot.

Run with .venv-neural/bin/python -B scripts/fetch_historical.py. Authentication
is handled by kaggle.api. No credential files, configuration values, signed
URLs, rules acceptance, notebook execution, or full-season download is used.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "nfl-big-data-bowl-2021"
FILES = ("games.csv", "players.csv", "plays.csv", "week1.csv")
RAW = ROOT / "data/historical/raw/2018"
PILOT = ROOT / "runtime/historical/pilot"
LOG = ROOT / "logs/reproduction/historical_download.log"
MANIFEST = ROOT / "research/leading_sources/historical_pilot_manifest.json"
PARALLEL_THRESHOLD = 50_000_000
SAFE_HEADERS = ("Content-Length", "Content-Type", "Content-Disposition",
                "Accept-Ranges", "ETag", "Last-Modified", "Content-Encoding")


class AcquisitionError(RuntimeError):
    """A diagnostic with no request URL or authentication material."""


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def workspace_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise AcquisitionError('Acquisition destination escapes the project workspace')
    return path


def write_json(path, value):
    path = workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = workspace_path(path.with_suffix(path.suffix + ".partial"))
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def emit(event, **fields):
    record = {"time_utc": now(), "event": event, **fields}
    text = json.dumps(record, allow_nan=False)
    print(text, flush=True)
    log = workspace_path(LOG)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        stream.write(text + "\n")


def timeout_handler(signum, frame):
    raise AcquisitionError("SDK request exceeded the 60-second wall deadline")


def safe_error(error):
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None) or getattr(error, "status", None)
    record = {"error_type": type(error).__name__, "http_status": status}
    if isinstance(error, AcquisitionError):
        record["reason"] = str(error)
    elif status == 403:
        # Inspect only for a rules-specific diagnosis; never save response text.
        body = getattr(response, "text", "").lower()
        rules = any(term in body for term in ("accept the rules", "accept competition",
                                               "must join", "rules acceptance"))
        record["reason"] = ("Competition rules acceptance is required; no agreement accepted"
                            if rules else "HTTP 403 access denied; cause unconfirmed; no agreement accepted")
    elif status == 401:
        record["reason"] = "Authentication rejected; token/configuration not inspected"
    else:
        record["reason"] = "Request or validation failed; raw exception omitted to protect request internals"
    return record


def source_listing():
    import kaggle

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(60)
    response = kaggle.api.competition_list_files(COMPETITION, page_size=100)
    signal.alarm(0)
    selected = []
    for file in response.files:
        if file.name in FILES:
            selected.append({"name": file.name, "listed_uncompressed_bytes": file.total_bytes,
                             "creation_date": str(file.creation_date), "description": file.description,
                             "canonical_source_url": f"https://www.kaggle.com/api/v1/competitions/data/download/{COMPETITION}/{file.name}"})
    if {item["name"] for item in selected} != set(FILES):
        raise AcquisitionError("Official listing did not contain the four requested pilot files")
    if sum(item["listed_uncompressed_bytes"] for item in selected) >= 2_000_000_000:
        raise AcquisitionError("Pilot exceeds the authorized sub-2GB acquisition scope")
    return {"state": "complete", "retrieved_at_utc": now(), "competition": COMPETITION,
            "canonical_listing_url": f"https://www.kaggle.com/api/v1/competitions/data/list/{COMPETITION}",
            "files": selected, "more_listing_pages": bool(response.next_page_token),
            "no_signed_urls_saved": True}


def ranges_download(response, destination, size, workers):
    """Fetch disjoint ranges of the SDK-provided object without persisting its URL."""
    import requests

    destination = workspace_path(destination)
    if type(size) is not int or size <= 0 or type(workers) is not int or not 2 <= workers <= 16:
        raise AcquisitionError('Require positive transfer bytes and 2..16 range workers')
    if destination.exists():
        raise AcquisitionError('Existing range destination; refusing overwrite')
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise AcquisitionError('Encoded range response cannot prove byte offsets')
    if response.headers.get("Accept-Ranges", "").lower() != "bytes":
        raise AcquisitionError("Transfer is at least 50MB but server did not advertise byte ranges")
    url = response.request.url
    original_headers = dict(response.request.headers)
    original_headers["Accept-Encoding"] = "identity"
    validator_header = "ETag"
    validator = response.headers.get(validator_header)
    if not validator or validator.startswith('W/'):
        validator_header = "Last-Modified"
        validator = response.headers.get(validator_header)
    if not validator:
        raise AcquisitionError('Parallel ranges require a strong ETag or Last-Modified identity')
    response.close()
    part_size = (size + workers - 1) // workers
    ranges = [(index, index * part_size, min(size, (index + 1) * part_size) - 1)
              for index in range(workers) if index * part_size < size]
    deadline = time.monotonic() + 600

    def fetch(item):
        index, start, end = item
        headers = original_headers.copy()
        headers["Range"] = f"bytes={start}-{end}"
        headers["If-Range"] = validator
        part = workspace_path(destination.with_suffix(destination.suffix + f".range{index}"))
        with requests.get(url, headers=headers, stream=True, timeout=(20, 30)) as result:
            if result.status_code != 206:
                raise AcquisitionError(f"Parallel range returned HTTP {result.status_code}, expected 206")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", result.headers.get("Content-Range", ""))
            if not match or tuple(map(int, match.groups())) != (start, end, size):
                raise AcquisitionError("Parallel range identity/offset mismatch")
            if result.headers.get(validator_header) != validator:
                raise AcquisitionError('Parallel range source validator changed or is absent')
            if result.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                raise AcquisitionError('Encoded range response cannot prove byte offsets')
            if result.headers.get('Content-Length') != str(end - start + 1):
                raise AcquisitionError('Parallel range Content-Length mismatch')
            transferred = 0
            with part.open("xb") as stream:
                for chunk in result.iter_content(1024 * 1024):
                    if time.monotonic() > deadline:
                        raise AcquisitionError("Parallel transfer exceeded its ten-minute deadline")
                    if chunk:
                        transferred += len(chunk)
                        if transferred > end - start + 1:
                            raise AcquisitionError('Range body exceeds requested bytes')
                        stream.write(chunk)
        if part.stat().st_size != end - start + 1:
            raise AcquisitionError("Downloaded range length mismatch")
        return index, part

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = dict(pool.map(fetch, ranges))
    with destination.open("xb") as stream:
        for index in sorted(parts):
            with parts[index].open("rb") as part:
                shutil.copyfileobj(part, stream, 4 * 1024 * 1024)
    for path in parts.values():
        path.unlink()


def download_response(response, destination, range_workers, transport):
    """Bound one payload response without retries, using actual identity-encoded bytes."""
    destination = workspace_path(destination)
    size = response.headers.get('Content-Length')
    try:
        if getattr(response, 'status_code', getattr(response, 'status', 200)) != 200:
            raise AcquisitionError('Initial payload response must be HTTP 200')
        if size is None or not str(size).isdigit() or not 0 < int(size) < 2_000_000_000:
            raise AcquisitionError('Require positive Content-Length below the authorized 2GB scope')
        if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
            raise AcquisitionError('Encoded payload cannot be verified against Content-Length')
        if destination.exists():
            raise AcquisitionError('Existing payload destination; refusing overwrite')
        size = int(size)
        transport['actual_transfer_content_length'] = size
        transport['headers'] = {key: response.headers[key] for key in SAFE_HEADERS if key in response.headers}
        if size >= PARALLEL_THRESHOLD:
            transport.update(mode='parallel disjoint byte ranges', range_workers=range_workers)
            ranges_download(response, destination, size, range_workers)
        else:
            transport['mode'] = 'ordinary bounded streaming; transport below 50MB'
            deadline, transferred = time.monotonic() + 600, 0
            # SDK responses can be either requests.Response or urllib3.HTTPResponse.
            chunks = (response.iter_content(1024 * 1024) if hasattr(response, 'iter_content')
                      else iter(lambda: response.read(1024 * 1024), b''))
            with destination.open('xb') as stream:
                for chunk in chunks:
                    if time.monotonic() > deadline:
                        raise AcquisitionError('Streaming transfer exceeded its ten-minute deadline')
                    if chunk:
                        transferred += len(chunk)
                        if transferred > size:
                            raise AcquisitionError('Streaming body exceeds Content-Length')
                        stream.write(chunk)
        if destination.stat().st_size != size:
            raise AcquisitionError('Transport bytes differ from server Content-Length')
    finally:
        response.close()


def csv_schema(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames
        if not columns or any(not name.strip() for name in columns) or len(set(columns)) != len(columns):
            raise AcquisitionError("CSV has absent or duplicate column names")
        rows = 0
        nulls = {name: 0 for name in columns}
        sample = None
        for row in reader:
            if None in row:
                raise AcquisitionError("CSV row has more fields than its header")
            if any(value is None for value in row.values()):
                raise AcquisitionError('CSV row has fewer fields than its header')
            if sample is None:
                sample = row
            for name in columns:
                if row.get(name) in (None, "", "NA", "NaN"):
                    nulls[name] += 1
            rows += 1
        if rows == 0:
            raise AcquisitionError("CSV has no data rows")
    return {"columns": columns, "row_count": rows, "null_counts": nulls,
            "first_row_for_schema_validation": sample}


def finish_csv(name, folder, listed_bytes, transport):
    if name not in FILES or type(listed_bytes) is not int or listed_bytes <= 0:
        raise AcquisitionError('Require an approved filename and positive listed CSV bytes')
    folder = workspace_path(folder)
    candidates = [folder / name, folder / (name + ".zip")]
    present = [path for path in candidates if path.is_file()]
    if len(present) != 1:
        raise AcquisitionError("Expected exactly one canonical file or server-side single-file ZIP")
    downloaded = present[0]
    transport.update(actual_downloaded_bytes=downloaded.stat().st_size,
                     downloaded_sha256=digest(downloaded), downloaded_filename=downloaded.name)
    raw = workspace_path(RAW)
    target = workspace_path(raw / name)
    raw.mkdir(parents=True, exist_ok=True)
    staging = workspace_path(folder / (name + ".extracted"))
    if staging.exists():
        raise AcquisitionError('Existing extraction staging file; refusing overwrite')
    if downloaded.suffix == ".zip":
        with zipfile.ZipFile(downloaded) as archive:
            members = [item for item in archive.infolist() if not item.is_dir()]
            if len(members) != 1 or members[0].filename != name:
                raise AcquisitionError("Server wrapper contains unexpected archive members")
            if members[0].file_size != listed_bytes:
                raise AcquisitionError("ZIP member size differs from official listing")
            # Reading to EOF verifies the member CRC; no extractall/path traversal.
            with archive.open(members[0]) as stream, staging.open("xb") as output:
                shutil.copyfileobj(stream, output, 4 * 1024 * 1024)
            transport["server_auto_compressed"] = True
            transport["zip_crc32"] = f"{members[0].CRC:08x}"
    else:
        shutil.copyfile(downloaded, staging)
        transport["server_auto_compressed"] = False
    if staging.stat().st_size != listed_bytes:
        raise AcquisitionError("Extracted CSV bytes differ from official listing")
    schema = csv_schema(staging)
    if target.exists():
        if digest(target) != digest(staging):
            raise AcquisitionError("Existing historical CSV differs; refusing overwrite")
        staging.unlink()  # Preserve the bytes and metadata of an identical existing file.
    else:
        staging.replace(target)
    return {"name": name, "state": "complete", "path": str(target.relative_to(ROOT)),
            "bytes": target.stat().st_size, "sha256": digest(target),
            "transport": transport, "schema": schema}


def acquire_file(name, range_workers):
    import kaggle

    listing = json.loads((PILOT / "listing.json").read_text())
    item = next(value for value in listing["files"] if value["name"] == name)
    if name not in FILES:
        raise AcquisitionError('Only the four approved pilot filenames are supported')
    folder = workspace_path(PILOT / "downloads" / name.removesuffix(".csv"))
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.glob(name + "*")):
        raise AcquisitionError("Existing partial transport found; inspect it before a new request")
    transport = {"sdk_operation": "kaggle.api.competition_download_file",
                 "canonical_source_url": item["canonical_source_url"],
                 "parallel_threshold_bytes": PARALLEL_THRESHOLD, "retry_count": 0}
    original = kaggle.api.download_file

    def bounded_transfer(response, outfile, http_client, quiet=True, resume=False, **kwargs):
        signal.alarm(0)  # The SDK request completed; transfer has a separate deadline.
        destination = workspace_path(outfile)
        if not destination.is_relative_to(folder):
            raise AcquisitionError("SDK download destination escapes the explicit workspace directory")
        download_response(response, destination, range_workers, transport)
        write_json(PILOT / (name + ".transport.json"), transport)

    kaggle.api.download_file = bounded_transfer
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(60)
    try:
        kaggle.api.competition_download_file(COMPETITION, name, path=str(folder),
                                           force=True, quiet=True, unzip=False)
    finally:
        signal.alarm(0)
        kaggle.api.download_file = original
    return finish_csv(name, folder, item["listed_uncompressed_bytes"], transport)


def worker(args):
    # SDK/request logs and raw exception bodies can disclose signed URLs.
    logging.disable(logging.CRITICAL)
    result_path = PILOT / ("listing_result.json" if args.worker == "list" else args.worker + ".result.json")
    try:
        result = source_listing() if args.worker == "list" else acquire_file(args.worker, args.range_workers)
        if args.worker == "list":
            write_json(PILOT / "listing.json", result)
    except Exception as error:
        result = {"state": "failed", "name": args.worker, **safe_error(error)}
    finally:
        signal.alarm(0)
    write_json(result_path, result)
    return 0 if result["state"] == "complete" else 1


def run_worker(name, range_workers):
    result_path = PILOT / ("listing_result.json" if name == "list" else name + ".result.json")
    result_path.unlink(missing_ok=True)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", name,
               "--range-workers", str(range_workers)]
    # Do not echo subprocess stderr/stdout: only sanitized result files are read.
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    started = last_progress = time.monotonic()
    limit = 65 if name == "list" else 900
    while process.poll() is None:
        elapsed = time.monotonic() - started
        if elapsed > limit:
            process.kill()
            process.wait()
            return {"name": name, "state": "failed", "error_type": "worker_timeout",
                    "reason": f"Worker exceeded its {limit}-second deadline"}
        if time.monotonic() - last_progress >= 15:
            folder = PILOT / "downloads" / name.removesuffix(".csv")
            downloaded = sum(path.stat().st_size for path in folder.glob("*") if path.is_file())
            emit("download_progress", name=name, elapsed_seconds=round(elapsed, 1),
                 local_transport_bytes=downloaded)
            last_progress = time.monotonic()
        time.sleep(0.5)
    if not result_path.is_file():
        return {"name": name, "state": "failed", "error_type": "worker_exit",
                "exit_code": process.returncode, "reason": "No sanitized worker result produced"}
    return json.loads(result_path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true", help="List official pilot bytes without downloading")
    parser.add_argument("--files", nargs="+", choices=FILES, default=list(FILES),
                        help="Restrict this invocation to approved pilot files; default is all four")
    parser.add_argument("--range-workers", type=int, default=8)
    parser.add_argument("--worker", choices=["list", *FILES], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 2 <= args.range_workers <= 16:
        parser.error("range-workers must be between 2 and 16")
    if len(set(args.files)) != len(args.files):
        parser.error("files must not contain duplicates")
    workspace_path(PILOT).mkdir(parents=True, exist_ok=True)
    if args.worker:
        return worker(args)
    git_commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    manifest = {"schema_version": 1, "started_at_utc": now(), "competition": COMPETITION,
                "competition_url": f"https://www.kaggle.com/competitions/{COMPETITION}",
                "data_season": 2018, "approved_pilot_files": list(FILES), "requested_files": args.files,
                "source_git_commit": git_commit, "script_sha256": digest(Path(__file__)),
                "kaggle_package_version": importlib.metadata.version("kaggle"),
                "credentials": "SDK-managed; token/config values never read or logged",
                "rules_accepted_by_script": False, "files": []}
    emit("historical_pilot_started", requested_files=args.files, metadata_only=args.metadata_only)
    listing = run_worker("list", args.range_workers)
    if listing["state"] != "complete":
        manifest.update(state="failed", listing=listing, completed_at_utc=now())
        write_json(MANIFEST, manifest)
        emit("listing_failed", **{key: value for key, value in listing.items() if key != "state"})
        return 1
    manifest["official_listing"] = listing
    manifest["total_listed_uncompressed_bytes"] = sum(file["listed_uncompressed_bytes"] for file in listing["files"])
    if args.metadata_only:
        manifest.update(state="metadata_only", completed_at_utc=now())
        write_json(MANIFEST, manifest)
        emit("metadata_ready", uncompressed_bytes=manifest["total_listed_uncompressed_bytes"])
        return 0
    write_json(MANIFEST, {**manifest, "state": "running"})
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_worker, name, args.range_workers): name for name in args.files}
        for future in as_completed(futures):
            record = future.result()
            manifest["files"].append(record)
            write_json(MANIFEST, {**manifest, "state": "running"})
            emit("file_complete" if record["state"] == "complete" else "file_failed",
                 **{key: value for key, value in record.items() if key in ("name", "bytes", "sha256", "error_type", "http_status", "reason")})
    manifest["state"] = "complete" if all(file["state"] == "complete" for file in manifest["files"]) else "incomplete"
    manifest["completed_at_utc"] = now()
    write_json(MANIFEST, manifest)
    emit("historical_pilot_finished", state=manifest["state"], manifest=str(MANIFEST.relative_to(ROOT)))
    return 0 if manifest["state"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
