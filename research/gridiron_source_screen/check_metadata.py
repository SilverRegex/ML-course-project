"""Reproduce the organizer's file inventory without retrieving any game or practice rows."""

import csv
import hashlib
import io
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests


FOLDERS = {
    "root": "1o6DD19jWrKtSpgjxTLZrg6QgDyCvPmeS",
    "game_data": "1OuLoaLUNogqnaEhnxGIzDdCM4aEURZaW",
    "practice_data": "1hLXe6tgKq4BUivAjnNzEvxlG7n13pGnC",
}
SCHEMAS = {
    "competition_data_dictionary.csv": (
        "17sXEOAflAlOUoiXbd8RgAgx-jjYxijAT", "192b0128be0c6af4ef3d460bd96a81a188f716e526534bfaeb7bc151ab99f49e"
    ),
    "session_timestamps.csv": (
        "1zqCNnvIwIVrDugY4hDD7EpHxL677Fdw7", "b474e4022f94d0354cea9997aa8ff2bcc39d5aa40be4dd476069e9662436a26c"
    ),
}
RUSH_RELEASE = (
    "https://sourceforge.net/projects/rush2005/files/"
    "Rush%202005%20Source%20%28Linux%29/Rush2005%200.4.12c/"
)


def read_metadata(url, limit):
    with requests.get(url, stream=True, timeout=(8, 15), headers={"Accept-Encoding": "gzip, deflate"}) as response:
        response.raise_for_status()
        body = response.raw.read(limit + 1, decode_content=True)
    if len(body) > limit:
        raise ValueError(f"Metadata response exceeded {limit} bytes")
    return body


def folder_entries(folder_id):
    page = read_metadata(f"https://drive.google.com/drive/mobile/folders/{folder_id}?hl=en", 256_000).decode()
    match = re.search(r"window\['_DRIVE_ivd'\] = '(.*?)';", page)
    if not match:
        raise ValueError("Public folder listing format changed")
    decoded = re.sub(r"\\x([a-fA-F0-9]{2})", lambda token: chr(int(token[1], 16)), match[1])
    return [{"id": row[0], "name": row[2], "bytes": row[13]} for row in json.loads(decoded)[0]]


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        folders = dict(zip(FOLDERS, pool.map(folder_entries, FOLDERS.values()), strict=True))
    root = {entry["name"]: entry for entry in folders["root"]}
    for name in ("game_data", "practice_data"):
        if root[name]["id"] != FOLDERS[name]:
            raise ValueError(f"Organizer folder changed for {name}")

    sheets = {}
    for name, (file_id, expected_hash) in SCHEMAS.items():
        if root[name]["id"] != file_id:
            raise ValueError(f"Organizer file changed for {name}")
        body = read_metadata(f"https://drive.usercontent.google.com/download?id={file_id}&export=download", 64_000)
        if len(body) != root[name]["bytes"] or hashlib.sha256(body).hexdigest() != expected_hash:
            raise ValueError(f"Published metadata changed for {name}")
        sheets[name] = body.decode("utf-8-sig")

    intervals = set()
    for row in csv.DictReader(io.StringIO(sheets["session_timestamps.csv"])):
        drill = json.loads(row["session_metadata_json"])
        date = datetime.fromtimestamp(drill["startTs"] / 1000, timezone.utc).date()
        if date.year == 2022:
            intervals.add((row["dataset_id"], row["session_id"], date, drill["startTs"], drill["endTs"], drill["drillType"]))
    archive = "Rush2005-0.4.12.tar.bz2"
    listing = read_metadata(RUSH_RELEASE, 256_000).decode()
    entry = json.JSONDecoder().raw_decode(listing.split("net.sf.files = ", 1)[1])[0][archive]
    result = {
        "folders": folders,
        "metadata_sha256": {name: digest for name, (_, digest) in SCHEMAS.items()},
        "tracking_dictionary_fields": [row[0] for row in csv.reader(io.StringIO(sheets["competition_data_dictionary.csv"].split("Shrine Practice and Game Zebra XY Tracking Datasets,", 1)[1])) if row],
        "practice_2022": {
            "listed_bytes": sum(entry["bytes"] for entry in folders["practice_data"] if entry["name"].startswith("2022_")),
            "metadata_dataset_ids": len({interval[0] for interval in intervals}),
            "utc_dates": sorted({interval[2].isoformat() for interval in intervals}),
            "distinct_session_intervals": len(intervals),
            "drill_labels": dict(Counter(interval[-1] for interval in intervals)),
        },
        "rush_linux_source": {"file": archive, "listing_url": RUSH_RELEASE, "publisher_sha256": entry["sha256"]},
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
