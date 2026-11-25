# Official 2018 tracking pilot acquisition

Snapshot: 2026-11-25. The source is the
[NFL Big Data Bowl 2021 competition](https://www.kaggle.com/competitions/nfl-big-data-bowl-2021),
which supplies 2018 tracking. This is the older dataset described in the
final-third writeup; it is distinct from the older 2023 competition referenced
by final fifth. This acquisition includes **only** three metadata CSVs and
`week1.csv`, not a full season or a prepared training dataset.

## Current result

**Official file listing succeeded; all four file download requests returned
HTTP 403. No CSV was acquired, and real schemas are not ready for the builder.**
The week-one request was a direct authenticated SDK preflight. It was not
repeated unchanged. The three metadata files were then attempted individually
as distinct authenticated requests and also failed. Error bodies did not
establish a specific cause. Access to the current prediction competition does
not establish access to this separate historical competition.

No credentials were read or printed, no signed URLs were saved, and no
competition rules were accepted. If access requires a new rules agreement, the
user must explicitly accept it through Kaggle; this script does not perform
that action. Otherwise investigate the account's historical-file entitlement
or service access before a new attempt. HTTP 403 alone is not proof of a rules
problem. No mirror, unrelated dataset or inferred schema was substituted.

| Official file | Listed uncompressed bytes | Download outcome |
|---|---:|---|
| `games.csv` | 10,451 | HTTP 403 |
| `players.csv` | 71,358 | HTTP 403 |
| `plays.csv` | 4,979,613 | HTTP 403 |
| `week1.csv` | 125,378,352 | HTTP 403 preflight |
| Total approved pilot | **130,439,774** | No data downloaded |

The official listing gives creation timestamps on 2020-10-09. It provides no
upstream content checksum or explicit file-version identifier. Listing size
and creation date are recorded as source metadata; neither is an integrity
hash. The small
[provenance manifest](../research/leading_sources/historical_pilot_manifest.json)
records the authenticated operation, exact canonical source endpoints,
listing metadata, script hash, current source commit and sanitized failures.
The script hash identifies this downloader, not an upstream data release.
No downloaded-content hash is asserted for a missing file.

## Workspace locations and reproducible command

The acquisition script is [fetch_historical.py](../scripts/fetch_historical.py).
It uses the parent's installed `.venv-neural` and configured `kaggle.api`
authentication. It does not install packages or inspect token/configuration
values. All paths resolve within the repository, independent of shell cwd:

- Final canonical CSVs: `data/historical/raw/2018/`.
- Listing, sanitized worker results, downloaded ZIPs and range parts:
  `runtime/historical/pilot/`.
- Durable progress/failure log:
  `logs/reproduction/historical_download.log`.
- Small provenance manifest:
  `research/leading_sources/historical_pilot_manifest.json`.

`runtime/` and `data/historical/raw/` are already ignored by the parent.
No ignore file was changed in this task. Keep raw data and transport artifacts
out of version control; the manifest and script remain reviewable small files.

After an actual access-state change, the parent can run the approved pilot:

```bash
.venv-neural/bin/python -B scripts/fetch_historical.py
```

For an official-listing-only inspection:

```bash
.venv-neural/bin/python -B scripts/fetch_historical.py --metadata-only
```

`--files` can select any subset of the **four approved names**. It cannot
request additional weeks. For example, the completed attempt in this task was:

```bash
.venv-neural/bin/python -B scripts/fetch_historical.py \
  --files games.csv players.csv plays.csv
```

Do not repeat a failed request unchanged. If a prior transport produced partial
files, inspect them before rerunning; the script refuses to silently overwrite
existing partial transport artifacts. The current failures produced no data
payload. Nothing is training-ready simply because listing metadata is present.

## Transport and integrity controls

Each SDK metadata/download request has a **60-second wall deadline** in its
worker. The parent kills a stuck listing worker after 65 seconds and a download
worker after 15 minutes. Transfer progress is emitted every 15 seconds, so the
script can run under the parent's existing background supervision with the
retained log. File requests run concurrently; no retry queue repeats identical
failures. The payload hook uses bounded ordinary streaming or disjoint ranges
without a retry loop. Both have a ten-minute deadline checked while consuming
chunks; range requests also use 20-second connection and 30-second read timeouts.
The worker deadline remains the limit if a stream stalls between chunks.

The script calls `kaggle.api.competition_download_file` with an explicit
workspace destination. An in-process hook checks the SDK's response headers
before choosing transport. Low-level JSON/log/payload/range/extraction write
APIs also resolve destinations and reject workspace escapes, including existing
symlink escapes. Signed URLs and request authentication headers are
used only in memory and never logged or persisted. Safe provenance headers are
content length/type/disposition, byte-range capability, ETag, Last-Modified and
content encoding. Raw subprocess output and raw exception bodies are suppressed;
only sanitized result records reach the log.

Kaggle may auto-wrap a large CSV as `<name>.csv.zip`. The **actual transmitted
Content-Length**, not the uncompressed listing size, determines parallelism:

- Actual transfer below 50,000,000 bytes: ordinary bounded streaming of the SDK response is
  permitted, including a compressed week-one ZIP that falls below the threshold.
- Actual transfer at least 50,000,000 bytes: use eight parallel disjoint HTTP
  byte ranges, configurable with `--range-workers 2..16`. Require HTTP 206 and
  exact `Content-Range` offsets/total size and per-range `Content-Length`.
  Require a strong ETag or Last-Modified for `If-Range` and the same validator
  on every returned range. A weak ETag alone is insufficient. Reject missing
  range support, missing identity, changed identity, short or oversized bodies.
- Require initial HTTP 200 and a positive Content-Length below 2 GB. Reject
  non-identity HTTP content encoding so requests' automatic decompression cannot
  invalidate byte counts or offsets. A ZIP file carried as identity bytes is
  supported separately. No
  proxy configuration is changed, and no proxy-volume exception is needed for
  the approved 130,439,774-byte uncompressed pilot.

No successful download response was obtained here, so the server's actual
auto-compression and transmitted byte count remain **unknown**. The current
metadata does not justify assuming that `week1.csv.zip` is below 50 MB.

After transfer, require file bytes to match Content-Length. For a ZIP, require
exactly one CSV member named exactly the approved filename and a member size
equal to the official listed uncompressed size. Nested or traversal filenames
are rejected. Stream extraction without `extractall`; reading to EOF
validates ZIP CRC. Require final CSV byte size to equal the listing, then record
SHA-256 hashes of the transport artifact and canonical CSV. These are local
integrity hashes, not a comparison with an unavailable upstream checksum.
Refuse replacement of an existing canonical CSV with different bytes. Identical
existing CSVs retain their inode/metadata. Existing payloads, range parts and
extraction staging files are not silently overwritten.

## Builder handoff

On successful acquisition the manifest records each exact CSV header, row
count, null counts and a sample row after parsing. It rejects absent, blank or
duplicate headers, empty tables, malformed quoting and rows with too many or
too few fields. Explicit empty fields are counted as nulls. The builder can then inspect
`games.csv`, `players.csv`, `plays.csv`, and `week1.csv` in the canonical raw
directory and align game/play/player/frame keys. This downloader does not
invent passer/receiver labels, choose a pass boundary, infer ball landing
coordinates, make forecasts, or construct pretraining targets.

**Handoff for this attempt: blocked at source download access; no real CSV
schemas available.** Parent/builder workers should consume the failure state
in the manifest and wait for verified files rather than treating prior
knowledge of column names as observed pilot evidence.

CPU-only local fixtures now exercise ordinary streaming for requests- and
urllib3-shaped responses, actual-length transport selection, disjoint range
assembly, response status/length/encoding/validator failures, stream deadlines,
workspace and symlink containment, ZIP member/size/CRC checks, strict CSV shape
and immutable canonical files. [Acquisition regressions](../tests/test_historical_acquisition.py)
disable external requests and do not import Kaggle. Commands, results and current
source hashes are retained in [CPU acceptance](../research/cpu_phase/historical_acceptance.json)
and [the test log](../logs/reproduction/cpu_historical_tests.log).

These are synthetic checks, not successful official transport evidence. Actual
response headers, server compression, usable range validators, real CSV schemas,
upstream version/authenticity and retained reconstruction counts remain unknown.
The original failed pilot manifest is unchanged; its recorded script hash refers
to that earlier attempt, while CPU acceptance identifies the corrected source.
No requests were repeated and no new agreements were accepted in this audit.
