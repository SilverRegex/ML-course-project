"""Verify handoff hashes and pooled game metrics using only the standard library."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/project_handoff_manifest.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def artifact_path(name):
    path = (ROOT / name).resolve()
    require(path.is_relative_to(ROOT), f"Path outside repository: {name}")
    return path


def read_json(name):
    return json.loads(artifact_path(name).read_text())


def nested(value, keys):
    for key in keys:
        value = value[key]
    return value


def verify_game_metrics(check):
    with artifact_path(check["games"]).open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get("scope", "all") == "all"]
    require(len(rows) == check["game_count"], f"Wrong game count: {check['games']}")
    require(len({row["game_id"] for row in rows}) == len(rows), "Duplicate game")
    count = sum(int(row["rows"]) for row in rows)
    require(count == check["row_count"], f"Wrong row count: {check['games']}")
    reported = nested(read_json(check["result"]), check["metric_path"])
    divisor = check["coordinates_per_error_sum"]
    require(divisor in (1, 2), "Unsupported coordinate error aggregation")
    for column, expected in reported.items():
        observed = math.sqrt(math.fsum(float(row[column]) for row in rows) / (count * divisor))
        require(math.isfinite(observed) and abs(observed - expected) <= 1e-12,
                f"Pooled RMSE mismatch: {check['games']}:{column}")
    return len(reported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-model-archive", action="store_true",
                        help="Also require and hash the separately stored final inference ZIP")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    require(manifest["schema_version"] == 1, "Unsupported handoff manifest")
    for name, expected in manifest["files"].items():
        path = artifact_path(name)
        require(path.is_file() and sha256(path) == expected, f"Missing or changed file: {name}")
    metrics = sum(verify_game_metrics(check) for check in manifest["game_metric_checks"])
    result = read_json(manifest["official_result"])
    require(result["reference"] == 59065910 and result["status"] == "COMPLETE"
            and result["private_score"] == "0.47005"
            and result["all_weeks_refit"] is True and result["training_rows"] == 561607,
            "Unexpected final official result")
    package = read_json("research/final_ensemble/acceptance/official/package.json")
    require(package["manifest_sha256"] == result["manifest_sha256"]
            and package["archive_sha256"] == manifest["model_archive"]["sha256"],
            "Official manifest or archive binding differs")
    if args.check_model_archive:
        archive = manifest["model_archive"]
        path = artifact_path(archive["path"])
        require(path.is_file() and path.stat().st_size == archive["bytes"]
                and sha256(path) == archive["sha256"], "Missing or changed final model archive")
    print(json.dumps({"verified_files": len(manifest["files"]),
                      "reconstructed_pooled_metrics": metrics,
                      "official_submission": result["reference"],
                      "model_archive_checked": args.check_model_archive}, indent=2))


if __name__ == "__main__":
    main()
