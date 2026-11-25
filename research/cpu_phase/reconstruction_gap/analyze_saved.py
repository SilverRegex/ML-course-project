"""Bounded CPU audit of two completed runs; never import or evaluate a model."""

import ast
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "research/cpu_phase/reconstruction_gap"
LOG = ROOT / "logs/reproduction/cpu_reconstruction_gap.log"
KEYS = ["game_id", "play_id", "nfl_id", "frame_id"]
NAMES = {
    "second": "second_recurrent_huber_seed0",
    "champion": "champion_physical_huber_seed0",
}
INPUTS = {}


def log(message):
    text = f"{datetime.now(timezone.utc).isoformat()} {message}"
    print(text, flush=True)
    with LOG.open("a") as stream:
        stream.write(text + "\n")


def read(path, expected=None):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    before = path.stat()
    payload = path.read_bytes()
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns, before.st_ino) == (
        after.st_size, after.st_mtime_ns, after.st_ino
    ), f"Input changed during snapshot: {path}"
    digest = hashlib.sha256(payload).hexdigest()
    assert expected is None or digest == expected, f"Input hash mismatch: {path}"
    relative = str(path.relative_to(ROOT))
    INPUTS[relative] = {"sha256": digest, "bytes": len(payload)}
    log(f"READ {relative} bytes={len(payload)} sha256={digest}")
    return payload


def canonical(frame, keys=KEYS):
    assert len(frame) and set(keys) <= set(frame)
    frame = frame.copy()
    for key in keys:
        values = frame[key]
        assert values.notna().all()
        text = values.astype(str)
        assert text.str.fullmatch(r"[0-9]+").all(), f"Invalid integer key: {key}"
        frame[key] = text.astype("int64")
        assert frame[key].gt(0).all()
    assert not frame.duplicated(keys).any(), f"Duplicate keys: {keys}"
    return frame.sort_values(keys).reset_index(drop=True)


def rmse(values):
    return float(np.sqrt(np.sum(values) / (2 * len(values))))


def write_csv(name, frame):
    path = DEST / name
    frame.to_csv(path, index=False, float_format="%.17g")
    log(f"WRITE {path.relative_to(ROOT)} rows={len(frame)}")


def grouped(truth, errors, columns):
    frame = truth[columns].copy()
    for short, values in errors.items():
        frame[f"{short}_squared_error_sum"] = values
    aggregations = {"target_rows": ("second_squared_error_sum", "size")}
    aggregations.update({f"{short}_squared_error_sum": (f"{short}_squared_error_sum", "sum")
                         for short in NAMES})
    result = frame.groupby(columns, observed=True, sort=True).agg(**aggregations).reset_index()
    result["coordinate_count"] = 2 * result["target_rows"]
    for short in NAMES:
        result[f"{short}_rmse_yards"] = np.sqrt(
            result[f"{short}_squared_error_sum"] / result["coordinate_count"]
        )
    result["second_minus_champion_rmse_yards"] = result.second_rmse_yards - result.champion_rmse_yards
    result["second_minus_champion_squared_error_sum"] = (
        result.second_squared_error_sum - result.champion_squared_error_sum
    )
    total_excess = float(np.sum(errors["second"] - errors["champion"]))
    result["share_of_total_excess_squared_error"] = result.second_minus_champion_squared_error_sum / total_excess
    return result


def main():
    log("COMMAND " + " ".join(sys.argv))
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "GPU visibility must be disabled"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert 1 <= int(os.environ[name]) <= 4, f"Invalid CPU thread limit: {name}"
    summary = json.loads(read(ROOT / "research/cpu_phase/completed_comparison/comparison.json"))
    csvs = {}
    for name, digest in summary["output_csv_sha256"].items():
        csvs[name] = pd.read_csv(io.BytesIO(read(ROOT / "research/cpu_phase/completed_comparison" / name, digest)))

    sources = [
        "src/nfl_recurrent_delta.py", "src/nfl_champion.py", "src/nfl_leading_dataset.py",
        "src/nfl_leading_objectives.py", "src/nfl_robust_losses.py", "src/nfl_target_interaction.py",
        "src/nfl_rope_recurrent.py", "scripts/train_leading.py", "scripts/analyze_leading.py",
        "scripts/train_champion_reference.py",
        "research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py",
        "research/public_solutions/code/pankajiitr/nfl-2026-3-models/source.py",
        "research/public_solutions/code/yunsuxiaozi/nfl2026-nn-inference-final-ensemble-open/source.py",
        "docs/second_place_reconstruction.md", "docs/target_interaction_reconstruction.md",
        "docs/fifth_place_reconstruction.md", "docs/spatiotemporal_reconstruction.md",
        "docs/public_solution_findings.md", "docs/first_five_design_advantages.md",
        "docs/leading_source_availability.md", "docs/leading_source_round2.md",
        "docs/champion_reference_reproduction.md", "docs/top_places_reproduction.md",
        "docs/historical_data_reconstruction_plan.md",
        "research/cpu_phase/reconstruction_gap/analyze_saved.py",
    ]
    for name in sources:
        read(ROOT / name)

    runs = {}
    for short, name in NAMES.items():
        recorded = summary["models"][name]
        directory = Path(recorded["run_directory"])
        payloads = {filename: read(directory / filename, digest)
                    for filename, digest in recorded["artifact_sha256"].items()}
        # Checkpoint bytes are hashed only; no torch import or deserialization.
        status = json.loads(payloads["status.json"])
        conditions = json.loads(payloads["conditions.json"])
        result = json.loads(payloads["result.json"])
        epochs = [json.loads(line) for line in payloads["epochs.jsonl"].splitlines()]
        split = json.loads(payloads["split.json"])
        assert status["state"] == "complete" and status["pass"] == 120
        assert [row["pass"] for row in epochs] == list(range(1, 121))
        assert result["best_pass"] == recorded["selected_pass"]
        assert result["checkpoint_sha256"] == recorded["artifact_sha256"]["best.pt"]
        assert result["prediction_sha256"] == recorded["artifact_sha256"]["validation_predictions.parquet"]
        assert conditions == recorded["conditions"]
        source_match = {}
        for source, digest in conditions["source_sha256"].items():
            if source in INPUTS:
                source_match[source] = INPUTS[source]["sha256"] == digest
        runs[short] = {"recorded": recorded, "conditions": conditions, "status": status,
                       "epochs": epochs, "split": split, "source_matches_run": source_match,
                       "frame": pd.read_parquet(io.BytesIO(payloads["validation_predictions.parquet"]))}
    assert runs["second"]["split"] == runs["champion"]["split"]
    for name, expected_weeks in (("training", list(range(1, 17))), ("validation", [17, 18])):
        assert sorted({row["week"] for row in runs["second"]["split"][name]}) == expected_weeks
    args_second = runs["second"]["conditions"]["arguments"]
    args_champion = runs["champion"]["conditions"]["arguments"]
    condition_keys = ["seed", "batch_size", "epochs", "ema_start", "ema_decay", "loss", "huber_delta_yards",
                      "time_decay", "optimizer", "learning_rate", "weight_decay", "clip_norm", "scheduler"]
    assert all(args_second[key] == args_champion[key] for key in condition_keys)

    log("PROGRESS 1/4: completed-run coherence, source records and comparison CSV hashes verified")
    manifest = json.loads(read(ROOT / "data/cache/leading_reference/manifest.json", summary["provenance"]["manifest_sha256"]))
    manifest_files = {row["path"]: row for row in manifest["dataset_files"]}
    labels, metadata = [], []
    for week in (17, 18):
        output = f"data/raw/train/output_2023_w{week:02d}.csv"
        input_file = f"data/raw/train/input_2023_w{week:02d}.csv"
        frame = pd.read_csv(io.BytesIO(read(ROOT / output, manifest_files[output]["sha256"])),
                            usecols=KEYS + ["x", "y"], float_precision="round_trip")
        frame["week"] = week
        labels.append(frame)
        info = pd.read_csv(io.BytesIO(read(ROOT / input_file, manifest_files[input_file]["sha256"])),
                           usecols=KEYS[:3] + ["player_role", "player_to_predict", "play_direction"])
        info = canonical(info.drop_duplicates(), KEYS[:3])
        assert info.player_to_predict.dtype == bool
        metadata.append(info)
    truth = canonical(pd.concat(labels, ignore_index=True))
    metadata = canonical(pd.concat(metadata, ignore_index=True), KEYS[:3])
    truth = truth.merge(metadata, on=KEYS[:3], how="left", validate="many_to_one", indicator=True)
    assert truth._merge.eq("both").all() and truth.player_to_predict.eq(True).all()
    truth = canonical(truth.drop(columns="_merge"))
    expected_plays = canonical(pd.DataFrame(runs["second"]["split"]["validation"]), KEYS[:2])
    actual_plays = canonical(truth[KEYS[:2] + ["week"]].drop_duplicates(), KEYS[:2])
    assert expected_plays[KEYS[:2] + ["week"]].equals(actual_plays[KEYS[:2] + ["week"]])
    assert len(truth) == summary["validation_rows"] == 62758
    assert truth.game_id.nunique() == 32 and len(actual_plays) == 1559
    assert truth.frame_id.min() == 1 and truth.frame_id.max() == 32
    coordinates = truth[["x", "y"]].to_numpy(dtype="float64")
    assert np.isfinite(coordinates).all()
    errors, residuals, prediction_checks = {}, {}, {}
    for short, run in runs.items():
        frame = canonical(run["frame"])
        assert frame[KEYS].equals(truth[KEYS]), f"Full raw key mismatch: {short}"
        assert np.array_equal(frame.week, truth.week)
        assert np.array_equal(frame.play_direction, truth.play_direction)
        stored_difference = float(np.max(np.abs(frame[["x", "y"]].to_numpy() - coordinates)))
        assert stored_difference == 0.0
        predictions = frame[["pred_x", "pred_y"]].to_numpy(dtype="float64")
        assert np.isfinite(predictions).all()
        residuals[short] = predictions - coordinates
        errors[short] = np.square(residuals[short]).sum(axis=1)
        assert abs(rmse(errors[short]) - run["recorded"]["rmse_yards"]) < 1e-12
        prediction_checks[short] = {"missing_keys": 0, "extra_keys": 0, "duplicate_keys": 0,
                                    "maximum_stored_label_difference_yards": stored_difference,
                                    "rmse_yards": rmse(errors[short]), "target_rows": len(truth),
                                    "squared_error_sum": float(errors[short].sum()),
                                    "x_rmse_yards": float(np.sqrt(np.mean(residuals[short][:, 0] ** 2))),
                                    "y_rmse_yards": float(np.sqrt(np.mean(residuals[short][:, 1] ** 2)))}
    log("PROGRESS 2/4: every saved forecast aligned to full-key raw labels and raw input roles")

    tables = {}
    for label, columns in (("games_paired", ["game_id"]), ("plays_paired", KEYS[:2]),
                           ("roles_paired", ["player_role"]), ("horizon_frames_paired", ["frame_id"]),
                           ("weeks_paired", ["week"])):
        tables[label] = grouped(truth, errors, columns)
        write_csv(label + ".csv", tables[label])
    truth["horizon_band"] = pd.cut(truth.frame_id, bins=[0, 5, 10, 15, 20, 25, 32],
                                  labels=["01-05", "06-10", "11-15", "16-20", "21-25", "26-32"])
    tables["horizon_bands_paired"] = grouped(truth, errors, ["horizon_band"])
    write_csv("horizon_bands_paired.csv", tables["horizon_bands_paired"])
    # Cross-check all published group tables using freshly computed raw-label errors.
    for csv_name, label, keys in (("games.csv", "games_paired", ["game_id"]),
                                 ("plays.csv", "plays_paired", KEYS[:2]),
                                 ("roles.csv", "roles_paired", ["player_role"]),
                                 ("horizon.csv", "horizon_frames_paired", ["frame_id"])):
        for short, name in NAMES.items():
            stored = csvs[csv_name].loc[csvs[csv_name].model.eq(name)].sort_values(keys).reset_index(drop=True)
            fresh = tables[label].sort_values(keys).reset_index(drop=True)
            assert stored[keys].equals(fresh[keys])
            assert np.array_equal(stored.target_rows, fresh.target_rows)
            assert np.allclose(stored.squared_error_sum, fresh[f"{short}_squared_error_sum"], rtol=1e-12, atol=1e-10)

    games = tables["games_paired"]
    rng = np.random.default_rng(0)
    selected = rng.integers(0, len(games), size=(2000, len(games)))
    denominator = 2 * games.target_rows.to_numpy()[selected].sum(axis=1)
    differences = (
        np.sqrt(games.second_squared_error_sum.to_numpy()[selected].sum(axis=1) / denominator)
        - np.sqrt(games.champion_squared_error_sum.to_numpy()[selected].sum(axis=1) / denominator)
    )
    gap = rmse(errors["second"]) - rmse(errors["champion"])
    uncertainty = {"estimand": "pooled RMSE(second) minus pooled RMSE(champion), yards",
                   "difference_yards": gap, "relative_to_champion": gap / rmse(errors["champion"]),
                   "ci95_low_yards": float(np.quantile(differences, .025)),
                   "ci95_high_yards": float(np.quantile(differences, .975)),
                   "cluster": "game_id", "game_clusters": 32, "resamples": 2000, "seed": 0,
                   "interval": "paired percentile, conditional on selected seed-0 checkpoints",
                   "training_seed_uncertainty_estimated": False}
    stored_bootstrap = next(row for row in summary["paired_bootstrap"]
                            if row["model_a"] == NAMES["champion"] and row["model_b"] == NAMES["second"]
                            and row["comparison"] == "model_a_over_model_b")
    assert all(abs(uncertainty[key] - stored_bootstrap[key]) < 1e-12
               for key in ("ci95_low_yards", "ci95_high_yards"))
    leave_one_out = []
    for i in range(len(games)):
        remain = games.drop(index=i)
        denom = 2 * remain.target_rows.sum()
        leave_one_out.append(float(np.sqrt(remain.second_squared_error_sum.sum() / denom)
                                   - np.sqrt(remain.champion_squared_error_sum.sum() / denom)))
    uncertainty["leave_one_game_out_gap_range_yards"] = [min(leave_one_out), max(leave_one_out)]

    wins = {}
    for label, first, second in (("rows", errors["second"], errors["champion"]),
                                 ("plays", tables["plays_paired"].second_rmse_yards.to_numpy(),
                                  tables["plays_paired"].champion_rmse_yards.to_numpy()),
                                 ("games", games.second_rmse_yards.to_numpy(), games.champion_rmse_yards.to_numpy())):
        wins[label] = {"total": len(first), "second_wins": int(np.sum(first < second)),
                       "champion_wins": int(np.sum(first > second)), "ties": int(np.sum(first == second)),
                       "second_win_fraction": float(np.mean(first < second))}
    wins["plays"]["median_second_minus_champion_rmse_yards"] = float(
        tables["plays_paired"].second_minus_champion_rmse_yards.median()
    )
    excess = errors["second"] - errors["champion"]
    tail_rows = []
    row_sets = {}
    for short in NAMES:
        ordering = np.argsort(-errors[short], kind="stable")
        row_sets[short] = set(ordering[:math.ceil(.01 * len(truth))].tolist())
        for fraction in (.01, .05, .10):
            n = math.ceil(fraction * len(truth))
            chosen = ordering[:n]
            remaining = ordering[n:]
            tail_rows.append({"ranked_by_model": NAMES[short], "fraction": fraction, "selected_rows": n,
                              "own_squared_error_share": float(errors[short][chosen].sum() / errors[short].sum()),
                              "share_of_total_excess_squared_error": float(excess[chosen].sum() / excess.sum()),
                              "second_rmse_yards_on_same_rows": rmse(errors["second"][chosen]),
                              "champion_rmse_yards_on_same_rows": rmse(errors["champion"][chosen]),
                              "remaining_rows_rmse_gap_yards": rmse(errors["second"][remaining]) - rmse(errors["champion"][remaining])})
        chosen = ordering[:20]
        worst = truth.iloc[chosen][KEYS + ["week", "player_role", "x", "y"]].copy()
        for model in NAMES:
            aligned = canonical(runs[model]["frame"])
            worst[f"{model}_pred_x"] = aligned.iloc[chosen].pred_x.to_numpy()
            worst[f"{model}_pred_y"] = aligned.iloc[chosen].pred_y.to_numpy()
            worst[f"{model}_row_rmse_yards"] = np.sqrt(errors[model][chosen] / 2)
        worst["second_minus_champion_squared_error_sum"] = excess[chosen]
        write_csv(f"worst_rows_by_{short}.csv", worst)
    write_csv("worst_row_tail.csv", pd.DataFrame(tail_rows))
    tail_overlap = {"top_one_percent_rows_each": len(row_sets["second"]),
                    "intersection_rows": len(row_sets["second"] & row_sets["champion"])}

    curve_summary, curve_frames = {}, []
    for short, run in runs.items():
        curve = pd.DataFrame(run["epochs"])
        curve["run"] = NAMES[short]
        selected_pass = run["recorded"]["selected_pass"]
        curve["is_selected_pass"] = curve["pass"].eq(selected_pass)
        curve_frames.append(curve[["run", "pass", "validation_rmse_yards", "best_rmse_yards", "train_loss",
                                   "evaluated_model", "skipped_optimizer_steps", "is_selected_pass"]])
        last = curve.tail(20)
        slope = float(np.polyfit(last["pass"], last.validation_rmse_yards, 1)[0])
        training_slope = float(np.polyfit(last["pass"], last.train_loss, 1)[0])
        curve_summary[short] = {
            "selected_pass": selected_pass, "selected_rmse_yards": run["recorded"]["rmse_yards"],
            "final_pass": 120, "final_rmse_yards": float(curve.iloc[-1].validation_rmse_yards),
            "final_minus_selected_rmse_yards": float(curve.iloc[-1].validation_rmse_yards - run["recorded"]["rmse_yards"]),
            "last20_pass_range_inclusive": [101, 120], "last20_evaluated_model": "ema",
            "last20_validation_ols_slope_yards_per_pass": slope,
            "last20_training_huber_ols_slope_yards_squared_per_pass": training_slope,
            "pass101_rmse_yards": float(last.iloc[0].validation_rmse_yards),
            "pass120_minus_pass101_rmse_yards": float(last.iloc[-1].validation_rmse_yards - last.iloc[0].validation_rmse_yards),
            "last20_best_curve_slope_yards_per_pass": float(np.polyfit(last["pass"], last.best_rmse_yards, 1)[0]),
            "last20_new_best_passes": int(sum(
                row["best_pass"] == row["pass"] for row in run["epochs"][-20:])),
            "skipped_optimizer_steps_sum": int(curve.skipped_optimizer_steps.sum()),
        }
    write_csv("curves.csv", pd.concat(curve_frames, ignore_index=True))
    curve_summary["final_to_final_gap_yards"] = curve_summary["second"]["final_rmse_yards"] - curve_summary["champion"]["final_rmse_yards"]
    log("PROGRESS 3/4: paired uncertainty, role/horizon/play/tail tables and last-20-pass curves computed")

    # Pure algebra illustrates the pooling bottleneck; no weights or models are run.
    neighbor_a = np.array([[2., 0.], [-2., 0.]])
    neighbor_b = np.array([[0., 2.], [0., -2.]])
    assert np.array_equal(neighbor_a.mean(0), neighbor_b.mean(0))
    static_audit = {
        "pooling_equation": "context_i = (sum_j valid_j*z_j - z_i)/(number_of_other_valid_players)",
        "same_target_same_neighbor_sum_implies_same_fusion_input": True,
        "collision_example_neighbor_states_a": neighbor_a.tolist(),
        "collision_example_neighbor_states_b": neighbor_b.tolist(),
        "both_means": neighbor_a.mean(0).tolist(),
        "qualification": "Collision is at the encoded pooling interface, not proof that actual physical plays collide or pooling causes this RMSE gap.",
        "learned_target_specific_neighbor_selection": False,
        "physical_increment_decoder": "normalized_mean_t = (sum_{k=1..t} increment_yards_k - target_mean)/target_std",
        "decoded_position": "last_observed_position + normalized_mean_t*target_std + target_mean, then undo left-play rotation",
        "loss": "sum(mask*exp(-0.03*(frame_id-1))*Huber_0.5(error_yards))/(2*sum(mask))",
        "loss_time_weight_frame1": 1.0,
        "loss_time_weight_frame32": math.exp(-.03 * 31),
        "loss_time_weight_frame48": math.exp(-.03 * 47),
        "mean_center_subtracted_once": True,
        "position_only_huber_trains_variance_or_auxiliary_heads": False,
    }
    tree = ast.parse((ROOT / "research/public_solutions/code/chack3/nfl2026-1st-place-train/source.py").read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("feature_mean", "feature_std", "target_mean", "target_std"):
                constants[node.targets[0].id] = ast.literal_eval(node.value)
    static_audit["archived_target_statistics_yards"] = {
        key: {coordinate: constants[key][coordinate] for coordinate in ("dx", "dy")}
        for key in ("target_mean", "target_std")
    }
    static_audit["selected_archived_feature_standard_deviations"] = {
        name: constants["feature_std"][name]
        for name in ("x", "y", "ori_sin", "ori_cos", "ball_land_x_dx", "ball_land_y_dy",
                     "receiver_dx", "receiver_dy", "dir_sin_s", "dir_cos_s", "passer_last_y")
    }
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "saved-prediction and static-source audit; no model execution",
        "conditions": {key: args_second[key] for key in condition_keys},
        "training_budget": {"retained_training_plays": 12544, "original_training_target_rows": 498849,
                            "batch_size": 64, "drop_last": True, "batches_per_pass": 196,
                            "completed_passes": 120, "total_optimizer_step_opportunities": 23520,
                            "ema_first_evaluated_pass": 31, "ema_updates_per_batch": True},
        "models": {short: {"run": NAMES[short], "run_directory": run["recorded"]["run_directory"],
                           "actual_width": 128 if short == "second" else 256,
                           "parameter_count": run["conditions"]["parameter_count"],
                           "model_kind": run["recorded"]["model_kind"],
                           "precision": run["conditions"]["precision"],
                           "augmentation": run["conditions"]["augmentation"]}
                   for short, run in runs.items()},
        "metric": "sqrt(total original-coordinate x/y squared error/(2*full raw target rows)), yards",
        "train_weeks": list(range(1, 17)), "validation_weeks": [17, 18],
        "validation_rows": len(truth), "validation_plays": len(actual_plays), "validation_games": 32,
        "validation_horizon_frames": [1, 32], "raw_roles": sorted(truth.player_role.unique().tolist()),
        "runtime": {"numpy": np.__version__, "pandas": pd.__version__, "cpu_thread_limit": 4,
                    "gpu_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "torch_imported": "torch" in sys.modules},
        "prediction_checks": prediction_checks, "paired_game_uncertainty": uncertainty,
        "wins": wins, "worst_row_tail": tail_rows, "worst_tail_overlap": tail_overlap,
        "curves": curve_summary, "static_audit": static_audit,
        "source_matches_recorded_runs": {short: run["source_matches_run"] for short, run in runs.items()},
        "numeric_tables": {name: frame.to_dict("records") for name, frame in tables.items()
                           if name in ("roles_paired", "horizon_bands_paired", "weeks_paired")},
        "limits": [
            "No verified original second-author executable or score on this exact split exists.",
            "One training seed per model; selected temporal validation is reused and is not a fresh test set.",
            "Bootstrap resamples games conditional on checkpoint selection; no training-seed or selection uncertainty.",
            "Capacity, dynamic features, normalization, interaction, decoder and network normalization differ simultaneously.",
            "Final champion has aggregate curve score only; saved row predictions belong to selected pass113.",
            "Last20 EMA slopes are descriptive and neither prove undertraining nor predict later performance.",
            "No validation frames exceed32; fourth-model hold-last-position after34 is unobserved here.",
            "No external-data stage, original source-spatiotemporal blocks, learned target-specific neighbor selection, Muon control, or ensemble is established by this reconstruction.",
        ],
    }
    assert not result["runtime"]["torch_imported"]
    (DEST / "evidence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    artifacts = {}
    for path in sorted(DEST.iterdir()):
        if path.is_file() and path.name != "hashes.json":
            payload = path.read_bytes()
            artifacts[str(path.relative_to(ROOT))] = {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
    (DEST / "hashes.json").write_text(json.dumps({"inputs": INPUTS, "artifacts": artifacts}, indent=2) + "\n")
    for path, item in artifacts.items():
        log(f"ARTIFACT {path} bytes={item['bytes']} sha256={item['sha256']}")
    log("PROGRESS 4/4: evidence.json and hashes.json saved; all numeric coherence checks passed; torch was never imported")
    print(json.dumps({"scores": prediction_checks, "uncertainty": uncertainty, "wins": wins,
                      "curves": curve_summary, "roles": result["numeric_tables"]["roles_paired"],
                      "horizon": result["numeric_tables"]["horizon_bands_paired"], "tail": tail_rows}, indent=2))


if __name__ == "__main__":
    main()
