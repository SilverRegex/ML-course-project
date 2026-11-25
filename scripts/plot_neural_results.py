"""Plot neural validation snapshots without reading active prediction files.

Example::

    .venv-neural/bin/python scripts/plot_neural_results.py \
        --root out/neural/controlled_20261125 \
        --reference out/neural/reference_20261125

An epoch in the controlled runner is one dataset pass. The archived reference
records actual_pass directly: its source logical epochs represent six passes.
Only result.json marks completion; an existing best checkpoint does not.
Each epoch log is read once. Curves and progress labels use that same snapshot,
so later status updates cannot advance labels beyond the plotted observations.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import textwrap
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEYS = ["game_id", "play_id", "nfl_id", "frame_id"]
COORDINATES = ["x", "y", "pred_x", "pred_y"]
BASELINE = 0.739715
LABELS = {
    "champion_full": "Champion full",
    "champion_no_frame_shift": "Champion without frame shift",
    "champion_no_rotation": "Champion without rotation",
    "champion_huber": "Champion with Huber loss",
    "champion_no_auxiliary": "Champion without auxiliary loss",
    "champion_no_aux": "Champion without auxiliary loss",
    "gru_interaction": "GRU with player attention",
    "gru_individual": "GRU without player attention",
}
COLORS = ["#21618C", "#B66A17", "#258476", "#AA4563", "#7465A3", "#677A33", "#555555"]


@dataclass
class Run:
    directory: Path
    label: str
    rows: list
    conditions: dict
    result: dict | None
    reference: bool
    protocol: str
    budget: int | None

    @property
    def passes(self):
        return np.array([row.get("actual_pass", row.get("epoch")) for row in self.rows], dtype=float)

    @property
    def scores(self):
        return np.array([row["validation_rmse_yards"] for row in self.rows], dtype=float)

    @property
    def complete(self):
        return self.result is not None

    @property
    def progress(self):
        current = int(self.passes[-1])
        unit = "pass" if self.reference else "epoch"
        budget = f"/{self.budget}" if self.budget is not None else ""
        return f"{'complete' if self.complete else 'interim'} {unit} {current}{budget}"


def read_json(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def read_epochs(path):
    """Snapshot append-only logs; tolerate only an unfinished last JSON line."""
    rows = []
    lines = path.read_text().splitlines(keepends=True)
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines) and not line.endswith("\n"):
                warnings.warn(f"{path}: ignoring in-progress final line", stacklevel=2)
                break
            raise ValueError(f"{path}:{number}: malformed epoch record") from None
        actual_pass = row.get("actual_pass", row.get("epoch"))
        score = row.get("validation_rmse_yards")
        if (not isinstance(actual_pass, (int, float)) or isinstance(actual_pass, bool)
                or not np.isfinite(actual_pass) or actual_pass < 1 or int(actual_pass) != actual_pass
                or not isinstance(score, (int, float)) or isinstance(score, bool)
                or not np.isfinite(score) or score < 0):
            raise ValueError(f"{path}:{number}: invalid pass or validation RMSE")
        if rows and actual_pass <= rows[-1].get("actual_pass", rows[-1].get("epoch")):
            raise ValueError(f"{path}:{number}: dataset passes must increase strictly")
        rows.append(row)
    return rows


def protocol_signature(directory, conditions, reference):
    """Group fixed controls, excluding the deliberately varied ablation factors."""
    if reference:
        return f"archived-reference:{directory}"
    if not conditions:
        return f"unknown:{directory}"
    arguments = conditions.get("arguments", {})
    fixed = {key: arguments.get(key) for key in (
        "seed", "epochs", "batch_size", "learning_rate", "ema_decay",
        "train_through_week", "validation_weeks", "limit_train_plays", "limit_val_plays",
    )}
    fixed.update({key: conditions.get(key) for key in (
        "cache_sha256", "training_plays", "training_target_rows", "validation_plays",
        "validation_target_rows", "precision", "optimizer", "ema_start_epoch",
        "deterministic_algorithms",
    )})
    fixed["source_sha256"] = {
        Path(key).name: value for key, value in conditions.get("source_sha256", {}).items()
    }
    split_path = directory / "split.json"
    if split_path.is_file():
        split = read_json(split_path)
        fixed["split"] = {key: sorted(value) for key, value in split.items() if key in ("training", "validation")}
    else:
        # Never assert matching validation/training splits from counts alone.
        fixed["unverified_split"] = str(directory)
    return json.dumps(fixed, sort_keys=True)


def load_run(log, reference=False):
    directory = log.parent
    conditions_path, result_path = directory / "conditions.json", directory / "result.json"
    conditions = read_json(conditions_path) if conditions_path.is_file() else {}
    result = read_json(result_path) if result_path.is_file() else None
    rows = read_epochs(log)
    if not rows:
        print(f"Skipping {directory}: no finished validation evaluations")
        return None
    reference = reference or "actual_pass" in rows[0]
    budget = (conditions.get("budget", {}).get("actual_passes")
              if reference else None)
    budget = budget or conditions.get("arguments", {}).get("epochs") or rows[-1].get("total_passes")
    if result is not None:
        budget = result.get("actual_passes", result.get("epochs", budget))
    run = Run(directory, "Archived reference" if reference else LABELS.get(
        directory.name, directory.name.replace("_", " ").capitalize()), rows, conditions,
        result, reference, protocol_signature(directory, conditions, reference), budget)
    if budget is not None and run.passes[-1] > budget:
        raise ValueError(f"{directory}: logged passes exceed the planned budget")
    if run.complete:
        if budget is None or run.passes[-1] != budget or len(rows) != budget:
            raise ValueError(f"{directory}: result.json does not match a complete epoch log")
        if not np.isclose(result["best_rmse_yards"], run.scores.min(), rtol=0, atol=2e-6):
            raise ValueError(f"{directory}: result best RMSE disagrees with epoch history")
    return run


def panel_groups(runs):
    groups = {}
    for run in runs:
        groups.setdefault(run.protocol, []).append(run)
    panels = []
    controlled = 0
    for group in groups.values():
        if group[0].reference:
            title = "Archived reference — different protocol"
        else:
            controlled += 1
            title = "Controlled protocol" if controlled == 1 else f"Controlled protocol {controlled} — different settings"
            if not group[0].conditions:
                title += " (unverified settings)"
        panels.append((title, group))
    return panels


def protocol_details(run):
    arguments = run.conditions.get("arguments", {})
    weeks = arguments.get("validation_weeks")
    validation = "validation weeks " + ", ".join(map(str, weeks)) if weeks else "validation split unverified"
    rows = run.conditions.get("validation_target_rows")
    if rows is not None:
        validation += f"; {rows:,} forecast rows"
    seed = arguments.get("seed", "unrecorded")
    if run.reference:
        ema = run.conditions.get("budget", {}).get("ema_start_after_actual_passes", "unrecorded")
        training = f"Reference scaling / loss / precision; EMA after pass {ema}"
    else:
        ema = run.conditions.get("ema_start_epoch", "unrecorded")
        training = f"Fixed physical scales; EMA from epoch {ema}"
    return f"{training}; seed {seed}\n{validation}"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.7,
        "grid.alpha": 0.2, "grid.linewidth": 0.6, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white",
    })


def save_figure(figure, output, name):
    paths = []
    for extension in ("png", "pdf"):
        path = output / f"{name}.{extension}"
        figure.savefig(path, bbox_inches="tight", facecolor="white")
        paths.append(path)
        print(f"Wrote {path}")
    plt.close(figure)
    return paths


def caption(figure, text, timestamp):
    wrapped = "\n".join(textwrap.wrap(text, width=155))
    figure.text(0.02, 0.015, f"{wrapped}\nSnapshot: {timestamp}", fontsize=8, color="#444444", va="bottom")


def plot_learning_curves(runs, output, timestamp):
    panels = panel_groups(runs)
    figure, axes = plt.subplots(1, len(panels), figsize=(7.4 * len(panels), 6.8), squeeze=False,
                                sharex=True, sharey=True)
    for axis, (title, group) in zip(axes[0], panels):
        for index, run in enumerate(group):
            color = "#B66A17" if run.reference else COLORS[index % len(COLORS)]
            axis.plot(run.passes, run.scores, color=color, linewidth=1.7,
                      label=f"{run.label} ({run.progress})")
            axis.scatter(run.passes[-1], run.scores[-1], s=30, edgecolors=color,
                         facecolors=color if run.complete else "white", zorder=4)
        axis.axhline(BASELINE, color="#555555", linestyle="--", linewidth=1.2,
                     label=f"Corrected XGBoost {BASELINE:.6f} (different protocol)")
        axis.set_title(f"{title}\n{protocol_details(group[0])}", pad=12)
        axis.set_xlabel("Actual training dataset passes")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_ylim(bottom=0)
        axis.grid(True)
        axis.legend(loc="upper right", frameon=True, framealpha=0.9)
    # Set shared limits only after all lines have been plotted; setting a limit
    # in the first panel disables autoscaling before the longer reference arrives.
    maximum_pass = max(run.passes[-1] for run in runs)
    axes[0, 0].set_xlim(0, maximum_pass * 1.04)
    for axis in axes[0]:
        lower, upper = axis.get_xlim()
        if lower > 1 or upper < maximum_pass:
            raise RuntimeError("Learning-curve x limits clip the logged dataset passes")
    print(f"Learning-curve x limits: {lower:g} to {upper:g}; "
          f"maximum pass in the frozen log snapshot: {maximum_pass:g}")
    axes[0, 0].set_ylabel("Validation pooled coordinate RMSE (yards)")
    figure.suptitle("Neural learning curves" + (" — interim snapshot" if any(not r.complete for r in runs) else ""), fontsize=16)
    caption(figure, "Controls: one pass per epoch. Reference: actual_pass, six passes per source logical epoch. "
            "Panels have different training protocols; the horizontal axis does not equalize them. "
            "XGBoost uses additional training plays; its dashed score is context. Validation also selects checkpoints.", timestamp)
    figure.tight_layout(rect=(0, 0.14, 1, 0.94), w_pad=2.0)
    return save_figure(figure, output, "learning_curves")


def plot_ablation_scores(runs, output, timestamp):
    panels = panel_groups(runs)
    height = max(5.8, 0.9 * max(len(group) for _, group in panels) + 2.5)
    figure, axes = plt.subplots(1, len(panels), figsize=(8.2 * len(panels), height), squeeze=False, sharex=True)
    for axis, (title, group) in zip(axes[0], panels):
        positions = np.arange(len(group))
        latest = [run.scores[-1] for run in group]
        best = [run.scores.min() for run in group]
        bars_latest = axis.barh(positions - 0.18, latest, height=0.32, color="#B4C8D5",
                                hatch="///", label="Final if complete; latest if interim")
        bars_best = axis.barh(positions + 0.18, best, height=0.32, color="#21618C",
                              label="Best if complete; best so far if interim")
        axis.bar_label(bars_latest, fmt="%.4f", padding=4, fontsize=8)
        axis.bar_label(bars_best, fmt="%.4f", padding=4, fontsize=8)
        axis.axvline(BASELINE, color="#555555", linestyle="--", linewidth=1.2,
                     label=f"Corrected XGBoost {BASELINE:.6f} (different protocol)")
        axis.set_yticks(positions, [
            f"{run.label}\n{run.progress}; best {'pass' if run.reference else 'epoch'} "
            f"{int(run.passes[np.argmin(run.scores)])}" for run in group
        ])
        axis.invert_yaxis()
        axis.set_title(f"{title}\n{protocol_details(group[0])}", pad=12)
        axis.set_xlabel("Validation pooled coordinate RMSE (yards)")
        axis.set_axisbelow(True)
        axis.grid(True, axis="x")
        axis.margins(y=0.2)
        axis.legend(loc="lower right", fontsize=7, framealpha=0.92)
        if len(group) == 1:
            # Keep a single reference's bars at the same physical height as the
            # ablation bars instead of expanding them across the whole panel.
            axis.set_ylim(max(len(items) for _, items in panels) + 0.5, -1.0)
    maximum = max(BASELINE, max(float(run.scores[-1]) for run in runs))
    axes[0, 0].set_xlim(0, maximum * 1.32)
    figure.suptitle("Ablation scores" + (" — interim observations" if any(not r.complete for r in runs) else " — completed runs"), fontsize=16)
    caption(figure, "Within each controlled panel the fixed settings and split match; model/loss/augmentation are the intended variants. "
            "The archived reference has different scaling, loss weighting, precision and EMA timing. "
            "Interim runs have unequal observed budgets: no final ranking is inferred. Best checkpoints were selected on this validation set.", timestamp)
    figure.tight_layout(rect=(0, 0.14, 1, 0.94), w_pad=3.0)
    return save_figure(figure, output, "ablation_scores")


def validate_keys(frame, label):
    if frame.empty or frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{label}: empty, null, or duplicate forecast keys")
    for key in KEYS:
        values = pd.to_numeric(frame[key], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values < 1) or np.any(values != np.floor(values)):
            raise ValueError(f"{label}: {key} must contain positive integer keys")
        frame[key] = values.astype(np.int64)


def completed_errors(run, truth):
    parquet = run.directory / "validation_predictions.parquet"
    path = parquet if parquet.is_file() else run.directory / "validation_predictions.csv"
    if not path.is_file():
        raise ValueError(f"{run.directory}: completed run has no prediction artifact")
    digest = run.result.get("validation_prediction_sha256", run.result.get("prediction_sha256"))
    if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path}: completed prediction SHA-256 mismatch")
    frame = (pd.read_parquet(path, columns=KEYS + COORDINATES) if path.suffix == ".parquet"
             else pd.read_csv(path, usecols=KEYS + COORDINATES, float_precision="round_trip"))
    validate_keys(frame, path)
    if not np.isfinite(frame[COORDINATES].to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{path}: nonfinite truth or prediction coordinates")
    score = float(np.sqrt(np.square(frame[["pred_x", "pred_y"]].to_numpy(dtype=np.float64)
                                   - frame[["x", "y"]].to_numpy(dtype=np.float64)).mean()))
    if not np.isclose(score, run.result["best_rmse_yards"], rtol=0, atol=2e-6):
        raise ValueError(f"{path}: saved predictions disagree with completed best RMSE")
    aligned = truth.merge(frame, on=KEYS, how="outer", validate="one_to_one",
                          indicator=True, suffixes=("_truth", ""))
    if aligned["_merge"].ne("both").any():
        raise ValueError(f"{path}: forecast keys differ from the explicit truth table")
    # The archived CSV retains raw float64 decimals, while consolidated truth is
    # float32. Allow only coordinate-storage roundoff; never infer missing truth.
    if not np.allclose(aligned[["x_truth", "y_truth"]], aligned[["x", "y"]], rtol=0, atol=1e-5):
        raise ValueError(f"{path}: coordinates disagree with explicit original-coordinate truth")
    errors = aligned[["pred_x", "pred_y"]].to_numpy(dtype=np.float64) - aligned[["x_truth", "y_truth"]].to_numpy(dtype=np.float64)
    aligned["coordinate_mse"] = np.square(errors).mean(axis=1)
    return aligned


def plot_completed_diagnostics(runs, truth_path, output, timestamp):
    completed = [run for run in runs if run.complete]
    if not completed:
        print("Skipping role/horizon diagnostics: no completed runs; active predictions were not read")
        return []
    if not truth_path.is_file():
        print(f"Skipping optional role/horizon diagnostics: explicit truth table absent: {truth_path}")
        return []
    truth = pd.read_parquet(truth_path, columns=KEYS + ["x", "y", "player_role"])
    validate_keys(truth, truth_path)
    if truth["player_role"].isna().any() or not np.isfinite(truth[["x", "y"]].to_numpy()).all():
        raise ValueError(f"{truth_path}: missing roles or nonfinite explicit truth")
    paths = []
    # Each protocol gets its own figure; do not pool different protocols or keys.
    for panel_number, (title, group) in enumerate(panel_groups(completed), 1):
        figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.9))
        roles = sorted(truth["player_role"].unique())
        for index, run in enumerate(group):
            errors = completed_errors(run, truth)
            color = COLORS[index % len(COLORS)]
            role_scores = np.sqrt(errors.groupby("player_role")["coordinate_mse"].mean()).reindex(roles)
            horizon_scores = np.sqrt(errors.groupby("frame_id")["coordinate_mse"].mean())
            best_index = int(np.argmin(run.scores))
            label = f"{run.label}; best pass {int(run.passes[best_index])}"
            axes[0].scatter(np.arange(len(roles)), role_scores, s=45, color=color, marker="o", label=label)
            axes[1].scatter(horizon_scores.index / 10.0, horizon_scores.values, s=18, color=color, label=label)
        axes[0].set_xticks(np.arange(len(roles)), [role.replace(" ", "\n") for role in roles])
        axes[0].set_title("RMSE by player role")
        axes[1].set_title("RMSE by forecast horizon")
        axes[1].set_xlabel("Time after last historical frame (seconds; 10 Hz)")
        for axis in axes:
            axis.set_ylabel("Pooled coordinate RMSE (yards)")
            axis.set_ylim(bottom=0)
            axis.grid(True)
        axes[1].legend(loc="best", fontsize=7)
        figure.suptitle(f"Completed best-checkpoint diagnostics — {title}", fontsize=14)
        caption(figure, f"Truth: {truth_path.name}; one-to-one joins on game_id, play_id, nfl_id and frame_id. "
                "RMSE pools coordinates within each group; horizon membership changes with play length. "
                "Frame 1 is 0.1 seconds. Validation selects checkpoints; no independent test claim.", timestamp)
        figure.tight_layout(rect=(0, 0.14, 1, 0.92))
        paths.extend(save_figure(figure, output, f"role_horizon_rmse_{panel_number}"))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("out/neural/controlled_20261125"))
    parser.add_argument("--reference", type=Path, help="Optional archived-reference directory or epochs.jsonl")
    parser.add_argument("--output", "--output-dir", dest="output", type=Path, default=Path("research/neural_results/figures"))
    parser.add_argument("--truth", type=Path, default=Path("data/cache/targets_val.parquet"),
                        help="Explicit original-coordinate x/y and roles for optional completed-run diagnostics")
    args = parser.parse_args()
    # Relative paths resolve consistently even when invoked outside the project.
    resolve = lambda path: path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    root, output, truth = map(resolve, (args.root, args.output, args.truth))
    if not root.is_dir():
        parser.error(f"Run root does not exist: {root}")
    logs = sorted(root.rglob("epochs.jsonl"))
    if not logs:
        parser.error(f"No epochs.jsonl files under {root}")
    sources = [(path, False) for path in logs]
    if args.reference is not None:
        reference = resolve(args.reference)
        reference = reference if reference.name == "epochs.jsonl" else reference / "epochs.jsonl"
        if not reference.is_file():
            parser.error(f"Reference epoch log does not exist: {reference}")
        if reference not in logs:
            sources.append((reference, True))
    runs = [run for path, reference in sources if (run := load_run(path, reference)) is not None]
    if not runs:
        parser.error("No completed validation evaluations found")
    configure_style()
    output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    for run in runs:
        print(f"{run.label}: {run.progress}; observed {int(run.passes[-1])} actual dataset passes")
    paths = plot_learning_curves(runs, output, timestamp)
    paths.extend(plot_ablation_scores(runs, output, timestamp))
    paths.extend(plot_completed_diagnostics(runs, truth, output, timestamp))
    print(f"Generated {len(paths)} figure files in {output}")


if __name__ == "__main__":
    main()
