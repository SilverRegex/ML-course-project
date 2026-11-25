"""Plot recorded leading-model diagnostics without fitting or evaluating models."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


LABELS = {
    'champion_common_seed0': 'Temporal CNN + player attention',
    'target_interaction_seed0': 'Target interaction + ball node',
    'spatiotemporal_seed0': 'Spatio-temporal attention',
    'coarse_to_fine_seed0': 'Coarse-to-fine GRU',
}
COLORS = ['#2667a4', '#d16a32', '#3a8c65', '#805ca4']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = json.loads((args.analysis / 'comparison.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.dpi': 120, 'savefig.dpi': 180})
    models = pd.read_csv(args.analysis / 'models.csv')
    horizons = pd.read_csv(args.analysis / 'horizon.csv')
    roles = pd.read_csv(args.analysis / 'roles.csv')
    metadata = records.get('runs', records.get('run_metadata'))
    if metadata is None:
        metadata = {name: value.get('metadata', value)
                    for name, value in records.get('models', {}).items() if isinstance(value, dict)}
    if isinstance(metadata, list):
        metadata = {value['run']: value for value in metadata}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for color, row in zip(COLORS, models.itertuples(index=False), strict=False):
        group = horizons[horizons.model == row.run]
        axes[0].plot(group.horizon_seconds, group.rmse_yards, color=color,
                     label=LABELS.get(row.run, row.run), linewidth=1.8)
        axes[1].scatter(row.parameter_count / 1e6, row.rmse_yards, color=color, s=65)
        axes[1].annotate(LABELS.get(row.run, row.run),
                         (row.parameter_count / 1e6, row.rmse_yards),
                         xytext=(7, 5), textcoords='offset points', fontsize=8)
    axes[0].set(xlabel='Forecast time (seconds)', ylabel='Coordinate RMSE (yards)')
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set(xlabel='Trainable parameters (millions)', ylabel='Validation RMSE (yards)')
    axes[1].margins(x=.4, y=.3)
    for axis in axes:
        axis.grid(alpha=.18)
    state = records.get('analysis_state', 'unknown')
    fig.suptitle(f'Common data, seed 0, selected temporal validation checkpoints ({state})', fontsize=11)
    fig.tight_layout()
    for suffix in ('pdf', 'png'):
        fig.savefig(args.output / f'accuracy_and_capacity.{suffix}', bbox_inches='tight')
    plt.close(fig)
    if metadata:
        fig, axis = plt.subplots(figsize=(7.2, 4.0))
        for color, row in zip(COLORS, models.itertuples(index=False), strict=False):
            entry = metadata.get(row.run, {})
            epochs = pd.DataFrame(entry.get('epoch_records', []))
            if not epochs.empty:
                axis.plot(epochs['pass'], epochs.validation_rmse_yards, color=color,
                          label=LABELS.get(row.run, row.run), linewidth=1.5)
        axis.set(xlabel='Complete training passes', ylabel='Validation coordinate RMSE (yards)', ylim=(.4, 1.0))
        axis.axvline(30, color='#888888', linestyle='--', linewidth=1, label='EMA begins after pass 30')
        axis.legend(fontsize=8, frameon=False)
        axis.grid(alpha=.18)
        fig.tight_layout()
        for suffix in ('pdf', 'png'):
            fig.savefig(args.output / f'learning_curves.{suffix}', bbox_inches='tight')
        plt.close(fig)
    print(json.dumps({'analysis_state': state, 'figure_directory': str(args.output),
                      'source_analysis': str(args.analysis), 'models': len(models)}))


if __name__ == '__main__':
    main()
