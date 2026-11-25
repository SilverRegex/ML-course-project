"""Build training-only 2018 pass-flight parquet from local NFL 2021-edition CSVs."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for variable, default in (('OMP_NUM_THREADS', '4'), ('OPENBLAS_NUM_THREADS', '1'), ('MKL_NUM_THREADS', '4')):
    os.environ.setdefault(variable, default)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from nfl_historical import (POLICIES, SOURCE_EDITION, build_historical_directory,
                            validation_games_from_split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation-split', type=Path, required=True)
    parser.add_argument('--target-policy', choices=POLICIES, required=True)
    parser.add_argument('--edition', default=SOURCE_EDITION,
                        help='Only nfl-big-data-bowl-2021 is supported')
    parser.add_argument('--weeks', type=int, nargs='+', required=True)
    parser.add_argument('--max-horizon', type=int, default=48)
    parser.add_argument('--min-history-frames', type=int, default=2)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT):
        parser.error('--output must remain inside the project workspace')
    validation = validation_games_from_split(args.validation_split)
    manifest = build_historical_directory(args.raw_dir, args.output, weeks=args.weeks,
                                          target_policy=args.target_policy,
                                          validation_game_ids=validation,
                                          source_edition=args.edition,
                                          max_horizon=args.max_horizon,
                                          min_history_frames=args.min_history_frames,
                                          validation_split_path=args.validation_split)
    print(json.dumps({'status': 'complete', 'output': str(args.output), 'totals': manifest['totals']}), flush=True)


if __name__ == '__main__':
    main()
