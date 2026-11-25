"""Build validated, explicitly aligned neural tensors from consolidated data."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from nfl_sequence import build_sequence_cache

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='data/cache/sequences.pkl')
    args = parser.parse_args()
    build_sequence_cache('data/clean/input.parquet', 'data/clean/output.parquet', args.cache)
