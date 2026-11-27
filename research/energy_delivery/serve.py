"""Run the extracted four-path model with the NFL competition's evaluation package."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('competition_dir', type=Path, help='Directory containing kaggle_evaluation and the public mock CSVs')
    parser.add_argument('--local', action='store_true', help='Run the official public mock in the working directory')
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    competition = args.competition_dir.resolve(strict=True)
    manifest = json.loads((package/'manifest.json').read_bytes())
    for member, expected in manifest['files'].items():
        path = (package/member).resolve(strict=True)
        if not path.is_relative_to(package): raise ValueError(f'Payload path outside package: {member}')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected: raise ValueError(f'Changed package member: {member}')
    if not (competition/'kaggle_evaluation/nfl_inference_server.py').is_file(): raise FileNotFoundError('Missing official evaluator')
    sys.path[:0] = [str(package), str(competition)]
    from research.role_energy_serving.gateway import predict
    from kaggle_evaluation.nfl_inference_server import NFLInferenceServer
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    server = NFLInferenceServer(predict)
    if args.local:
        if os.environ.get('KAGGLE_IS_COMPETITION_RERUN'): raise ValueError('Local mock requested during competition rerun')
        server.run_local_gateway((str(competition),))
    else:
        server.serve()


if __name__ == '__main__': main()
