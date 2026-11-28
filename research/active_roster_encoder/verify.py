"""Check active-slot evaluation parity with trained moments and rescore the CPU pilot."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cpu_gate import HERE, ROOT, KEYS, ActiveRosterChampion, raw_eval, raw_inputs, release_data, require
from research.context_suffix import run as context


@torch.inference_mode()
def verify(directory):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA for the parity check')
    torch.set_num_threads(3)
    native, contract = context.gaussian()
    roster, hashes = release_data.roster('validation')
    validation = roster.head(32)
    files = [dict(path=name, sha256=digest) for name,digest in hashes.items()]
    scenes, inputs = raw_inputs(validation, files, contract)
    packed = ActiveRosterChampion(layout='packed').eval()
    packed.load_state_dict(native.state_dict(), strict=True)
    mask = inputs['player_mask']
    source, candidate = native(inputs), packed(inputs)
    differences = {}
    for name, expected in source.items():
        actual = candidate[name]
        torch.testing.assert_close(actual[mask], expected[mask], atol=2e-4, rtol=2e-5)
        require(torch.count_nonzero(actual[~mask]) == 0, 'Nonzero packed padding output')
        differences[name] = float((actual[mask] - expected[mask]).abs().max())
    truth = pd.concat([release_data.raw_table('output', w, group, hashes)
                       for w, group in validation.groupby('week')]).set_index(KEYS, verify_integrity=True).sort_index()
    receipt = json.loads((directory/'receipt.json').read_bytes())
    score_differences = []
    for job in receipt['jobs']:
        path = directory/f"active_roster_{job['layout']}_seed{job['seed']}.parquet"
        require(raw_eval.file_hash(path) == job['predictions_sha256'], 'Forecast hash differs')
        predictions = pd.read_parquet(path).set_index(KEYS, verify_integrity=True).sort_index()
        require(predictions.index.equals(truth.index), 'Original weekly key set differs')
        delta = predictions[['pred_x','pred_y']].to_numpy() - truth[['x','y']].to_numpy()
        score_differences.append(abs(float(np.linalg.norm(delta)/np.sqrt(delta.size)) - job['raw_key_rmse_yards']))
    require(max(score_differences) < 2e-6, 'Raw-key comparison failed')
    result = dict(source_ema_sha256=context.GAUSSIAN_SHA, epoch=120, seed=0, dtype='float32', backend='cpu',
                  plays=len(scenes), real_player_rows=int(mask.sum()), total_slots=mask.numel(),
                  output_frames_per_real_player=packed.horizon, max_normalized_active_difference=differences,
                  original_rows=len(truth), max_rescored_rmse_difference_yards=max(score_differences),
                  gate_receipt_sha256=raw_eval.file_hash(directory/'receipt.json'))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate', type=Path, default=HERE/'cpu')
    verify(parser.parse_args().gate)
