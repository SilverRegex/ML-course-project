"""Design-weighted release-origin exposure from actual deterministic training samples."""
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
from fit_leading_normalization import PINNED_CACHE_SHA256, apply_normalization, load_contract, sha256, verify_cache_binding
from nfl_reference_predict import SOURCE, SOURCE_SHA256, _load_reference
from nfl_leading_dataset import LeadingPlayDataset

SAMPLE_SEED = 20261127
PER_STRATUM = 128
TRAIN_SEED = 0
# Forked CPU workers inherit the same pinned, read-only roster and cache.
DATASET = None


def replay(item):
    week, block, population, epoch, index = item
    DATASET.epoch = epoch
    sample = DATASET[index]
    play = DATASET.frame.game_play_id.iat[index]
    raw = DATASET.data[play]
    players, original = raw['o_data'].shape[:2]
    role = raw['i_info_df'].iloc[:players]
    if not role.player_to_predict.all() or not set(role.player_role) <= {'Targeted Receiver', 'Defensive Coverage'}:
        raise ValueError(f'Unexpected target roles: {play}')
    shift = int(sample['forecast_shift'])
    horizon = int(sample['forecast_horizon'])
    requested = sample['requested_player_mask']
    mask = sample['target_mask']
    if (horizon != original + shift or not 0 <= shift < horizon <= 48 or
        not torch.equal(requested, torch.arange(len(requested)) < players) or
        not torch.equal(mask, requested[:, None] & (torch.arange(mask.shape[1])[None] < horizon))):
        raise ValueError(f'Source request, shift and true future lengths disagree: {play} at pass {epoch}')
    return dict(week=week, pass_block=block, population_pairs=population, epoch=epoch,
                dataset_index=index, game_play_id=play, forecast_shift=shift, original_horizon=original,
                horizon=horizon, players=players, defenders=int(role.player_role.eq('Defensive Coverage').sum()),
                receivers=int(role.player_role.eq('Targeted Receiver').sum()), rows=int(mask.sum()))


def ratio(frame, numerator, denominator):
    """Stratified finite-population ratio with linearized sampling standard error."""
    weight = frame.population_pairs / PER_STRATUM
    denominator_total = float((weight*denominator).sum())
    point = float((weight*numerator).sum() / denominator_total)
    residual = numerator - point*denominator
    strata = frame.assign(residual=residual).groupby(['week', 'pass_block'])
    population = strata.population_pairs.first()
    n = strata.size()
    variance = (population**2 * (1 - n/population) * strata.residual.var() / n).sum()
    se = math.sqrt(variance) / denominator_total
    return dict(weighted_fraction=point, sample_numerator=int(numerator.sum()), sample_denominator=int(denominator.sum()),
                design_standard_error=se, design_approx_ci95=[point-1.96*se, point+1.96*se])


def summarize(frame):
    zero = frame.forecast_shift.eq(0)
    plays = pd.Series(1, index=frame.index)
    values = {}
    for name, counts in [('play_exposures', plays), ('target_player_trajectories', frame.players),
                         ('supervised_player_frames', frame.rows), ('defender_player_frames', frame.defenders*frame.horizon),
                         ('receiver_player_frames', frame.receivers*frame.horizon)]:
        for kind, flag in [('zero_shift', zero), ('positive_shift', ~zero)]:
            values[f'{kind}_{name}'] = ratio(frame, counts * flag, counts)
    values['added_pre_release_or_release_endpoint_rows_over_all_rows'] = ratio(frame, frame.forecast_shift*frame.players, frame.rows)
    values['post_release_rows_at_shifted_origin_over_all_rows'] = ratio(frame, (~zero)*frame.original_horizon*frame.players, frame.rows)
    parts = ['zero_shift_supervised_player_frames', 'added_pre_release_or_release_endpoint_rows_over_all_rows',
             'post_release_rows_at_shifted_origin_over_all_rows']
    np.testing.assert_allclose(sum(values[p]['weighted_fraction'] for p in parts), 1., rtol=0, atol=1e-14)
    return values


def main():
    global DATASET
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Run on CPU with CUDA_VISIBLE_DEVICES empty')
    torch.set_num_threads(1)
    cache_path = ROOT/'data/cache/leading_reference/data.pkl'
    normal_path = ROOT/'research/discovery_20261127_normalization.json'
    with cache_path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != PINNED_CACHE_SHA256:
            raise ValueError('Cache checksum mismatch')
        stream.seek(0)
        cache = pickle.load(stream)
    reference, configuration = _load_reference(SOURCE)
    if cache['source_sha256'] != SOURCE_SHA256 or cache['source_configuration'] != json.loads(json.dumps(dict(configuration))):
        raise ValueError('Cache and source disagree')
    normal = load_contract(normal_path, PINNED_CACHE_SHA256)
    verify_cache_binding(normal, cache)
    frame = cache['training'].reset_index(drop=True)  # Original full-frame positional indexes feed the augmentation seed.
    if len(frame) != 12544 or set(frame.week) != set(range(1, 17)) or not frame.game_play_id.is_unique or len(frame)%64:
        raise ValueError('Unexpected training roster or last-batch truncation')
    DATASET = LeadingPlayDataset(apply_normalization(reference, normal), configuration, frame, cache['data'], train=True, seed=TRAIN_SEED)
    rng = np.random.default_rng(SAMPLE_SEED)
    draws = []
    for week, indices in frame.groupby('week', sort=True).indices.items():
        for block in (1, 31, 61, 91):
            population = len(indices)*30
            for offset in rng.choice(population, PER_STRATUM, replace=False):
                epoch_index, play_index = divmod(int(offset), len(indices))
                draws.append((int(week), block, population, block+epoch_index, int(indices[play_index])))
    with mp.get_context('fork').Pool(4) as pool:
        samples = pd.DataFrame(pool.map(replay, draws, chunksize=32))
    if len(samples) != 8192 or samples.duplicated(['epoch','dataset_index']).any():
        raise ValueError('Unexpected stratified draws')
    counts = samples.groupby(['week','pass_block']).size()
    if len(counts) != 64 or not counts.eq(PER_STRATUM).all() or set(samples.epoch) != set(range(1,121)):
        raise ValueError('Incomplete week/pass coverage')
    sample_path = HERE/'diagnostics_exposure_samples.csv'
    samples.to_csv(sample_path,index=False)
    result = dict(source='LeadingPlayDataset.__getitem__ with train=True, full original roster indices and pass numbers',
                  cache_sha256=PINNED_CACHE_SHA256, source_sha256=SOURCE_SHA256, normalization_contract=normal['contract_sha256'],
                  implementation_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__).resolve(), ROOT/'src/nfl_leading_dataset.py', ROOT/'scripts/fit_leading_normalization.py')},
                  passes=list(range(1,121)), seed=TRAIN_SEED, configured_shift_rate=DATASET.source.frame_shift_rate,
                  sample_design='SRS without replacement of 128 (pass, original dataset index) pairs per week x 30-pass block; weights N_stratum / 128',
                  sample_seed=SAMPLE_SEED, population_play_passes=len(frame)*120, sample_play_passes=len(samples),
                  distinct_sampled_plays=samples.dataset_index.nunique(), sampled_passes=samples.epoch.nunique(),
                  weeks=list(range(1,17)), population_plays_by_week={str(k):int(v) for k,v in frame.week.value_counts().sort_index().items()},
                  sample_receipt_sha256=sha256(sample_path), sample_file=sample_path.name, cpu_processes=4,
                  torch_threads_per_process=1, measures=summarize(samples))
    (HERE/'diagnostics_exposure.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result['measures'], indent=2), flush=True)


if __name__ == '__main__':
    main()
