"""Publish deterministic field means and separate law parameters without raw outcomes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet
import torch

from common import ARMS, FREEZE, GAUSSIAN, ROOT, check, configure, dump, read, release, sha
from model import PathLaw, expected_offset
from scene import SceneHead, expectation
from research.role_corridor_energy.forecast import seal


@torch.inference_mode()
def emit(batch, heads, tables, loadings):
    players = max(record.inputs.targets for record in batch)
    steps = max(record.inputs.horizon for record in batch)
    features = torch.zeros(len(batch), players, 269)
    lengths = torch.zeros(len(batch), players, dtype=torch.long)
    for index, record in enumerate(batch):
        players_in_play = record.inputs.targets
        features[index,:players_in_play] = torch.from_numpy(record.features)
        lengths[index,:players_in_play] = record.inputs.horizon
    offsets = {}
    for arm in ('mean_only','continuous'):
        curves = heads[arm](features,lengths,steps)
        offsets[arm] = expected_offset(curves).numpy()
        if arm == 'continuous':
            dispersion = curves[...,1:,:].numpy()
    for arm in ('mean_mse','player_energy'):
        paths, logits, _mask = heads[arm](features,lengths)
        offsets[arm] = expectation(paths,logits).numpy()
    for index, record in enumerate(batch):
        play = record.inputs
        players_in_play, horizon = play.targets, play.horizon
        native = record.native.reshape(-1,2)
        sign = -1 if play.left else 1
        row = dict(game_id=record.game,play_id=record.play,nfl_id=np.repeat(play.ids[:players_in_play],horizon),
                   frame_id=np.tile(np.arange(1,horizon+1),players_in_play),week=record.week,horizon=horizon,
                   player_role=np.repeat(play.roles[:players_in_play],horizon),play_direction='left' if play.left else 'right',
                   native_x=native[:,0],native_y=native[:,1])
        for arm, offset in offsets.items():
            point = native + sign*offset[index,:players_in_play,:horizon].reshape(-1,2)
            row[arm+'_x'], row[arm+'_y'] = point.T
        loadings.append(sign*dispersion[index,:players_in_play,:horizon].reshape(-1,3,2))
        tables.append(pd.DataFrame(row))


def run(seed):
    prior, dest = configure(seed)
    fit = read(dest/'fit.json')
    base = read(prior/'fit/fit.json')
    binding = read(prior/'inputs.json')
    check(fit['freeze'] == sha(FREEZE) and fit['seed'] == seed and fit['control_fit'] == sha(prior/'fit/fit.json'), 'Mismatched fit')
    inputs = [ROOT/f'data/raw/train/input_2023_w{week}.csv' for week in (17,18)]
    parents = [Path(binding[name]) for name in ('role','moving')]
    end_states = [dest/f'{arm}.pt' for arm in ARMS] + [prior/'fit'/f'{arm}.pt' for arm in release.ARMS]
    src_hash = sha(Path(__file__))
    allowed = [dest, release.SPLIT, release.MANIFEST, Path(sys.base_prefix), ROOT/'.venv-neural', Path('/usr/lib'),
               Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo'),*inputs,*parents,*end_states]
    abi = seal(allowed)
    denied = []
    for path in [ROOT/f'data/raw/train/output_2023_w{week}.csv' for week in (17,18)] + [GAUSSIAN,prior/'release/means.parquet',ROOT/'data/cache/leading_reference/data.pkl']:
        try:
            path.open('rb').close()
        except PermissionError:
            denied.append(str(path.relative_to(ROOT)))
        else:
            raise RuntimeError('Unrestricted release process: '+str(path))
    heads = {}
    for arm,path in zip((*ARMS,*release.ARMS),end_states,strict=True):
        digest = fit['arms'][arm]['checkpoint'] if arm in ARMS else base['fits'][arm]['checkpoint_sha256']
        check(sha(path) == digest,'Wrong state '+arm)
        state = torch.load(path, map_location='cpu', weights_only=True)
        if arm in ARMS:
            check((state['seed'],state['arm'],state['freeze']) == (seed,arm,fit['freeze']), 'Wrong new head identity')
            head, weights = PathLaw(), state['state']
        else:
            check((state['arm'],state['role_sha256'],state['corridor_sha256']) == (arm,binding['role_sha256'],binding['moving_sha256']), 'Wrong four-path identity')
            head, weights = SceneHead(), state['state_dict']
        head.load_state_dict(weights, strict=True)
        heads[arm] = head.eval().requires_grad_(False)
    parent = release.serving.RoleCorridorPredictor()
    roster, files = release.roster('validation')
    tables, loadings, batch = [], [], []
    for week, group in roster.groupby('week'):
        raw = release.raw_table('input',week,group,files)
        for record in release.release_week(parent,raw,group,week):
            batch.append(record)
            if len(batch) == 64:
                emit(batch,heads,tables,loadings)
                batch = []
        print(f'Week {week}: {len(group)} input-only plays', flush=True)
    if batch:
        emit(batch,heads,tables,loadings)
    frame = pd.concat(tables,ignore_index=True).sort_values(release.KEYS)
    payload = np.concatenate(loadings)[frame.index]
    check(len(frame) == 62758 and len(tables) == 1559 and not frame.duplicated(release.KEYS).any(), 'Wrong request universe')
    check(np.isfinite(payload).all() and np.isfinite(frame.filter(regex='_[xy]$').to_numpy()).all(),'Nonfinite forecast')
    frame.to_parquet(dest/'means.parquet',index=False)
    np.save(dest/'loadings.npy',payload,allow_pickle=False)
    hashes = {name:sha(dest/name) for name in ('means.parquet','loadings.npy')}
    for name in hashes:
        (dest/name).chmod(0o444)
    dump(dest/'sealed.json', dict(rows=len(frame),plays=len(tables),fit=sha(dest/'fit.json'),seed=seed,freeze=fit['freeze'],
                                 inputs={str(path.relative_to(ROOT)):sha(path) for path in inputs},source=src_hash,artifacts=hashes,
                                 landlock_abi=abi,denied=denied,point_estimator='analytic; zero draws'))
    print(f'Seed {seed} sealed {len(frame)} raw requests',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=range(3))
    run(parser.parse_args().seed)
