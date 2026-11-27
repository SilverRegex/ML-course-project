"""Reproduce the paired raw scores and exercise the observed-state and inference boundaries."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from data import ALLOW, EXTRACTION, KEYS, ROOT, RUNTIME, digest, read_context, require, sources
from model import FlightTransition
from pilot import ARMS, predict


def check_states():
    model = FlightTransition()
    generator = torch.Generator().manual_seed(661)
    context = torch.randn(3,7,21,generator=generator)
    target = torch.randn(3,7,2,generator=generator)
    valid = torch.arange(7)[None,:] < torch.tensor([7,5,3])[:,None]
    require(model(context).eq(0).all(),'Initial rollout differs from the champion')
    with torch.no_grad():
        model.net[-1].weight.copy_(torch.randn(model.net[-1].weight.shape,generator=generator)*.2)
    a,b,u = model.coefficients(context)
    free = model(context)
    expected_steps = []
    for i,j in torch.nonzero(valid,as_tuple=False).tolist():
        if j>0:
            prev = target[i,j-1]
            old = target[i,j-2] if j>1 else torch.zeros_like(prev)
            expected_steps.append((a[i,j]*prev + b[i,j]*(prev-old) + u[i,j] - target[i,j]).square())
    expected = torch.stack(expected_steps).mean()
    total, free_loss, step_loss = model.objective(context,target,valid,True)
    torch.testing.assert_close(step_loss,expected)
    torch.testing.assert_close(free_loss,(free[valid]-target[valid]).square().mean())
    torch.testing.assert_close(total,free_loss+step_loss)
    model.zero_grad(); expected.backward()
    require(model.net[0].weight.grad.abs().sum()>0 and torch.isfinite(model.net[-1].weight.grad).all(),'Missing observed-state gradients')
    changed = target.clone(); changed[:,1] += 5
    _,_,step_changed = model.objective(context,changed,valid,True)
    require(step_loss!=step_changed and torch.equal(model(context),free),'Observed states should affect only supervision')
    padded = context.clone(); padded[~valid] = 1000
    torch.testing.assert_close(model(padded)[valid],free[valid],rtol=0,atol=0)


def check(directory):
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    check_states()
    result = json.loads((directory/'result.json').read_bytes())
    frame = pd.read_parquet(directory/'forecasts.parquet')
    require(digest(directory/'forecasts.parquet')==result['forecast_sha256'],'Forecast hash changed')
    # Deny all reads of label parquet files while reconstructing and predicting development inputs.
    actual_reader = pd.read_parquet
    def proposals_only(path,columns=None):
        require(path==EXTRACTION/'dev_features.parquet' and columns==ALLOW,'Requested label parquet or unapproved feature')
        return actual_reader(path,columns=columns)
    manifest,obs = sources()
    with patch.object(pd,'read_parquet',proposals_only):
        tracks = read_context('dev',manifest,obs)
        for arm in ARMS:
            path = directory/(arm+'.pt')
            require(digest(path)==result['fit'][arm]['checkpoint_sha256'],'Checkpoint hash changed')
            state = torch.load(path,map_location='cpu',weights_only=True)
            model = FlightTransition().eval(); model.load_state_dict(state['state_dict'],strict=True)
            direct,_ = predict(tracks,model)
            np.testing.assert_array_equal(direct,frame[[arm+'_x',arm+'_y']])
    raw = pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=KEYS+['x','y'],float_precision='round_trip')
                     for w in (17,18)]).sort_values(KEYS,ignore_index=True)
    require(raw[KEYS].equals(frame[KEYS]) and not raw.duplicated(KEYS).any(),'Scored keys differ from raw CSVs')
    game = pd.read_csv(directory/'games.csv')
    np.testing.assert_array_equal(game.game_id,raw.game_id.unique())
    draws = np.random.default_rng(0).choice(len(game),(2000,len(game)))
    counts = raw.groupby('game_id').size().to_numpy()
    np.testing.assert_array_equal(counts,game.rows)
    sampled = {}
    for arm in ('champion',)+ARMS:
        sq = (frame[[arm+'_x',arm+'_y']].to_numpy() - raw[['x','y']].to_numpy())**2
        ss = pd.Series(sq.sum(1)).groupby(raw.game_id).sum().to_numpy()
        np.testing.assert_allclose(ss,game[arm+'_squared_error_sum'],rtol=1e-15)
        np.testing.assert_allclose(np.sqrt(sq.mean()),result['scores']['all']['rmse'][arm],rtol=1e-15)
        sampled[arm] = np.sqrt(ss[draws].sum(1)/(2*counts[draws].sum(1)))
    for name,values in result['paired'].items():
        candidate,comparator = name.split('_vs_')
        interval = np.percentile(sampled[comparator]-sampled[candidate],[2.5,97.5])
        np.testing.assert_allclose(interval,[values['ci95_low_yards'],values['ci95_high_yards']],atol=1e-15,rtol=0)
    print(json.dumps(dict(raw_keys=len(raw),whole_games=len(game),paired_intervals=len(result['paired']),
                          bitwise_release_only_checkpoint_replays=len(ARMS),observed_step_matches_manual=True,
                          true_states_change_auxiliary_loss_only=True,valid_rollout_independent_of_padding=True)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=RUNTIME/'pilot')
    check(parser.parse_args().output)
