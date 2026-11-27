"""Replay receiver/peer identities, privileged corrections and game-level uncertainty."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'runtime/origin_innovation/extraction'
WORK = ROOT / 'runtime/receiver_control_variate_audit'
KEY = ['game_id','play_id','nfl_id','frame_id']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(directory):
    r = json.loads((directory/'result.json').read_bytes())
    dest = directory/'held_out_residuals.parquet'
    if digest(dest) != r['held_out_residual_sha256'] or any(digest(SOURCE/k)!=v for k,v in r['inputs_sha256'].items()):
        raise ValueError('Source or held-out artifact hash mismatch')
    f = pd.read_parquet(SOURCE/'train_features.parquet',columns=KEY+['pred_x','pred_y','player_role','play_direction','week','release_x','release_y'])
    labels = pd.read_parquet(SOURCE/'train_labels.parquet')
    obs = f.merge(labels,on=KEY,how='outer',validate='one_to_one',indicator=True)
    if not obs['_merge'].eq('both').all():
        raise ValueError('Forecast/label keys differ')
    for axis in 'xy':
        obs['e_'+axis] = (obs[axis] - obs['pred_'+axis])*np.where(obs.play_direction.eq('left'),-1.,1.)
    df = pd.read_parquet(dest)
    if df.duplicated(KEY).any():
        raise ValueError('Invalid held-out keys')
    own = obs.loc[obs.player_role.eq('Defensive Coverage')].set_index(KEY).sort_index()
    d = df.set_index(KEY).sort_index()
    pd.testing.assert_index_equal(d.index,own.index)
    np.testing.assert_array_equal(own[['e_x','e_y']],d[['def_error_x','def_error_y']])
    rx = obs.loc[obs.player_role.eq('Targeted Receiver')].set_index(['game_id','play_id','frame_id'])
    rx = rx.loc[d.index.droplevel('nfl_id')]
    np.testing.assert_array_equal(rx.nfl_id,d.receiver_id)
    np.testing.assert_array_equal(rx[['e_x','e_y']],d[['rx_error_x','rx_error_y']])
    # Independently pick the nearest release-position neighbor once per play.
    nearest = {}
    release = own.reset_index().query('frame_id == 1')
    for key,g in release.groupby(['game_id','play_id']):
        g = g.sort_values('nfl_id')
        xy = g[['release_x','release_y']].to_numpy()
        if len(xy) < 2:
            continue
        dist = np.square(xy[:,None,:]-xy[None,:,:]).sum(-1)
        np.fill_diagonal(dist,np.inf)
        for who,peer in zip(g.nfl_id,g.nfl_id.to_numpy()[dist.argmin(1)],strict=True):
            nearest[(*key,who)] = peer
    peer_ids = pd.Series(nearest).reindex(d.index.droplevel('frame_id')).to_numpy()
    np.testing.assert_array_equal(peer_ids,d.nfl_id_peer)
    present = df.nfl_id_peer.notna()
    peer_keys = df.loc[present,KEY].copy(); peer_keys['nfl_id'] = df.loc[present,'nfl_id_peer'].astype(int)
    np.testing.assert_array_equal(own.loc[pd.MultiIndex.from_frame(peer_keys),['e_x','e_y']],df.loc[present,['peer_error_x','peer_error_y']])
    folds = json.loads((ROOT/'research/proxy_targets/training_game_screen.json').read_bytes())['folds']
    for i, ids in enumerate(folds):
        if set(df.loc[df.fold.eq(i),'game_id']) != set(ids):
            raise ValueError('Whole-game fold assignment mismatch')
    def vec(name):
        return df[[name+'_x',name+'_y']].to_numpy()
    err = vec('def_innovation')
    for coef in r['coefficients']:
        arm = coef['arm']
        sel = (df.fold.eq(coef['fold']) & df.band.eq(coef['band'])).to_numpy()
        if arm != 'receiver':
            sel &= present.to_numpy()
        if arm == 'joint':
            z=np.column_stack([vec('rx_innovation')[sel],vec('peer_innovation')[sel]])
        else:
            z=vec('rx_innovation' if arm == 'receiver' else 'peer_innovation')[sel]
        B=np.array(coef['control_by_defender_xy'])
        np.testing.assert_allclose(z@B,vec(arm)[sel],atol=1e-13,rtol=1e-13)
        if arm=='receiver':
            np.testing.assert_allclose(vec('rx_error')[sel]@B,vec('raw_receiver')[sel],atol=1e-13,rtol=1e-13)
    tables=[]
    for tag, data in r['release_residual_summary'].items():
        start = 21 if '21plus' in tag else 11 if '11plus' in tag else 1
        sel = df.frame_id.ge(start).to_numpy()
        if 'peer_available' in tag:
            sel &= present.to_numpy()
        base=err[sel]
        game=df.loc[sel,'game_id'].to_numpy()
        for arm, stats in data['arms'].items():
            adjusted=base-vec(arm)[sel]
            np.testing.assert_allclose(np.var(adjusted,axis=0).mean(),stats['residual_variance_yards2'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(np.mean(base*base-adjusted*adjusted),stats['mse_reduction_yards2'],atol=1e-12,rtol=0)
            grouped=pd.DataFrame({'game_id':game,'rows':1,'baseline_sse':np.square(base).sum(1),'adjusted_sse':np.square(adjusted).sum(1)}).groupby('game_id').sum()
            idx=np.random.default_rng(427).choice(len(grouped),size=(3000,len(grouped)),replace=True)
            diff=(grouped.baseline_sse-grouped.adjusted_sse).to_numpy()[idx].sum(1)
            denom=2*grouped.rows.to_numpy()[idx].sum(1)
            np.testing.assert_allclose(np.quantile(diff/denom,[.025,.975]),stats['mse_reduction_ci95_yards2'],atol=1e-12,rtol=0)
            tables.append(grouped.reset_index().assign(subset=tag,arm=arm))
    game_table=directory/'game_sums.csv'
    pd.concat(tables,ignore_index=True).to_csv(game_table,index=False,float_format='%.17g')
    return dict(checked_defender_rows=len(df), matched_receiver_rows=len(rx), matched_peer_rows=int(present.sum()),
                verified_coefficient_matrices=len(r['coefficients']), checked_game_folds=len(folds),
                bootstrap_and_variance_tolerance_yards2=1e-12,game_sums_sha256=digest(game_table),
                result_sha256=digest(directory/'result.json'),held_out_residual_sha256=digest(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--directory',type=Path,default=WORK/'audit')
    print(json.dumps(verify(p.parse_args().directory),indent=2))
