"""Replay saved endpoint labels, inertia, game membership and scores from weekly CSVs."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ['game_id', 'play_id', 'nfl_id']


def main():
    result = json.loads((HERE/'result.json').read_text())
    for path, expected in result['hashes'].items():
        if hashlib.sha256((HERE/path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Source or result bytes changed: {path}')
    hashes = json.loads((HERE/'table_receipt.json').read_text())['verified_files']
    def checked(path):
        raw = (ROOT/path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[path]:
            raise ValueError(f'Raw file changed: {path}')
        return raw
    folds = json.loads(checked('research/proxy_targets/training_game_screen.json'))['folds']
    train = pd.DataFrame(json.loads(checked('data/cache/leading_reference/split.json'))['training'])
    train = train.astype({'game_id':'int64', 'play_id':'int64'})
    forecast = pd.read_parquet(HERE/'oof_predictions.parquet')
    if forecast.duplicated(KEY+['endpoint']).any():raise ValueError('Duplicate prediction keys')
    for fold, group in forecast.groupby('fold'):
        if set(group.game_id) != set(folds[fold]):raise ValueError('Fold replay mismatch')
    rows = []
    for week, games in train.groupby('week'):
        def read(kind, extra):
            return pd.read_csv(io.BytesIO(checked(f'data/raw/train/{kind}_2023_w{week:02d}.csv')),
                               usecols=KEY+['frame_id','x','y']+extra,float_precision='round_trip').merge(
                                   games[KEY[:2]],on=KEY[:2],validate='many_to_one')
        a=read('input',['player_to_predict','player_role','num_frames_output'])
        latest=a.groupby(KEY[:2]).frame_id.transform('max')
        defender=a.player_to_predict & a.player_role.eq('Defensive Coverage')
        release=a.loc[defender & a.frame_id.eq(latest),KEY+['x','y','num_frames_output']]
        receiver=a.loc[a.player_role.eq('Targeted Receiver') & a.frame_id.eq(latest),KEY[:2]].drop_duplicates()
        prev=a.loc[defender & a.frame_id.eq(latest-3),KEY+['x','y']]
        length=a.loc[defender].groupby(KEY,as_index=False).size().rename(columns={'size':'observations'})
        valid=release.merge(receiver,on=KEY[:2],validate='many_to_one').merge(prev,on=KEY,suffixes=('_0','_3'),validate='one_to_one').merge(length,on=KEY,validate='one_to_one')
        truth=read('output',[])
        for h in (15,20):
            tab=valid[valid.num_frames_output.ge(h)].merge(truth[truth.frame_id.eq(h)],on=KEY,how='left',validate='one_to_one')
            for axis in 'xy':
                tab['inertia_'+axis]=tab[axis+'_0']+(tab[axis+'_0']-tab[axis+'_3'])/.3*(h/10)
            rows.append(tab.assign(week=week, endpoint=h))
    ids=KEY+['endpoint']; replay=pd.concat(rows).set_index(ids).sort_index(); pred=forecast.set_index(ids).sort_index()
    pd.testing.assert_index_equal(pred.index,replay.index)
    for col in ['observations','num_frames_output','week']:
        np.testing.assert_array_equal(pred[col],replay[col])
    for axis in 'xy':
        np.testing.assert_array_equal(pred['truth_'+axis],replay[axis]);np.testing.assert_allclose(pred['inertia_'+axis],replay['inertia_'+axis],atol=1e-13,rtol=0)
    max_diff=0.
    def gain(r):
        truth=r[['truth_x','truth_y']].to_numpy()
        rmse={arm:float(np.sqrt(np.mean((r[[arm+'_x',arm+'_y']].to_numpy()-truth)**2))) for arm in ['recent','older','inertia']}
        return rmse,rmse['recent']-rmse['older']
    for name,group in [('all',forecast),('covered',forecast[forecast.observations.gt(20)])]:
        for endpoint,g in [('pooled',group),('15',group[group.endpoint.eq(15)]),('20',group[group.endpoint.eq(20)])]:
            s=result['subsets'][name][endpoint];scores,delta=gain(g)
            for arm,value in scores.items():max_diff=max(max_diff,abs(value-s['rmse_yards'][arm]))
            max_diff=max(max_diff,abs(delta-s['gain_yards']))
            for f,sub in g.groupby('fold'):
                max_diff=max(max_diff,abs(gain(sub)[1]-s['folds'][f]['gain_yards']))
            wins=sum(gain(game)[1]>0 for _,game in g.groupby('game_id'))
            if wins!=s['games_won']:raise ValueError('Game count mismatch')
    if max_diff>1e-12:raise ValueError(f'Score difference {max_diff}')
    evidence=dict(endpoint_rows=len(pred), games=int(forecast.game_id.nunique()), verified_raw_weeks=list(range(1,17)),
                  max_score_or_fold_gain_difference_yards=max_diff,raw_truth_exact=True,
                  inertia_tolerance_yards=1e-13,endpoint_key_sets_equal=True,folds_and_game_wins_verified=True,
                  protocol_sha256=result['hashes']['protocol.md'], forecast_sha256=result['hashes']['oof_predictions.parquet'])
    (HERE/'verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence))


if __name__=='__main__':main()
