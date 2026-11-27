"""Verify exposure, learned weights, raw scores and paired intervals from saved artifacts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUNTIME=ROOT/'runtime/transfer_weighting'
KEY=['game_id','play_id','nfl_id','frame_id']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check(ok,message):
    if not ok:raise ValueError(message)


def main():
    result=json.loads((RUNTIME/'evaluation/result.json').read_bytes());split=result['split']; inner=set(split['inner_game_ids']);outer=set(split['outer_game_ids'])
    train=pd.read_parquet(ROOT/'runtime/origin_innovation/extraction/train_features.parquet',
                          columns=KEY+['eligible','player_role','week'])
    check(set(train.week)==set(range(1,17)) and inner|outer==set(train.game_id) and not inner&outer,'Training split changed')
    actual=[]
    for origin in ['release','early']:
        for role in ['Defensive Coverage','Targeted Receiver']:
            for late in [False,True]:
                mask=train.game_id.isin(inner)&train.player_role.eq(role)&train.frame_id.gt(10).eq(late)
                if origin=='early':mask&=train.eligible
                actual.append(int(mask.sum()))
    traces={}
    for arm,fit in result['fits'].items():
        path=RUNTIME/arm/'weight_trace.json';check(digest(path)==fit['weight_trace_sha256'],'Trace hash differs')
        trace=json.loads(path.read_bytes());traces[arm]=trace
        check(len(trace)==fit['updates'] and all(e['group_rows']==actual for e in fit['epochs']), 'Incomplete inner exposure')
        count=np.array([r['rows'] for r in trace]);w=np.array([r['weights'] for r in trace]);logits=np.vstack((np.zeros(8),[r['logits_after'] for r in trace[:-1]]))
        p=count/count.sum(1,keepdims=True);a=np.tanh(logits)
        np.testing.assert_allclose(1+.45*(a-(p*a).sum(1,keepdims=True)),w,atol=1e-12,rtol=0)
        np.testing.assert_allclose((w*p).sum(1),1,atol=1e-12,rtol=0)
        np.testing.assert_allclose((count*w).sum(0)/count.sum(0),fit['exposure_weighted_mean_weights'],atol=1e-12,rtol=0)
        check(w.min()>=.1 and w.max()<=1.9 and (arm!='constant' or np.all(w==1)),'Weight floor or control changed')
    for k in ('feedback_mse','weights','rows','group_mse','hypergradient'):
        np.testing.assert_array_equal(traces['constant'][0][k],traces['learned'][0][k])
    pred_path=RUNTIME/'evaluation/forecasts.parquet';check(digest(pred_path)==result['forecasts_sha256'],'Forecast hash differs')
    f=pd.read_parquet(pred_path).sort_values(KEY).reset_index(drop=True)
    raw=[]
    for week in [17,18]:
        name=f'output_2023_w{week}.csv';path=ROOT/'data/raw/train'/name
        check(digest(path)==result['raw_sha256']['data/raw/train/'+name], 'Raw output hash differs')
        raw.append(pd.read_csv(path,usecols=KEY+['x','y']).assign(week=week))
    raw=pd.concat(raw,ignore_index=True).sort_values(KEY).reset_index(drop=True)
    check(f[KEY+['week']].equals(raw[KEY+['week']]) and not f.duplicated(KEY).any() and len(f)==62758 and
          not (inner|outer)&set(f.game_id), 'Development keys or split overlap')
    y=raw[['x','y']].to_numpy();np.testing.assert_array_equal(f[['x','y']],y)
    errors={a:np.square(f[[a+'_x',a+'_y']].to_numpy()-y).mean(1) for a in ['source','constant','learned']}
    diffs=[]
    for a,e in errors.items():diffs.append(abs(np.sqrt(e.mean())-result['scores']['all'][a]))
    game=pd.DataFrame({'game':f.game_id,'n':1,**errors}).groupby('game').sum()
    idx=np.random.default_rng(0).choice(len(game),size=(2000,len(game)),replace=True);n=game.n.to_numpy()[idx].sum(1)
    for k,pair in result['paired_gains'].items():
        a,b=k.split('_vs_');gain=np.sqrt(game[b].to_numpy()[idx].sum(1)/n)-np.sqrt(game[a].to_numpy()[idx].sum(1)/n)
        ci=np.quantile(gain,[.025,.975]);diffs.extend(np.abs(ci-[pair['ci95_low_yards'],pair['ci95_high_yards']]))
        check(int((game[b]>game[a]).sum())==pair['wins'],'Paired game wins differ')
    check(max(diffs)<1e-12, 'Replay score differs')
    return dict(raw_rows=len(f),dev_games=len(game),inner_games=len(inner),feedback_games=len(outer),groups_per_pass=actual,
                optimizer_updates_per_arm=len(traces['learned']),first_updates_identical=True,weight_normalization_verified=True,
                max_score_or_interval_difference_yards=float(max(diffs)),result_sha256=digest(RUNTIME/'evaluation/result.json'))


if __name__=='__main__':print(json.dumps(main(),indent=2,allow_nan=False))
