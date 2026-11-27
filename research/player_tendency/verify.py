"""Independently align raw endpoint requests and re-pool the saved game predictions."""
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from prepare import HERE, KEY, ROOT, checked, require, sha, write_json


def raw_week(item):
    week, plays = item
    files = json.loads((ROOT/'data/cache/leading_reference/manifest.json').read_bytes())['dataset_files']
    hashes = {f['path']:f['sha256'] for f in files}
    x = f'data/raw/train/input_2023_w{week:02d}.csv'
    y = f'data/raw/train/output_2023_w{week:02d}.csv'
    obs = pd.read_csv(io.BytesIO(checked(x,hashes[x])), usecols=KEY+['player_to_predict','player_role','player_position','player_height','player_weight','num_frames_output'])
    obs = obs[obs.player_to_predict & obs.num_frames_output.ge(15)].drop_duplicates().merge(plays[KEY[:2]],on=KEY[:2],validate='many_to_one')
    labels = pd.read_csv(io.BytesIO(checked(y,hashes[y])), usecols=KEY+['frame_id','x','y'],float_precision='round_trip')
    both = obs.merge(labels[labels.frame_id.isin([15,20])],on=KEY,validate='one_to_many')
    both['role'] = both.player_role.map({'Defensive Coverage':'defender','Targeted Receiver':'receiver'})
    height = both.player_height.str.split('-',expand=True).astype(int)
    both['height_inches'] = height[0]*12+height[1]
    return both.rename(columns={'frame_id':'endpoint','x':'truth_x','y':'truth_y','player_position':'position'})


def main():
    p = pd.read_parquet(HERE/'oof_predictions.parquet')
    result = json.loads((HERE/'result.json').read_bytes())
    require(sha(HERE/'oof_predictions.parquet')==result['prediction_sha256'],'Prediction hash')
    roster = pd.DataFrame(json.loads((ROOT/'data/cache/leading_reference/split.json').read_bytes())['training']).astype({'game_id':'int64','play_id':'int64'})
    with ThreadPoolExecutor(4) as pool:
        raw = pd.concat(pool.map(raw_week,roster.groupby('week')),ignore_index=True)
    keys = KEY+['endpoint']
    cols = keys+['role','position','height_inches','player_weight','num_frames_output','truth_x','truth_y']
    require(not p.duplicated(keys).any() and not raw.duplicated(keys).any(),'Duplicated endpoints')
    pd.testing.assert_frame_equal(raw.sort_values(keys,ignore_index=True)[cols],p.sort_values(keys,ignore_index=True)[cols],check_dtype=False,check_exact=True)
    folds = json.loads((ROOT/'research/proxy_targets/training_game_screen.json').read_bytes())['folds']
    require(all(set(p[p.fold==f].game_id)==set(g) for f,g in enumerate(folds)),'Game membership')
    for (role,e,f), g in p.groupby(['role','endpoint','fold']):
        fit = p[(p.role==role)&(p.endpoint==e)&~p.game_id.isin(folds[f])]
        unseen = g.nfl_id.map(fit.nfl_id.value_counts()).fillna(0).to_numpy(int)
        np.testing.assert_array_equal(unseen,g.id_train_rows)
        sel = g[unseen==0]
        np.testing.assert_array_equal(sel[['size_x','size_y']],sel[['player_x','player_y']])
    rmse = result['subsets']['all']['rmse_yards']
    truth = p[['truth_x','truth_y']].to_numpy()
    sums = pd.DataFrame({n:np.sum((p[[n+'_x',n+'_y']].to_numpy()-truth)**2,axis=1) for n in rmse})
    game = sums.assign(rows=1,game_id=p.game_id).groupby('game_id').sum()
    indices = np.random.default_rng(427).choice(len(game),(3000,len(game)))
    for n in rmse:
        np.testing.assert_allclose(np.sqrt(game[n].sum()/(2*len(p))),rmse[n],atol=1e-14,rtol=0)
    for pair,val in result['subsets']['all']['comparisons'].items():
        ref,arm=pair.split('_minus_')
        count = 2*game.rows.to_numpy()[indices].sum(1)
        gain = np.sqrt(game[ref].to_numpy()[indices].sum(1)/count)-np.sqrt(game[arm].to_numpy()[indices].sum(1)/count)
        np.testing.assert_allclose(np.quantile(gain,[.025,.975]),val['gain_ci95'],atol=1e-14,rtol=0)
    game.rename(columns={k:k+'_squared_error_sum' for k in rmse}).to_csv(HERE/'games.csv',float_format='%.17g')
    write_json(HERE/'verification.json',dict(rows=len(p),games=len(game),raw_endpoint_and_metadata_exact=True,
               training_exposures_verified=True,unseen_fallback_exact=True,all_pooled_scores_and_intervals_verified=True,
               pooled_game_sums_sha256=sha(HERE/'games.csv'),prediction_sha256=sha(HERE/'oof_predictions.parquet')))
    print('Raw-key, metadata, fold, exposure, unseen-player and paired interval verification passed.',flush=True)


if __name__=='__main__':
    main()
