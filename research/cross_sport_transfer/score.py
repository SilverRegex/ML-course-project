"""Evaluate both frozen arms on every original NFL development key and whole game."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from acquire import HERE,ROOT,RUN,FROZEN,sha,write
from data import KEY,require
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors


def score():
    fits=json.loads((HERE/'fits.json').read_bytes());require(HERE/'protocol.md',fits['protocol_sha256']);assert fits['protocol_sha256']==FROZEN
    p=RUN/'forecasts.parquet';require(p,fits['forecasts_sha256']);f=pd.read_parquet(p);manifest=ROOT/'data/cache/leading_reference/manifest.json';require(manifest,'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45');hashes={o['path']:o['sha256'] for o in json.loads(manifest.read_bytes())['dataset_files']};truth=[];files={}
    for week in (17,18):
        name=f'data/raw/train/output_2023_w{week}.csv';require(ROOT/name,hashes[name]);files[name]=hashes[name];truth.append(pd.read_csv(ROOT/name,usecols=KEY+['x','y'],float_precision='round_trip').assign(week=week))
    truth=pd.concat(truth).sort_values(KEY).reset_index(drop=True);assert f[KEY+['week']].equals(truth[KEY+['week']]) and not truth.duplicated(KEY).any() and len(f)==62758 and f.game_id.nunique()==32
    reference=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet';require(reference,'77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae');rf=pd.read_parquet(reference);rf[KEY]=rf[KEY].astype('int64');rf=rf.sort_values(KEY).reset_index(drop=True);pd.testing.assert_frame_equal(truth[KEY],rf[KEY]); maxdiff=float(np.abs(rf[['pred_x','pred_y']].to_numpy()-f[['champion_x','champion_y']].to_numpy()).max());assert maxdiff<2e-5
    y=truth[['x','y']].to_numpy();arms=('champion','nfl_only','transfer');err={a:squared_errors(f[[a+'_x',a+'_y']].to_numpy()-y) for a in arms}
    game=f.game_id.to_numpy();df=f.defender.to_numpy();selections={'all':np.ones(len(y),bool),'defenders':df,'late_defenders':df&(f.frame_id>10),'receivers':~df,'week17':f.week.eq(17),'week18':f.week.eq(18)};sc={}
    for name,sl in selections.items():
        stats={}
        for a,b in [('transfer','nfl_only'),('transfer','champion'),('nfl_only','champion')]:
            val=paired_game_bootstrap(err[a][sl],err[b][sl],game[sl],2000,0);delta=pd.Series(err[b][sl]-err[a][sl]).groupby(game[sl]).sum();val['games_won']=int((delta>0).sum());val['games_lost']=int((delta<0).sum());stats[a+'_vs_'+b]=val
        sc[name]=dict(rows=int(np.sum(sl)),rmse_yards={a:pooled_rmse(v[sl]) for a,v in err.items()},pairs=stats)
    sums=pd.DataFrame(err).assign(game_id=game,rows=1).groupby('game_id').sum();sums.to_csv(HERE/'games.csv',float_format='%.17g')
    result=dict(rows=len(y),plays=len(f[KEY[:2]].drop_duplicates()),games=f.game_id.nunique(),scores=sc,confirm=bool(sc['all']['pairs']['transfer_vs_nfl_only']['ci95_low_yards']>0 and sc['all']['pairs']['transfer_vs_champion']['improvement_yards']>0),
                raw_target_sha256=files,max_champion_replay_difference_yards=maxdiff,game_sums_sha256=sha(HERE/'games.csv'),fit_receipt_sha256=sha(HERE/'fits.json'),scoring_script_sha256=sha(Path(__file__)))
    write(HERE/'result.json',result);print(json.dumps(sc['all'],indent=2))


if __name__=='__main__':score()
