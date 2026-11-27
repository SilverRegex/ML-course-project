"""Read labels only after verification of the two release-time forecast artifacts."""
import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from episodes import ARMS,COLS,HERE,KEYS,PROTOCOL,ROOT,RUNTIME,SOURCE,SUPPORT_COLS,manifest,require,sha,write_json
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import normalize_keys,paired_game_bootstrap,pooled_rmse,squared_errors
from diagnostics_routing import SNAPSHOT,SNAPSHOT_HASH,checked_bytes,read_truth


def score(fit_dir,release_dir,output):
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only');m=manifest()
    fit=json.loads((fit_dir/'fit.json').read_bytes());receipt=json.loads((release_dir/'prediction_receipt.json').read_bytes())
    require(fit['protocol_sha256']==receipt['protocol_sha256']==PROTOCOL and len(receipt['forbidden_reads_probed'])==6,'Wrong sealed receipt')
    for p,checksum in [('forecasts.parquet',receipt['forecasts_sha256']),('observations.parquet',receipt['observations_sha256'])]:
        require(sha(release_dir/p)==checksum,'Sealed output checksum mismatch')
    forecast=normalize_keys(pd.read_parquet(release_dir/'forecasts.parquet'),'sealed prediction')
    rebuilt=normalize_keys(pd.read_parquet(release_dir/'observations.parquet',columns=COLS),'raw observations')
    path=SOURCE/'dev_features.parquet';require(sha(path)==m['artifacts'][path.name],'Independent origin extraction changed')
    old=normalize_keys(pd.read_parquet(path,columns=COLS),'independent origin extraction')
    meta=KEYS+['week','player_role','play_direction','horizon','eligible']
    require(old[meta].equals(rebuilt[meta]) and forecast[KEYS].equals(rebuilt[KEYS]),'Observation key disagreement')
    deltas={}
    for name,cols in [('release',['release_x','release_y']),('direct',['pred_x','pred_y']),('earlier',['earlier_x','earlier_y']),('suffix_support',SUPPORT_COLS)]:
        deltas[name]=float(np.abs(rebuilt[cols].to_numpy()-old[cols].to_numpy()).max())
        require(deltas[name]<2e-4,f'Independent {name} disagrees: {deltas[name]}')
    truth,raw_hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    require(forecast[KEYS+['week','player_role','play_direction']].equals(truth[KEYS+['week','player_role','play_direction']]),'Raw development request mismatch')
    actual=truth[['x','y']].to_numpy()
    names=('champion',)+ARMS+('same_weights_mean',)
    errors={a:squared_errors(forecast[[a+'_x',a+'_y']].to_numpy()-actual) for a in names}
    require(abs(pooled_rmse(errors['champion'])-m['direct_replay']['rmse_yards'])<2e-6,'Native RMSE sanity check failed')
    late=truth.frame_id.gt(10).to_numpy();d=truth.player_role.eq('Defensive Coverage').to_numpy()
    masks=dict(all=np.ones(len(d),bool),defenders=d,receivers=~d,first_second=~late,after_one_second=late,
               defenders_first_second=d&~late,defenders_after_one_second=d&late,receivers_first_second=~d&~late,receivers_after_one_second=~d&late)
    scores={k:dict(rows=int(v.sum()),rmse_yards={a:pooled_rmse(e[v]) for a,e in errors.items()}) for k,v in masks.items()}
    g=pd.DataFrame({'game_id':truth.game_id,'rows':1,**errors}).groupby('game_id').sum();pairs={}
    for cand,ref in ((ARMS[1],ARMS[0]),(ARMS[1],'champion'),(ARMS[0],'champion'),(ARMS[1],'same_weights_mean')):
        iv=paired_game_bootstrap(errors[cand],errors[ref],truth.game_id,resamples=2000,seed=0);diff=g[ref]-g[cand]
        pairs[cand+'_vs_'+ref]=dict(iv,wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()))
    output.mkdir(parents=True,exist_ok=False);g.rename(columns={n:n+'_sse' for n in names}).to_csv(output/'games.csv',float_format='%.17g')
    result=dict(protocol_sha256=PROTOCOL,training=fit,guarded_prediction=receipt,scores=scores,paired_game_gains=pairs,target_yards=.45,
                raw_sha256=raw_hashes,independent_input_max_abs_deltas_yards=deltas,game_totals_sha256=sha(output/'games.csv'),
                source_champion_sha256=m['checkpoint_sha256'],source_normalization_sha256=m['normalization_sha256'],scoring_script_sha256=sha(Path(__file__)),
                software={k:version(k) for k in ('torch','numpy','pandas','pyarrow')},python=sys.version.split()[0])
    write_json(output/'result.json',result);print(json.dumps(dict(scores=scores['all'],paired=pairs,parity=deltas)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--release',type=Path,default=RUNTIME/'release');p.add_argument('--output',type=Path,default=RUNTIME/'evaluation')
    a=p.parse_args();score(a.fit,a.release,a.output)
