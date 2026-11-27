"""Check trainer-side labels against the independent raw-field screen on fixed training games only."""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from training_table import ROOT, tables
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'src')]
import fit_leading_normalization as norm
from train_leading import _load_reference, LeadingPlayDataset, leading_collate
from nfl_proxy_champion import proxy_targets


def check():
    torch.set_num_threads(1)
    truth,_,split_sha = tables(); truth = truth.set_index(['game_id','play_id','nfl_id']).sort_index()
    loc = ROOT/'data/cache/leading_reference'; payload = (loc/'data.pkl').read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    if sha != json.loads((loc/'manifest.json').read_bytes())['cache_sha256']: raise ValueError('Unexpected cache hash')
    cache = pickle.loads(payload); del payload
    table = cache['training'].groupby('week',group_keys=False).head(32).reset_index(drop=True)
    ref,cfg = _load_reference(norm.SOURCE)
    contract = norm.load_contract(ROOT/'research/discovery_20261127_normalization.json', cache_sha256=sha)
    norm.verify_cache_binding(contract,cache)
    d=LeadingPlayDataset(norm.apply_normalization(ref,contract),cfg,table,cache['data'])
    report={n:{'labels':0,'at_risk_frames':0,'max_abs_difference':0.0,'threshold_disagreements':0} for n in ['turn','brake','ball_gap','receiver_gap']}
    directions = set();eligible_plays=set()
    for start in range(0,len(d),32):
        ids=list(range(start,min(start+32,len(d)))); batch=leading_collate([d[i] for i in ids]); outputs={n:proxy_targets(batch,n) for n in report}
        for i,j in enumerate(ids):
            play=table.iloc[j]; c=d.data[play.game_play_id]; directions.update(c['o_df'].play_direction.unique()); hh=int(batch['forecast_horizon'][i]);info=c['i_info_df']
            for slot,row in enumerate(info.itertuples()):
                key=(int(play.game_id),int(play.play_id),int(row.nfl_id));scored=hh>10 and row.player_to_predict and row.player_role=='Defensive Coverage'
                target=truth.loc[key] if scored else None
                if scored: eligible_plays.add(key[:2])
                for n,(y,m) in outputs.items():
                    actual=m[i,slot]; expected=bool(scored and np.isfinite(target[n])); has=bool(actual.any())
                    if has != expected: raise ValueError(f'Eligibility mismatch {n} {key}')
                    if not has: continue
                    r=report[n];r['labels']+=1
                    if n in ('turn','brake'):
                        events=y[i,slot].nonzero().flatten(); value=int(events[0])+1 if len(events) else 0
                        if len(events)>1 or int(actual.sum()) != (value or hh-1): raise ValueError('Risk mask not censored at onset or penultimate frame')
                        r['at_risk_frames']+=int(actual.sum()); r['threshold_disagreements']+=int(value!=target[n])
                    else:
                        diff=abs(float(y[i,slot])-target[n]); r['max_abs_difference']=max(r['max_abs_difference'],diff)
                        if diff>2e-4: raise ValueError(f'Coordinate convention mismatch {n} {key}: {diff}')
    if len(directions)!=2 or min(r['labels'] for r in report.values())<100: raise ValueError('Insufficient coverage')
    return dict(training_split_sha256=split_sha,source_cache_sha256=sha,condition='First 32 retained training plays of each week 1–16, no augmentation, fixed training-only normalization.',plays=len(d),games=int(table.game_id.nunique()),plays_with_long_defenders=len(eligible_plays),directions=sorted(directions),by_target=report)


if __name__=='__main__': print(json.dumps(check(),indent=2,allow_nan=False))
