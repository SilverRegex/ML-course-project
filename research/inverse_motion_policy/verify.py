"""Rescore sealed forecasts and action diagnostics, independent of the training code."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'runtime/inverse_motion_policy'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    r=json.loads((HERE/'result.json').read_bytes());receipt=json.loads((OUT/'forecast_receipt.json').read_bytes())
    assert r['frozen_receipt']==receipt and receipt['protocol_sha256']==digest(HERE/'protocol.md')
    names={'policy_sha256':'policies.pt','prediction_sha256':'predictions.parquet','probabilities_sha256':'release_policy_probabilities.parquet'}
    for k,name in names.items():assert digest(OUT/name)==receipt[k]
    for k,h in receipt['gate_sha256'].items():assert digest(OUT/(k+'.pt'))==h
    keys=['game_id','play_id','nfl_id','frame_id']; pred=pd.read_parquet(OUT/'predictions.parquet').sort_values(keys,ignore_index=True)
    truth=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{k}.csv',usecols=keys+['x','y']) for k in (17,18)]).sort_values(keys,ignore_index=True)
    assert len(pred)==62758 and pred[keys].equals(truth[keys]) and not pred.duplicated(keys).any()
    groups,gi=np.unique(pred.game_id,return_inverse=True);draw=np.random.default_rng(0).integers(0,len(groups),size=(2000,len(groups)))
    counts=np.bincount(gi); den=2*counts[draw].sum(1); summed={}; fixed=(pred.horizon<15)|(pred.player_role!='Defensive Coverage'); y=truth[['x','y']].to_numpy()
    for label,score in r['pooled_rmse']['all'].items():
        xy=pred[[label+'_x',label+'_y']].to_numpy();assert np.array_equal(xy[fixed],pred.loc[fixed,['champion_x','champion_y']]);err=(xy-y)**2
        assert np.isclose(np.sqrt(err.mean()),score,atol=1e-12,rtol=0);summed[label]=np.bincount(gi,weights=err.sum(1))
    for a,b in [('filtered','champion'),('release_only','champion'),('filtered','release_only'),('filtered','filtered_evidence_off')]:
        diff=np.sqrt(summed[b][draw].sum(1)/den)-np.sqrt(summed[a][draw].sum(1)/den);ref=r['paired']['all'][a+'_over_'+b]
        assert np.allclose(np.quantile(diff,[.025,.975]),[ref['ci95_low_yards'],ref['ci95_high_yards']],atol=1e-12,rtol=0)
    act=pd.read_parquet(OUT/'last_observed_actions.parquet');aid=np.searchsorted(groups,act.game_id);n=np.bincount(aid)
    gains=(act.uniform_nll-act.filtered_nll).to_numpy(float);ci=np.quantile(np.bincount(aid,weights=gains)[draw].sum(1)/n[draw].sum(1),[.025,.975]);assert np.allclose(ci,r['observable']['dev']['last_log_score_gain_ci95'],atol=2e-7,rtol=0)
    sigma=r['policy_fit']['gains_and_noise'][-1]
    info=dict(rows=len(pred),games=len(groups),unchanged_player_frames=int(fixed.sum()),held_last_actions=len(act),
              action_mean_separation_over_sigma={k:v/sigma for k,v in r['observable']['dev']['action_separation_mean_yards_per_second2'].items()},
              replayed_last_action_gain_ci95=ci.tolist(),result_sha256=digest(HERE/'result.json'),forecast_receipt_sha256=digest(OUT/'forecast_receipt.json'))
    (HERE/'verification.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n');print(json.dumps(info))

if __name__=='__main__':main()
