"""Independent check of sealed point forecasts and paired game-level scores from stored files."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/defender_intent'
KEY=['game_id','play_id','nfl_id','frame_id']
CLASSES=['maintain','receiver','runner','ball']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify():
    record=json.loads((HERE/'result.json').read_bytes())
    receipt=json.loads((OUT/'forecast_receipt.json').read_bytes())
    assert sha(HERE/'protocol.md')==record['protocol_sha256']==receipt['protocol_sha256']
    assert sha(OUT/'predictions.parquet')==receipt['prediction_sha256']
    assert sha(OUT/'release_probabilities.parquet')==receipt['probabilities_sha256']
    for arm, hashed in receipt['states'].items():
        assert sha(OUT/(arm+'.pt'))==hashed
    frame=pd.read_parquet(OUT/'predictions.parquet').sort_values(KEY).reset_index(drop=True)
    raw=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{week}.csv',usecols=KEY+['x','y'])
                   for week in [17,18]]).sort_values(KEY).reset_index(drop=True)
    assert frame[KEY].equals(raw[KEY]) and len(raw)==62758 and not frame.duplicated(KEY).any()
    games,inverse=np.unique(raw.game_id,return_inverse=True)
    assert len(games)==32
    draws=np.random.default_rng(0).integers(0,len(games),size=(2000,len(games)))
    coords=2*np.bincount(inverse)
    def gain_by_game(err,ref,count):
        denominator=count[draws].sum(1)
        paired=np.sqrt(ref[draws].sum(1)/denominator)-np.sqrt(err[draws].sum(1)/denominator)
        return np.quantile(paired,[.025,.975])
    sums={}
    archived=pd.read_parquet(ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet').sort_values(KEY)
    assert archived[KEY].reset_index(drop=True).equals(raw[KEY])
    assert np.allclose(frame[['champion_x','champion_y']], archived[['pred_x','pred_y']],rtol=0,atol=2e-4)
    preserve=~((frame.player_role=='Defensive Coverage') & (frame.horizon>=15))
    for arm in ('champion','mean_only','supervised'):
        xy=frame[[arm+'_x',arm+'_y']].to_numpy()
        assert np.array_equal(xy[preserve],frame.loc[preserve,['champion_x','champion_y']])
        sums[arm]=np.bincount(inverse,weights=np.sum((xy-raw[['x','y']].to_numpy())**2,axis=1))
        assert np.isclose(np.sqrt(sums[arm].sum()/coords.sum()),record['marginal_scores']['all'][arm],atol=1e-12,rtol=0)
    for arm,ref in [('supervised','champion'),('supervised','mean_only'),('mean_only','champion')]:
        ci=gain_by_game(sums[arm],sums[ref],coords)
        saved=record['paired_game_intervals']['all'][arm+'_vs_'+ref]
        assert np.allclose(ci,[saved['ci95_low_yards'],saved['ci95_high_yards']],atol=1e-12,rtol=0)
    gates=pd.read_parquet(OUT/'release_probabilities.parquet'); tags=pd.read_parquet(OUT/'diagnostic_tags.parquet')
    assert gates[KEY[:3]].equals(tags[KEY[:3]]) and len(gates)==1038
    assert set(gates.game_id)==set(games)
    q=tags[['hindsight_'+k for k in CLASSES]].to_numpy(); assert np.allclose(q.sum(1),1.)
    labels=q.argmax(1); loss={}
    for arm in ('train_prior','mean_only','supervised'):
        p=gates[[arm+'_'+k for k in CLASSES]].to_numpy(dtype=float); p=p/p.sum(axis=1,keepdims=True)
        loss[arm]=-(q*np.log(np.clip(p,1e-15,1))).sum(axis=1)
        assert np.isclose(loss[arm].mean(),record['gate_calibration'][arm]['soft_cross_entropy'])
        assert np.isclose((p.argmax(1)==labels).mean(),record['gate_calibration'][arm]['top1_accuracy'])
    gid=np.searchsorted(games,gates.game_id); n=np.bincount(gid); benefit=loss['train_prior']-loss['supervised']
    grouped=np.bincount(gid,weights=benefit); gain=grouped[draws].sum(1)/n[draws].sum(1)
    evidence=dict(legal_keys_verified=len(raw),games=len(games),unchanged_rows=int(preserve.sum()),
                  gate_tracks_verified=len(q),soft_log_loss_reduction_vs_train_prior=float(benefit.mean()),
                  paired_game_95pct_interval=np.quantile(gain,[.025,.975]).tolist(),resamples=2000,seed=0,
                  forecast_receipt_sha256=sha(OUT/'forecast_receipt.json'),results_sha256=sha(HERE/'result.json'),
                  owned_bytes_excluding_verification=sum(p.stat().st_size for d in (OUT,HERE) for p in d.rglob('*')
                                                          if p.is_file() and p!=HERE/'verification.json'))
    assert evidence['owned_bytes_excluding_verification']+4096<120_000_000
    (HERE/'verification.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n');print(json.dumps(evidence))


if __name__=='__main__':verify()
