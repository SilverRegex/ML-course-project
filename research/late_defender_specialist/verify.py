"""Recheck the saved point forecasts, fallbacks, game intervals and required SSE reduction."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/late_defender_specialist'
KEY=['game_id','play_id','nfl_id','frame_id']


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    assert len(os.sched_getaffinity(0))<=4 and os.getenv('CUDA_VISIBLE_DEVICES')==''
    r=json.loads((HERE/'result.json').read_bytes());fit=json.loads((HERE/'fit.json').read_bytes());inputs=json.loads((HERE/'inputs.json').read_bytes())
    assert sha(HERE/'protocol.md')==r['protocol_sha256']==fit['protocol_sha256']==inputs['protocol_sha256']
    assert sha(HERE/'fit.json')==r['seal']['fit_sha256'] and sha(HERE/'inputs.json')==r['inputs_sha256']
    for a,v in fit['fits'].items():
        assert sha(OUT/(a+'.pt'))==v['ema_sha256'] and v['updates']==1960 and v['parameters']==14456
    for name in ('training','validation'):
        assert sha(OUT/(name+'.npz'))==inputs[name]['sha256']
    s,m=fit['fits']['specialist'],fit['fits']['matched']
    assert s['order_sha256']==m['order_sha256'] and s['initial_sha256']==m['initial_sha256']
    for a,b in zip(s['epochs'],m['epochs'],strict=True):
        assert a['frames']==b['frames']==93563 and a['selected_tracks']==b['selected_tracks']==15229
    pred=OUT/'predictions.parquet';assert sha(pred)==r['seal']['predictions_sha256'];f=pd.read_parquet(pred)
    raw=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=KEY+['x','y'],float_precision='round_trip') for w in (17,18)]).sort_values(KEY,ignore_index=True)
    assert len(f)==62758 and f[KEY].equals(raw[KEY]) and not raw.duplicated(KEY).any();y=raw[['x','y']].to_numpy()
    archive=ROOT/'runtime/role_corridor_energy/release/means.parquet';assert sha(archive)=='30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b'
    expected=pd.read_parquet(archive,columns=KEY+['player_role','week','player_energy_x','player_energy_y']).sort_values(KEY,ignore_index=True)
    native=f[['energy_x','energy_y']].to_numpy();assert expected[KEY].equals(raw[KEY]) and np.array_equal(native.view('uint64'),expected[['player_energy_x','player_energy_y']].to_numpy().view('uint64'))
    defender=expected.player_role.eq('Defensive Coverage').to_numpy();assert np.array_equal(defender,f.defender)
    late=defender & (raw.frame_id.to_numpy()>10)
    subsets=dict(all=np.ones(len(f),bool),late_defenders=late,outside_specialist=~late,early_defenders=defender&~late,receivers=~defender,week17=expected.week==17,week18=expected.week==18)
    eps=0.;comparisons=0; raw_sse={}
    for group,sel in subsets.items():
        games,ix=np.unique(raw.game_id[sel],return_inverse=True);draw=np.random.default_rng(0).integers(0,len(games),(2000,len(games)));n=2*np.bincount(ix);boot={};raw_sse[group]={}
        for arm,score in r['scores'][group]['rmse_yards'].items():
            xy=f[[arm+'_x',arm+'_y']].to_numpy()
            if arm in ('specialist','matched','shared_graft'):
                assert np.array_equal(xy[~late].view('uint64'),native[~late].view('uint64'))
            sq=(xy[sel]-y[sel])**2;sse=np.bincount(ix,weights=sq.sum(1));raw_sse[group][arm]=sq.sum()
            eps=max(eps,abs(math_score(sq)-score));boot[arm]=np.sqrt(sse[draw].sum(1)/n[draw].sum(1))
        for pair,reported in r['scores'][group]['paired'].items():
            a,b=pair.split('_over_');ci=np.quantile(boot[b]-boot[a],[.025,.975]);np.testing.assert_allclose(ci,[reported['ci95_low_yards'],reported['ci95_high_yards']],atol=1e-12,rtol=0);comparisons+=1
    native_sse=raw_sse['all']['energy'];late_sse=raw_sse['late_defenders']['energy'];outside=raw_sse['outside_specialist']['energy'];need=native_sse-2*len(f)*.45**2
    achieved=late_sse-raw_sse['late_defenders']['specialist'];budget=r['error_budget']
    assert eps<1e-12 and abs(need-budget['required_late_sse_reduction_yards2'])<1e-9 and abs(achieved/need-budget['fraction_required_budget_closed'])<1e-12
    assert abs(np.sqrt((2*len(f)*.45**2-outside)/(2*late.sum()))-budget['required_late_rmse'])<1e-12
    p=HERE/'verification.json';owned=sum(x.stat().st_size for root in (OUT,HERE) for x in root.rglob('*') if x.is_file() and x!=p)
    assert owned+4096<85_000_000
    summary=dict(raw_rows=len(f),games=raw.game_id.nunique(),late_rows=int(late.sum()),bitwise_fallback_rows=int((~late).sum()),
                 verified_scores=35,verified_intervals=comparisons,max_abs_rmse_difference_yards=eps,independently_computed_budget_fraction=achieved/need,
                 owned_bytes_excluding_verification=owned,result_sha256=sha(HERE/'result.json'))
    p.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary))


def math_score(squared):
    return float(np.sqrt(squared.mean()))


if __name__=='__main__':main()
