"""Verify locked predictions, raw score denominators and fitted cost variation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solver import Decoder, HERE, OUT
from data import EXTRACT, ROOT, build, inputs, sha

KEY=['game_id','play_id','nfl_id','frame_id']


def main():
    torch.set_num_threads(2)
    result=json.loads((HERE/'result.json').read_text())
    for name,digest in result['source_sha256'].items(): assert sha(ROOT/name)==digest,name
    assert sha(OUT/'predictions.parquet')==result['predictions_sha256']
    assert sha(HERE/'games.csv')==result['games_sha256']
    assert sha(OUT/'band.so')==result['band_binary_sha256']
    for arm in ['direct','solver']: assert sha(OUT/f'{arm}.pt')==result['fits'][arm]['weight_sha256']
    manifest=json.loads((EXTRACT/'manifest.json').read_text()); raw=[]
    for w in [17,18]:
        f=ROOT/f'data/raw/train/output_2023_w{w}.csv'
        assert sha(f)==manifest['raw_sha256'][f.name]
        raw.append(pd.read_csv(f,usecols=KEY+['x','y']).assign(raw_week=w))
    joined=pd.concat(raw,ignore_index=True).merge(pd.read_parquet(OUT/'predictions.parquet'),on=KEY,how='outer',validate='one_to_one',indicator=True)
    assert len(joined)==62758 and joined._merge.eq('both').all() and joined.week.equals(joined.raw_week)
    assert len(joined[KEY[:2]].drop_duplicates())==1559 and joined.game_id.nunique()==32
    arms=list(result['scores']['all']['rmse']); e=pd.DataFrame(index=joined.index)
    for arm in arms: e[arm]=(joined[arm+'_x']-joined.x)**2+(joined[arm+'_y']-joined.y)**2
    slices={'all':np.ones(len(e),bool),'week17':joined.week.eq(17),'week18':joined.week.eq(18),
            'receiver':joined.player_role.eq('Targeted Receiver'),'defender':joined.player_role.eq('Defensive Coverage'),'late':joined.frame_id.gt(10)}
    for name,m in slices.items():
        spec=result['scores'][name]; g=e[m].assign(game=joined.game_id[m],rows=1).groupby('game').sum().sort_index()
        assert len(g)==spec['games'] and g.rows.sum()==spec['rows']
        counts=2*g.rows.to_numpy(); draw=np.random.default_rng(0).integers(0,len(g),(2000,len(g)))
        def rms(arm,resample=False):
            sse=g[arm].to_numpy()
            if resample: return np.sqrt(sse[draw].sum(1)/counts[draw].sum(1))
            return np.sqrt(sse.sum()/counts.sum())
        for arm in arms: np.testing.assert_allclose(rms(arm),spec['rmse'][arm],rtol=0,atol=1e-14)
        if name=='all':
            archived=pd.read_csv(HERE/'games.csv').set_index('game_id').sort_index()
            np.testing.assert_allclose(g[arms],archived[arms],rtol=1e-13,atol=1e-11)
        for pair,v in spec['paired'].items():
            a,b=pair.split('_vs_')
            np.testing.assert_allclose(np.quantile(rms(b,True)-rms(a,True),[.025,.975]),[v['ci95_low_yards'],v['ci95_high_yards']],rtol=0,atol=1e-14)
            np.testing.assert_allclose(rms(b)-rms(a),v['improvement_yards'],rtol=0,atol=1e-14)
            assert (g[a]<g[b]).sum()==v['wins']
    champ,enc,obs,rosters=inputs(); release,data,_=build('dev',champ,enc,obs,rosters['validation'],manifest)
    state=torch.load(OUT/'solver.pt',map_location='cpu',weights_only=True); decoder=Decoder(state['inputs'],'solver').eval()
    decoder.load_state_dict(state['state_dict']); cpu_time=[]; cost_names=['early_running','late_running','velocity','acceleration','jerk','terminal']
    with torch.inference_mode():
        values=decoder.net(data.features).tanh(); costs=(2*values[:,12:]).exp()*values.new_tensor([1,1,.5,4,6,2]); assert costs.min()>0 and (costs.std(0)>0).all()
        cost_quantiles={k:np.quantile(costs[:,i],[.05,.5,.95]).tolist() for i,k in enumerate(cost_names)}
        assert (values[:,:12].std(0)>0).all()
    out={'raw_rows':len(joined),'dev_plays':1559,'dev_games':32,'verified_scores':len(arms)*len(slices),'verified_paired_game_intervals':5*len(slices),
         'cost_quantiles_p05_p50_p95':cost_quantiles,'cost_summary_requested_tracks':len(data.features),'learned_goal_offset_coordinate_mean_abs_yards':float((3*values[:,:12]).abs().mean()),
         'verify_sha256':sha(Path(__file__)),'result_sha256':sha(HERE/'result.json')}
    names=[p for directory in [OUT,HERE] for p in directory.rglob('*') if p.is_file() and p!=HERE/'verification.json']
    out['retained_file_bytes_excluding_verification_json']=sum(p.stat().st_size for p in names)
    text=json.dumps(out,indent=2,allow_nan=False)+'\n'; assert len(text.encode())+out['retained_file_bytes_excluding_verification_json']<200000000
    (HERE/'verification.json').write_text(text);print(text)

if __name__=='__main__': main()
