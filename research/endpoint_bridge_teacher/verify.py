"""Replay locked forecasts from model states, then score an independent raw-key join."""
import json
import os

import numpy as np
import pandas as pd
import torch

from bridge import EXTRACT, KEY, RAW, load_split, release_inputs, sha
from pilot import HERE, OUT, models


@torch.inference_mode()
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    torch.set_num_threads(2)
    r=json.loads((HERE/'result.json').read_text()); manifest=r['extraction']
    assert sha(EXTRACT/'manifest.json')==r['extraction_manifest_sha256']
    for name,digest in r['source_sha256'].items(): assert sha(HERE.parents[1]/name)==digest,name
    for name,fit in r['fit'].items(): assert sha(OUT/(name+'.pt'))==fit['state_sha256']
    assert sha(OUT/'predictions.parquet')==r['prediction_sha256']
    table=pd.read_parquet(OUT/'predictions.parquet');dev=load_split('dev',manifest)
    assert table[KEY].equals(dev.rows[KEY]) and not {'x','y','oracle_x','oracle_y'}.intersection(table)
    x,u=release_inputs(dev); law,point,teacher=models();mean,chol=law(x)
    points=[mean+sign*np.sqrt(2)*chol[:,:,col] for col in range(2) for sign in (1,-1)]
    base=dev.rows[['pred_x','pred_y']].to_numpy();maxdiff={}
    for name,model,endpoints in [('marginal',teacher,points),('point',point,[mean]),('teacher_mean',teacher,[mean])]:
        for e in endpoints:
            torch.testing.assert_close(model(x,torch.zeros_like(u[:,:1]),e)[:,0],torch.zeros_like(e),rtol=0,atol=0)
            torch.testing.assert_close(model(x,torch.ones_like(u[:,:1]),e)[:,0],e,rtol=0,atol=0)
        # Explicitly average full physical paths here, independent of the
        # production shortcut of averaging conditional shape coefficients.
        dy=torch.stack([model(x,u,e) for e in endpoints]).double().mean(0).numpy()
        xy=base+dy[dev.track,dev.step-1]*dev.axes[dev.track]
        maxdiff[name]=float(np.max(np.abs(table[[name+'_x',name+'_y']].to_numpy()-xy)))
        assert maxdiff[name]<4e-6
    raw=[]
    for w in (17,18):
        p=RAW/f'output_2023_w{w:02d}.csv'; assert sha(p)==manifest['raw_sha256'][p.name]
        raw.append(pd.read_csv(p,usecols=KEY+['x','y']))
    t=table.merge(pd.concat(raw),on=KEY,how='outer',validate='one_to_one',indicator=True)
    assert len(t)==62758 and t._merge.eq('both').all() and t.game_id.nunique()==32
    g=pd.read_csv(HERE/'games.csv').set_index('game_id').sort_index();draws=np.random.default_rng(0).integers(0,32,size=(2000,32));scores={}
    for arm in ['champion','point','teacher_mean','marginal']:
        sq=(t[[arm+'_x',arm+'_y']].to_numpy()-t[['x','y']].to_numpy())**2
        np.testing.assert_allclose(np.sqrt(sq.mean()),r['pooled_rmse_yards'][arm]['all'],atol=1e-14,rtol=0)
        sse=pd.Series(sq.sum(1),index=t.game_id).groupby(level=0).sum();np.testing.assert_allclose(sse,g[arm+'_sse'],rtol=1e-12,atol=1e-12)
        scores[arm]=np.sqrt(sse.to_numpy()[draws].sum(1)/g.coordinates.to_numpy()[draws].sum(1))
    for pair,summary in r['paired_game_bootstrap'].items():
        a,b=pair.split('_vs_');ci=np.percentile(scores[b]-scores[a],[2.5,97.5]);np.testing.assert_allclose(ci,summary['interval95_yards'],rtol=0,atol=1e-13)
    assert r['oracle_interpretation_only']['rows']==int(t.frame_id.lt(t.horizon).sum())
    receipt={'keys_replayed':len(t),'games':len(g),'paired_intervals_recomputed':len(r['paired_game_bootstrap']),
             'strict_interior_rows':r['oracle_interpretation_only']['rows'],'explicit_path_replay_max_abs_yards':maxdiff,
             'release_and_branch_terminal_anchors_exact':True,'verification_sha256':sha(HERE/'verify.py'),'result_sha256':sha(HERE/'result.json')}
    (HERE/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt)


if __name__=='__main__': main()
