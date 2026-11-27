"""Independent post-scoring checks of the ridge state, physical errors and paired intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episodes import ARMS,KEYS,ROOT,RUNTIME,ReleaseAdapter,assemble,require,sha


def check(fit_dir,release_dir,evaluation):
    torch.set_num_threads(1)
    result=json.loads((evaluation/'result.json').read_bytes());obs=pd.read_parquet(release_dir/'observations.parquet')
    f=pd.read_parquet(release_dir/'forecasts.parquet');require(sha(release_dir/'forecasts.parquet')==result['guarded_prediction']['forecasts_sha256'],'Wrong forecasts')
    raw=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=KEYS+['x','y'],float_precision='round_trip') for w in (17,18)]).sort_values(KEYS,ignore_index=True)
    require(raw[KEYS].equals(f[KEYS]) and len(raw)==62758,'Wrong raw-key population')
    game=pd.read_csv(evaluation/'games.csv');counts=raw.groupby('game_id').size();np.testing.assert_array_equal(counts,game.rows)
    np.testing.assert_array_equal(counts.index,game.game_id);idx=np.random.default_rng(0).choice(len(game),size=(2000,len(game)));boot={}
    for n,score in result['scores']['all']['rmse_yards'].items():
        sq=(f[[n+'_x',n+'_y']].to_numpy()-raw[['x','y']].to_numpy())**2
        np.testing.assert_allclose(np.sqrt(sq.mean()),score,rtol=1e-15);g=pd.Series(sq.sum(1)).groupby(raw.game_id).sum().to_numpy()
        np.testing.assert_allclose(g,game[n+'_sse'],rtol=1e-15);boot[n]=np.sqrt(g[idx].sum(1)/(2*counts.to_numpy()[idx].sum(1)))
    for k,v in result['paired_game_gains'].items():
        a,b=k.split('_vs_');ci=np.percentile(boot[b]-boot[a],[2.5,97.5]);np.testing.assert_allclose(ci,[v['ci95_low_yards'],v['ci95_high_yards']],rtol=0,atol=1e-15)
    ep=assemble(obs);_,b=ep.batch(np.arange(32));sx,errors,mask,query,group=b;worst=0.
    for arm in ARMS:
        ck=torch.load(fit_dir/(arm+'.pt'),map_location='cpu',weights_only=True);model=ReleaseAdapter(torch.zeros(2,4,2));model.load_state_dict(ck['state_dict'])
        treatment=arm=='observed_support'
        with torch.no_grad():
            corr,z=model(*b,treatment);learned=model.design(sx).reshape(*sx.shape[:-1],2,4).numpy();means=model.role_means.numpy()
            for i in range(len(z)):
                valid=mask[i].numpy();feat=sx[i,valid].numpy();t=feat[:,:,1];role=feat[:,:,0];fixed=np.zeros((*t.shape,2,4))
                fixed[:,:,0,0]=1;fixed[:,:,1,1]=1;fixed[:,:,0,2]=2*role-1;fixed[:,:,1,3]=2*role-1
                A=((fixed+.5*np.tanh(learned[i,valid]))*t[:,:,None,None]).reshape(-1,4)
                y=(errors[i,valid].numpy() if treatment else means[role[:,0].astype(int)]).reshape(-1)
                # Direct augmented least squares; no normal equations or PyTorch solver.
                direct=np.linalg.lstsq(np.vstack([A,np.eye(4)*np.sqrt(.05*len(y))]),np.r_[y,np.zeros(4)],rcond=None)[0]
                worst=max(worst,float(np.max(abs(direct-z[i].numpy()))))
            poisoned=errors.clone();poisoned[1:]+=1000
            changed,_=model(sx,poisoned,mask,query,group,treatment)
            np.testing.assert_array_equal(changed[group==0],corr[group==0]);require(treatment or torch.equal(changed,corr),'Control consumed actual suffix errors')
    require(worst<1e-6,'State differs from independent least squares')
    print(json.dumps(dict(raw_rows=len(f),games=len(game),paired_intervals=len(boot),verified_states=64,
                          max_latent_disagreement=worst,changing_other_plays_responses_has_zero_effect=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--release',type=Path,default=RUNTIME/'release');p.add_argument('--evaluation',type=Path,default=RUNTIME/'evaluation')
    a=p.parse_args();check(a.fit,a.release,a.evaluation)
