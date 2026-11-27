"""Descriptive error decomposition across the three already scored training seeds."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.seed_objective_ensemble import evaluate as study

S = study.seed

def decomposition(errors):
    """Per-row MSE of the measured mean, its seed variation and the cross-product estimate."""
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 3 or errors.shape[0]<2 or errors.shape[1]==0 or errors.shape[2]!=2 or not np.isfinite(errors).all():
        raise ValueError('Need >=2 seed residuals on the same physical rows and both axes')
    n = len(errors); mean = errors.mean(0); observed = np.square(mean).mean(1)
    seed_variance=np.var(errors,axis=0,ddof=1).mean(1)
    cross=np.mean([(errors[i]*errors[j]).mean(1) for i,j in combinations(range(n),2)],axis=0)
    if not np.allclose(cross,observed-seed_variance/n,rtol=1e-12,atol=1e-13):raise ArithmeticError('Decomposition mismatch')
    return observed,seed_variance,cross


def run(dest):
    expected='73ea4a7af7396efd5301beb78db74e537a2a0dc6a1b1df23247c64760541ce22'; path=ROOT/'research/energy_seed_mean/fixed_final/result.json';S.check(S.sha(path)==expected,'Wrong upstream ensemble');rec=S.read(path);meta,g,_=study.source_pair();members=[]
    for n,pin in enumerate(rec['seal']['member_evaluations']):
        m,v,_,_=S.member(n,pin);S.check(m.equals(meta),'Wrong seed cohort');members.append(v[0])
    truth,hashes=S.read_truth(json.loads(S.checked_bytes(S.SNAPSHOT,S.SNAPSHOT_HASH)));S.check(hashes==rec['raw_hashes'] and truth[S.KEYS].equals(meta[S.KEYS]) and len(truth)==62758,'Mismatched raw rows')
    e=np.stack(members)-truth[['x','y']].to_numpy();ge=g-truth[['x','y']].to_numpy();families={'role_only':e,'three_quarters_role_one_quarter_fixed_gaussian':.75*e+.25*ge};games=truth.game_id.to_numpy();out={};tables=[]
    for name,err in families.items():
        o,v,c=decomposition(err);data=pd.DataFrame(dict(game_id=games,count=1,observed=o,seed_variance=v,cross=c)).groupby('game_id').sum();tables.append(data.reset_index().assign(family=name));mse=float(o.mean());limit=float(c.mean());var=float(v.mean());S.check(limit>0 and var>=0,'Cannot express aggregate estimate in RMSE units')
        # Resample whole games only; this deliberately does NOT estimate uncertainty over fit seeds.
        draw=np.random.default_rng(0).integers(len(data),size=(2000,len(data)));den=data['count'].to_numpy()[draw].sum(1);cross_sample=data['cross'].to_numpy()[draw].sum(1)/den;S.check((cross_sample>=0).all(),'Negative aggregate cross-risk; report MSE rather than clipping')
        pair_est={f'{i},{j}':float((err[i]*err[j]).mean()) for i,j in combinations(range(3),2)}
        prior=(rec['scores']['all']['rmse']['player_energy'] if name=='role_only' else S.read(ROOT/'research/seed_objective_ensemble/raw_release.json')['scores']['four_role']['archive']);S.check(abs(mse**.5-prior)<1e-12,'Observed ensemble score changed')
        out[name]=dict(observed_rmse=mse**.5,observed_mse=mse,unbiased_per_coordinate_seed_variance=var,estimated_large_seed_limit_mse=limit,estimated_large_seed_limit_rmse=limit**.5,paired_seed_cross_mse=pair_est,conditional_game_interval_large_seed_rmse=np.quantile(np.sqrt(cross_sample),[.025,.975]).tolist(),mse_needed_at_observed= mse-.45**2,estimated_mse_reducible_from_three=var/3,estimated_fraction_of_required_reduction=(var/3)/(mse-.45**2),projected_root_expected_mse={str(k):(limit+var/k)**.5 for k in (1,3,6,12,100)})
    dest.mkdir(parents=True,exist_ok=False);gp=dest/'games.csv';pd.concat(tables).to_csv(gp,index=False,float_format='%.17g');S.dump(dest/'result.json',dict(source_sha=S.sha(Path(__file__)),energy_result=expected,rows=62758,plays=1559,games=32,raw=hashes,estimators=out,game_sums=S.sha(gp),diagnostic_only=True));print(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);run(p.parse_args().out)
