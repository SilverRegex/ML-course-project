"""Score sealed original-field means and independently repool the published game totals."""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from research.energy_seed_mean import evaluate as metrics
from research.trajectory_verification import verify as auditor
from research.late_defender_descent.study import PROTO,pins,KEY,read,sha,check,dump


def sources(run):
    d=run/'predictions';seal=read(d/'seal.json');fit=read(run/'fit.json');check(seal['landlock']>0 and seal['protocol']==PROTO and fit['code']==pins() and sha(run/'fit.json')==seal['fit'] and sha(d/'points.parquet')==seal['points'],'Seal mismatch')
    for n,r in fit['arms'].items():check(sha(run/f'{n}.pt')==r['file_sha256'] and r['updates']==588,'Wrong trained decoder')
    fp=ROOT/'runtime/objective_transport/forecasts.parquet';check(sha(fp)=='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60','Wrong integrated and Gaussian members');old=pd.read_parquet(fp);f=pd.read_parquet(d/'points.parquet');check(f[KEY+['week']].equals(old[KEY+['week']]),'Reference roster differs');parity=float(np.max(abs(metrics.xy(f,'original')-metrics.xy(old,'gaussian'))));check(parity<=.0002,'Native coordinates mismatch');integ=metrics.xy(old,'integrated')
    for n in ('original','protected','ordinary'):f[['pair_'+n+'_x','pair_'+n+'_y']]=.5*(metrics.xy(f,n)+integ)
    return f,seal,parity


def score(run):
    out=run/'fixed_final'; f,seal,parity=sources(run);truth,raw=metrics.read_truth(json.loads(metrics.checked_bytes(metrics.SNAPSHOT,metrics.SNAPSHOT_HASH)));check(f[KEY+['week']].equals(truth[KEY+['week']]) and len(f)==62758 and f.game_id.nunique()==32 and f[KEY[:2]].drop_duplicates().shape[0]==1559,'Invalid evaluation cohort');y=truth[['x','y']].to_numpy();names=('original','protected','ordinary','pair_original','pair_protected','pair_ordinary');errors={n:np.square(metrics.xy(f,n)-y).sum(1) for n in names};results={};tables=[]
    for scope,valid in dict(all=np.ones(len(y),bool),week17=f.week.eq(17),week18=f.week.eq(18),late_defenders=truth.player_role.eq('Defensive Coverage')&f.frame_id.gt(10)).items():
        g=f.game_id[valid];ss=pd.DataFrame(dict(game_id=g.to_numpy(),rows=1,**{n:e[valid] for n,e in errors.items()})).groupby('game_id').sum();tables.append(ss.reset_index().assign(scope=scope)); pairs={}
        for prefix in ('','pair_'):
            for baseline in ('ordinary','original'):
                a=prefix+'protected';b=prefix+baseline;pairs[a+'_vs_'+b]=dict(**metrics.paired_game_bootstrap(errors[a][valid],errors[b][valid],g,2000,0),wins=int((ss[a]<ss[b]).sum()))
        results[scope]=dict(rows=int(valid.sum()),rmse={n:metrics.pooled_rmse(err[valid]) for n,err in errors.items()},pairs=pairs)
    check(abs(results['all']['rmse']['pair_original']-.4706903013433474)<=.000002,'Wrong native score');out.mkdir(exist_ok=False);pd.concat(tables).to_csv(out/'games.csv',index=False,float_format='%.17g');dump(out/'result.json',dict(scores=results,fit=read(run/'fit.json'),seal=seal,raw=raw,max_gaussian_coordinate_difference=parity,game_totals=sha(out/'games.csv'),target_met=results['all']['rmse']['pair_protected']<=.45));print(json.dumps(results['all'],indent=2))


def verify(run):
    from unittest.mock import patch
    def inputs(_):
        f,_,_=sources(run);dest=run/'fixed_final';r=read(dest/'result.json');check(sha(dest/'games.csv')==r['game_totals'],'Changed score table');return f,r['scores'],pd.read_csv(dest/'games.csv'),sha(dest/'result.json')
    with patch.object(auditor,'predictions',inputs):dump(run/'fixed_final/verification.json',auditor.verify('late_defender_descent'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['score','verify']);p.add_argument('run',type=Path);a=p.parse_args();{'score':score,'verify':verify}[a.stage](a.run)
