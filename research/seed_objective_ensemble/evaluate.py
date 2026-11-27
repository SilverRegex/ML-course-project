"""Read the two completed three-seed confirmations, mix means, seal and raw-score."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.energy_seed_mean import evaluate as seed
from research.seed_ensemble import score as plain

PROTO = 'ed5fd0cde7798859aff12494377b7edc24a1b38255322c21906ceebd67dccdce'
PRIOR = '7827fa2cf5f07e79f98e6c18f2398ed0ff084f1ec6d79ed9617cf29bba570a7a'
SEED_CODE = '701395bcb5d0d6b21ee6a04d0fef56385b822c9f1561fbde9a93fd70dff71204'
OUT = ROOT/'runtime/seed_objective_ensemble'
sha, check, read, dump = seed.sha, seed.check, seed.read, seed.dump


def source_pair():
    result = ROOT/'research/objective_transport/fixed_final/result.json'
    table = ROOT/'runtime/objective_transport/forecasts.parquet'
    check(sha(result) == PRIOR and sha(table) == read(result)['seal']['sealed_sha256'], 'Changed seed-zero pair')
    p = pd.read_parquet(table).sort_values(seed.KEYS, ignore_index=True)
    m, v, _, _ = seed.member(0, seed.expected_fixture())
    check(m[seed.KEYS].equals(p[seed.KEYS]) and np.array_equal(v[0], seed.xy(p,'integrated')), 'Seed-zero energy identity')
    g = seed.xy(p, 'gaussian'); incumbent = seed.xy(p, 'direct_mean')
    check(np.array_equal((v[0]+g)/2, incumbent), 'Seed-zero blend identity')
    return m, g, incumbent


def four_mean(members, gaussian):
    members = np.asarray(members, dtype=np.float64); gaussian = np.asarray(gaussian, dtype=np.float64)
    check(members.shape == (3, *gaussian.shape) and gaussian.ndim==2 and gaussian.shape[1]==2 and len(gaussian)>0 and np.isfinite(members).all() and np.isfinite(gaussian).all(), 'Incomplete four-member roster')
    all_four=np.concatenate([members,gaussian[None]],axis=0); point=all_four.mean(0)
    return point, float(np.mean((all_four-point)**2))


def evaluate(dest):
    meta,g,inc=source_pair(); path=seed.OUT/'final'; comp=plain.OUT/'final'
    for folder in (path,comp):
        status=read(folder.parent/'status.json');check(status['stage']=='complete' and status['result_sha256']==sha(folder/'result.json'),'Incomplete upstream result')
    es=read(path/'result.json');cs=read(comp/'result.json'); seal=read(path/'sealed.json'); seal_c=read(comp/'seal.json')
    check(es['seal']==seal and seal['protocol_sha256']==seed.PROTO and seal['script_sha256']==SEED_CODE and seal['physical_forecast_sha256']==sha(path/'forecasts.parquet') and seal['matched_ensemble_result_sha256']==sha(comp/'result.json'), 'Unbound energy ensemble')
    check(cs['seal']==seal_c and seal_c['protocol_sha256']==plain.PROTOCOL and seal_c['script_sha256']==sha(Path(plain.__file__)) and seal_c['forecast_sha256']==sha(comp/'forecasts.parquet'), 'Unbound champion ensemble')
    e=[]; h=[]; names=[]
    for n in range(3):
        m, v, er, _ = seed.member(n,seal['member_evaluations'][n]); cr,cm,cv=plain.member(n,seal_c['member_result_sha256'][n]);check(m.equals(meta) and cm.equals(meta) and er['inputs']['corridor_result_sha256']==seal_c['member_result_sha256'][n],'Seed pairing mismatch')
        e.append(v[0]); h.append(cv[plain.ARMS.index('original_champion')]); names.append((er['inputs']['role_sha256'],cr['inputs']['champion_huber']['checkpoint_sha256']))
    check(all(len(set(s))==3 for s in zip(*names)) and np.array_equal(np.mean(e,axis=0),seed.xy(pd.read_parquet(path/'forecasts.parquet'),'player_energy')) and np.array_equal(np.mean(h,axis=0),seed.xy(pd.read_parquet(comp/'forecasts.parquet'),'original_champion')), 'Three-member means mismatch')
    point,spread=four_mean(e,g); control,control_spread=four_mean(h,g)
    table=meta.copy(); pts={'four_role':point,'four_plain':control,'three_role':np.mean(e,axis=0),'seed_zero_pair':inc}
    for arm,v in pts.items():table[[arm+'_x',arm+'_y']]=v
    p=dest/'points.parquet';table.to_parquet(p,index=False);dump(dest/'seal.json',dict(protocol=PROTO,source=sha(Path(__file__)),forecasts=sha(p),upstream=[sha(path/'result.json'),sha(comp/'result.json'),PRIOR],role_and_huber_hashes=names))
    truth, raw=seed.read_truth(json.loads(seed.checked_bytes(seed.SNAPSHOT,seed.SNAPSHOT_HASH)));check(meta[seed.KEYS+['week','player_role']].equals(truth[seed.KEYS+['week','player_role']]) and len(truth)==62758 and raw==es['raw_hashes'],'Raw request identity differs');y=truth[['x','y']].to_numpy()
    sq={k:seed.squared_errors(v-y) for k,v in pts.items()}; stats={}; tables=[]
    for arm,coll,div,ref in [('four_role',e,spread,es['individual_rmse']['player_energy']),('four_plain',h,control_spread,[v['all'] for v in cs['individual_scores']['original_champion']])]:
        individual=np.sqrt(np.mean((np.stack([*coll,g])-y)**2,axis=(1,2)));check(np.max(abs(individual-np.r_[ref,read(ROOT/'research/objective_transport/fixed_final/result.json')['scores']['all']['yards']['gaussian']]))<1e-12,'Member RMSE differs');check(abs(np.mean(individual**2)-np.mean(sq[arm])/2-div)<1e-12,'Incorrect diversity identity')
    for scope,mask in {'all':np.ones(len(y),bool),'week17':meta.week==17,'week18':meta.week==18,'late_defenders':(meta.frame_id>10)&(meta.player_role=='Defensive Coverage')}.items():
        ids=meta.game_id[mask].to_numpy();per=pd.DataFrame(dict(game_id=ids,rows=1,**{k:v[mask] for k,v in sq.items()})).groupby('game_id').sum(); tables.append(per.reset_index().assign(scope=scope));stats[scope]=dict(rows=int(mask.sum()),rmse={k:seed.pooled_rmse(v[mask]) for k,v in sq.items()},gains={k:dict(**seed.paired_game_bootstrap(sq['four_role'][mask],sq[k][mask],ids,2000,0),games_won=int((per.four_role<per[k]).sum())) for k in pts if k!='four_role'})
    pd.concat(tables).to_csv(dest/'games.csv',index=False,float_format='%.17g');dump(dest/'result.json',dict(scores=stats,seal=read(dest/'seal.json'),raw=raw,game_totals=sha(dest/'games.csv'),diversity=dict(role=spread,plain=control_spread),meets_target=stats['all']['rmse']['four_role']<=.450000))


def watch():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'consumer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def status(stage,**extra):
            tmp=OUT/'status.writing';tmp.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra),indent=2)+'\n');tmp.replace(OUT/'status.json')
        check(not (OUT/'final').exists(),'Already published');code=sha(Path(__file__))
        try:
            while True:
                check(code==sha(Path(__file__)) and sha(HERE/'protocol.md')==PROTO,'Watcher changed')
                up=read(seed.OUT/'status.json');comp=read(plain.OUT/'status.json');check(up['stage']!='failed' and comp['stage']!='failed','Upstream reports failure')
                if up['stage']==comp['stage']=='complete':break
                age=int(time.time()-(seed.OUT/'status.json').stat().st_mtime);status('waiting',three_seed_stage=up['stage'],upstream_age_s=age,attention_required=age>900);time.sleep(60)
            status('scoring')
            with tempfile.TemporaryDirectory(dir=OUT) as d:
                dest=Path(d)/'final';dest.mkdir();evaluate(dest);dest.rename(OUT/'final')
            status('complete',result_sha256=sha(OUT/'final/result.json'))
        except Exception as exc:
            status('failed',error=repr(exc));raise


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('action',choices=['check','watch']); a=arg.parse_args()
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTO and sha(Path(seed.__file__))==SEED_CODE,'Protocol/backend identity mismatch')
    if a.action=='watch':watch()
    else:
        m,g,i=source_pair(); r,cm,cv=plain.member(0,plain.FIXTURE);check(cm.equals(m) and 'champion_huber' in r['inputs'],'Missing original Huber reference'); print(len(m),'seed-zero keys; pair, role and matched Huber verified')
