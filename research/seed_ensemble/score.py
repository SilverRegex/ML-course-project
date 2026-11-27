"""Read immutable per-seed receipts, average original-yard coordinates, seal, then score."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/seed_ensemble'
UP = ROOT/'runtime/role_corridor_confirmation'
sys.path.insert(0, str(ROOT/'research/role_corridor_confirmation'))
from identity import artifacts, load, require, sha

KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']
META = KEY + ['week', 'horizon', 'player_role']
ARMS = ('moving', 'static', 'role', 'shared', 'original_moving', 'original_champion')
PAIRS = (('moving','original_champion'), ('moving','original_moving'), ('role','shared'),
         ('moving','role'), ('moving','static'), ('moving','moving_seed0'))
PROTOCOL = '26656b083359e5e318cb6739e4d804c496777ce12363175cd69122af70578dfb'
FIXTURE = '91f8ea0dc5ae1ecf20ea584f08f0240ee3a804fc98fdb57287d6edafc56fa8da'
CALLBACK = '511744dfa26fc07021adb3ec44a8d7093a3ec0d989cf2b70d82a31a447d0b11c'
IDENTITY = 'fab2cbf981a66e8889a8a0f48eb704a09de0b9483e41865fc6dd7c68c2e22e7b'


def member(seed, expected):
    folder = UP/f'seed_{seed}'; report = folder/'result.json'; p = folder/'forecasts.parquet'
    require(sha(report)==expected, f'Wrong callback result, seed {seed}')
    r=load(report); inputs=UP/'inputs'/f'seed_{seed}'; src=artifacts(seed,inputs)
    require(type(r['seed']) is int and r['seed']==seed and r['callback_sha256']==CALLBACK and r['raw_keys']==62758 and r['games']==32,
            'Wrong seed/coverage or callback')
    require((sha(inputs/'ready.json') if seed else None)==r['producer_ready_sha256'], 'Ready receipt binding')
    for name, files in src.items():
        require(r['inputs'][name]=={k:v for k,v in files.items() if k.endswith('sha256')}, 'Backbone receipt binding')
    require(sha(p)==r['artifact_hashes']['forecasts.parquet'], 'Changed coordinates')
    f=pd.read_parquet(p, columns=META+[a+'_'+c for a in ARMS for c in ('x','y')]).sort_values(KEY).reset_index(drop=True)
    require(len(f)==62758 and not f.duplicated(KEY).any() and f.game_id.nunique()==32 and
            len(f[KEY[:2]].drop_duplicates())==1559 and set(f.week)=={17,18}, 'Wrong cohort')
    xy=np.stack([f[[a+'_x',a+'_y']].to_numpy() for a in ARMS])
    require(np.isfinite(xy).all(), 'Nonfinite input')
    return r, f[META], xy


def statistics(meta, coords, truth):
    # coords: seed, arm, requested row, original x/y
    avg=coords.mean(axis=0); per=((coords-truth)**2).mean(-1); e=((avg-truth)**2).mean(-1)
    div=((coords-avg[None])**2).mean(axis=(0,2,3)); np.testing.assert_allclose(div,per.mean(axis=(0,2))-e.mean(1),rtol=0,atol=1e-12)
    subsets={'all':np.ones(len(meta),bool),'week17':meta.week==17,'week18':meta.week==18,
             'late_defender':(meta.frame_id>10)&(meta.player_role=='Defensive Coverage')}
    scores={}; members={}
    for i,a in enumerate(ARMS):
        scores[a]={k:float(np.sqrt(e[i,m].mean())) for k,m in subsets.items()}
        members[a]=[{k:float(np.sqrt(per[s,i,m].mean())) for k,m in subsets.items()} for s in range(len(coords))]
    g=pd.DataFrame({'game_id':meta.game_id,'rows':1,**dict(zip(ARMS,e,strict=True)), 'moving_seed0':per[0,0]}).groupby('game_id').sum()
    draws=np.random.default_rng(0).integers(0,len(g),size=(2000,len(g))); den=g.rows.to_numpy()[draws].sum(1)
    def draw(k):return np.sqrt(g[k].to_numpy()[draws].sum(1)/den)
    pairs={}
    for a,b in PAIRS:
        delta=np.sqrt(g[b].sum()/len(meta))-np.sqrt(g[a].sum()/len(meta)); ci=np.quantile(draw(b)-draw(a),[.025,.975]);
        pairs[a+'_vs_'+b]={'gain_yards':float(delta),'ci95_yards':ci.tolist(),'games_won':int((g[a]<g[b]).sum())}
    return dict(ensemble_scores=scores,individual_scores=members,paired=pairs,diversity_yd2=dict(zip(ARMS,div.tolist())),
                target_met=scores['moving']['all']<=.45),g


def score(dest):
    completion=UP/'confirmation.json'; conf=load(completion)
    require(set(conf['seeds'])=={'1','2'},'Missing registered member')
    expected=[FIXTURE,*[conf['seeds'][str(s)]['result_sha256'] for s in (1,2)]]
    members=[member(s,h) for s,h in enumerate(expected)]; r0,meta,_=members[0]
    for name in r0['inputs']:
        require(len({r['inputs'][name]['checkpoint_sha256'] for r,_,_ in members})==3,'Repeated backbone weights')
    for r,m,_ in members:
        pd.testing.assert_frame_equal(meta,m,check_exact=True)
        require(r['recipe_sha256']==r0['recipe_sha256'] and r['raw_target_sha256']==r0['raw_target_sha256'],'Changed recipe/labels')
    values=np.stack([v for _,_,v in members]); table=meta.copy(); avg=values.mean(0)
    for i,a in enumerate(ARMS): table[[a+'_x',a+'_y']]=avg[i]
    path=dest/'forecasts.parquet';table.to_parquet(path,index=False)
    sealed=dict(forecast_sha256=sha(path),member_result_sha256=expected,confirmation_sha256=sha(completion),
                script_sha256=sha(Path(__file__)),protocol_sha256=PROTOCOL)
    (dest/'seal.json').write_text(json.dumps(sealed,indent=2)+'\n')
    raw=[]
    for w in (17,18):
        p=ROOT/f'data/raw/train/output_2023_w{w}.csv';require(sha(p)==r0['raw_target_sha256'][p.name], 'Wrong raw weekly outcome')
        raw.append(pd.read_csv(p,usecols=KEY+['x','y']).assign(week=w))
    labels=pd.concat(raw).sort_values(KEY).reset_index(drop=True);pd.testing.assert_frame_equal(meta[KEY+['week']],labels[KEY+['week']],check_exact=True)
    pd.testing.assert_frame_equal(table,pd.read_parquet(path),check_exact=True)
    results,games=statistics(meta,values,labels[['x','y']].to_numpy())
    for s,(r,_,_) in enumerate(members):
        for a in ARMS:require(abs(r['full_scores'][a]['all']-results['individual_scores'][a][s]['all'])<1e-12,'Individual raw score parity')
    games.to_csv(dest/'games.csv');results.update(seal=sealed,games=32,rows=len(meta),games_sha256=sha(dest/'games.csv'))
    (dest/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


def heartbeat(stage,**kw):
    data=dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),stage=stage,**kw)
    tmp=OUT/'status.writing';tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(tmp,OUT/'status.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--watch',action='store_true');parser.add_argument('--check',action='store_true');args=parser.parse_args()
    require(sha(HERE/'protocol.md')==PROTOCOL and sha(ROOT/'research/role_corridor_confirmation/identity.py')==IDENTITY,'Protocol or identity validator changed')
    if args.check:
        r,m,v=member(0,FIXTURE); print(f'Validated six seed-0 inputs on {len(m)} real keys.');return
    OUT.mkdir(exist_ok=True)
    with (OUT/'consumer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        final=OUT/'final'; require(not final.exists(),'Completed output exists; do not overwrite')
        try:
            while not (UP/'confirmation.json').is_file():
                state=load(UP/'watch_status.json'); age=time.time()-(UP/'watch_status.json').stat().st_mtime
                heartbeat('waiting_for_both_seeds',producer_age_seconds=round(age),producer_seeds=state['seeds'],
                          attention_required=age>900 or any('error' in x for x in state['seeds'].values()))
                if not args.watch:return
                time.sleep(60)
            heartbeat('validating_members_and_scoring')
            with TemporaryDirectory(dir=OUT) as tmp:
                stage=Path(tmp)/'complete';stage.mkdir();score(stage);stage.rename(final)
            heartbeat('complete',result_sha256=sha(final/'result.json'))
        except Exception as exc:
            heartbeat('failed',error=f'{type(exc).__name__}: {exc}');raise


if __name__=='__main__': main()
