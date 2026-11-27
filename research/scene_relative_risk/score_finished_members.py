"""Score the two registered scene-loss candidates from finished raw-release replays."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.energy_seed_mean import evaluate as stats

RUNTIME=ROOT/'runtime/scene_relative_risk'
SCENE={
    'scene_split_seed0':(RUNTIME/'split_seed0_replay','8d70bb5afde17c1112f653b9ec82f87f0bb35fce32dffe9284e02e52d70279ad'),
    'scene_split_seed1':(RUNTIME/'seed1_review/scene_split_seed1','14f4a86424209eaab0d9ccf824b360a3b8b5fa15ac532ccdb736a07256d1f16f'),
    'scene_ordinary_seed1':(RUNTIME/'seed1_review/scene_ordinary_seed1','a77db4814f9c1e9de174eaccb6c5f16c6e564110ebea88e8cc49a78f5f458f41')}
PAIR=ROOT/'research/objective_transport/raw_release.json';PAIR_HASH='ff5ef90fe54a7e520085f23bb447b7a2ed10aa02929fae9beacf89316282667e'
KEY=stats.KEYS


def scene_member(name, root, expected):
    p=root/'raw_replay.json';stats.check(stats.sha(p)==expected,'Changed scene member receipt');r=stats.read(p);ck=r['trained_checkpoint'];stats.check(r['model']==name and ck['epoch']==120 and ck['model_kind']=='ema' and stats.sha(root/'final.pt')==ck['sha256'] and r['rows']==62758 and r['games']==32 and r['plays']==1559,'Invalid final member');tables=[]
    for q in r['seals']:
        d=root/f"w{q['week']}_{q['part']}";fp=d/'predictions.parquet';stats.check(q==stats.read(d/'seal.json') and q['table']==stats.sha(fp) and q['landlock']>0 and q['weight']==ck['sha256'],'Unverified coordinates');tables.append(pd.read_parquet(fp))
    return pd.concat(tables).sort_values(KEY,ignore_index=True), r


def score(dest):
    stats.check(stats.sha(PAIR)==PAIR_HASH,'Wrong serving comparator');report=stats.read(PAIR);fs=[]
    for q in report['shards']:
        d=ROOT/'runtime/objective_transport/raw'/f"w{q['week']}_{q['shard']}";p=d/'points.parquet';stats.check(q==stats.read(d/'seal.json') and stats.sha(p)==q['table_sha256'] and q['landlock']>0,'Invalid incumbent/gaussian shard');fs.append(pd.read_parquet(p,columns=KEY+['week','direct_mean_x','direct_mean_y','gaussian_x','gaussian_y']))
    table=pd.concat(fs).sort_values(KEY,ignore_index=True);pts={'incumbent':stats.xy(table,'direct_mean'),'gaussian':stats.xy(table,'gaussian')};reports={};weights=[]
    stats.check(len(table)==62758 and table.game_id.nunique()==32 and table[KEY[:2]].drop_duplicates().shape[0]==1559 and not table.duplicated(KEY).any(),'Incorrect request universe')
    for name,(path,pin) in SCENE.items():
        s,rec=scene_member(name,path,pin);stats.check(s[KEY].equals(table[KEY]),'Different member keys');pts[name]=stats.xy(s,'pred');reports[name]=rec;weights.append(rec['trained_checkpoint']['sha256'])
    stats.check(len(set(weights))==3,'Repeated weights');pts['scene_pair']=(pts['scene_split_seed0']+pts['scene_split_seed1'])/2;pts['scene_plus_gaussian']=(pts['scene_split_seed0']+pts['scene_split_seed1']+pts['gaussian'])/3
    f=table[KEY+['week']].copy();
    for n,v in pts.items():f[[n+'_x',n+'_y']]=v
    dest.mkdir(parents=True,exist_ok=False);p=dest/'points.parquet';f.to_parquet(p,index=False);seal=dict(forecast_sha256=stats.sha(p),protocol=stats.sha(HERE/'protocol.md'),scene_replay_hashes={n:v[1] for n,v in SCENE.items()},comparator=PAIR_HASH);stats.dump(dest/'seal.json',seal)
    import json
    truth,raw=stats.read_truth(json.loads(stats.checked_bytes(stats.SNAPSHOT,stats.SNAPSHOT_HASH)));stats.check(truth[KEY+['week']].equals(f[KEY+['week']]) and raw==report['raw_sha256'],'Raw label roster differs');y=truth[['x','y']].to_numpy();err={k:stats.squared_errors(v-y) for k,v in pts.items()}
    for n,r in reports.items():stats.check(abs(stats.pooled_rmse(err[n])-r['rmse_yards'])<1e-12,'Single model replay score changed')
    stats.check(abs(stats.pooled_rmse(err['incumbent'])-report['scores']['direct_mean']['raw_release_rmse_yards'])<1e-12,'Original blended score changed')
    result={};groups=[]
    for scope,m in dict(all=np.ones(len(y),bool),week17=f.week==17,week18=f.week==18,late_defenders=(f.frame_id>10)&(truth.player_role=='Defensive Coverage')).items():
        g=f.game_id[m];by=pd.DataFrame(dict(game_id=g.to_numpy(),rows=1,**{n:v[m] for n,v in err.items()})).groupby('game_id').sum();groups.append(by.reset_index().assign(scope=scope));pairs={}
        for a,b in [('scene_split_seed1','scene_ordinary_seed1'),('scene_pair','incumbent'),('scene_plus_gaussian','incumbent')]:
            pairs[f'{a}_vs_{b}']=dict(**stats.paired_game_bootstrap(err[a][m],err[b][m],g,2000,0),wins=int((by[a]<by[b]).sum()))
        result[scope]=dict(rows=int(m.sum()),rmse={n:stats.pooled_rmse(v[m]) for n,v in err.items()},pairs=pairs)
    pd.concat(groups).to_csv(dest/'games.csv',index=False,float_format='%.17g');s=result['all']['rmse'];receipt=dict(scores=result,raw=raw,seal=seal,target=.45,primary_candidate_reaches_target=s['scene_pair']<=.45,secondary_candidate_reaches_target=s['scene_plus_gaussian']<=.45,matched_two_seed_control_complete=False,games_sha256=stats.sha(dest/'games.csv'),scorer=stats.sha(Path(__file__)));stats.dump(dest/'result.json',receipt);print(json.dumps(result['all'],indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path);score(ap.parse_args().output)
