"""Verify fixed-model scores using independently stored member means and squared-error identities."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def indexed(path):
    return pd.read_parquet(path).set_index(KEY, verify_integrity=True).sort_index()


def run(directory, receipt):
    result_file = directory / 'result.json'
    result = json.loads(result_file.read_bytes())
    if sha(directory/'games.csv') != result['game_sums_sha256'] or sha(HERE/'protocol.md') != result['protocol_sha256']:
        raise ValueError('Recorded totals or protocol changed')
    paths = {name: ROOT / path for name, (path, digest) in result['input_sources'].items()}
    for name,path in paths.items():
        if sha(path) != result['input_sources'][name][1]:
            raise ValueError('Input changed: ' + name)
    old, new, roster = (indexed(paths[k]) for k in ('ordinary', 'long', 'roster'))
    truth = pd.concat([pd.read_csv(paths['labels'+str(w)], usecols=KEY+['x','y'], float_precision='round_trip').assign(week=w) for w in [17,18]])
    truth = truth.set_index(KEY, verify_integrity=True).sort_index()
    if not all(x.index.equals(truth.index) for x in (old,new,roster)):
        raise ValueError('Different cohorts')
    target = truth[['x','y']].to_numpy()
    def residual(frame, col):
        return frame[[col+'_x',col+'_y']].to_numpy() - target
    def squared(v):
        return np.einsum('ij,ij->i',v,v)
    def half(a,b):
        # SSE((a+b)/2) = mean individual SSE minus 1/4 pairwise disagreement.
        return (squared(a)+squared(b))*.5 - squared(a-b)*.25
    h=residual(roster,'original_champion'); g=residual(old,'seed0')
    r=residual(old,'integrated'); a=residual(old,'gaussian_pair'); b=residual(new,'seed_mean')
    keys=['huber','gaussian','ordinary_huber','ordinary_role','long_huber','long_role']
    err=np.stack([squared(h),squared(g),half(a,h),half(a,r),half(b,h),half(b,r)],axis=1)
    if not np.isfinite(err).all() or np.max(np.abs(err[:,[3,5]] - np.stack([squared(residual(old,'candidate')),squared(residual(new,'candidate'))],axis=1)))>1e-10:
        raise ValueError('Native served points disagree with the mixture identity')
    games=truth.index.get_level_values('game_id').to_numpy()
    reference=pd.read_csv(directory/'games.csv',float_precision='round_trip')
    max_game=max_score=max_interval=0.; score_count=interval_count=0
    for scope,mask in [('all',np.ones(len(games),bool)),('week17',truth.week==17),('week18',truth.week==18),
                       ('late_defenders',(truth.index.get_level_values('frame_id')>10)&roster.player_role.eq('Defensive Coverage'))]:
        mask=np.asarray(mask); gnames=np.unique(games[mask]); slices=[mask&(games==gid) for gid in gnames]
        sse=np.stack([err[sl].sum(axis=0) for sl in slices]); count=np.array([2*sl.sum() for sl in slices]); ref=reference[reference.scope==scope].set_index('game_id').loc[gnames]
        if not np.array_equal(count,ref.coordinates): raise ValueError('Game counts differ')
        max_game=max(max_game,float(np.abs(sse-ref[keys].to_numpy()).max()))
        chosen=np.random.default_rng(0).choice(gnames,size=(2000,len(gnames)),replace=True)
        multiplicities=np.stack([(chosen==g).sum(axis=1) for g in gnames],axis=1)
        point=np.sqrt(sse.sum(axis=0)/count.sum()); draw=np.sqrt((multiplicities@sse)/(multiplicities@count)[:,None]); pergame=np.sqrt(sse/count[:,None])
        report=result['scopes'][scope];max_score=max(max_score,max(abs(report['rmse_yards'][name]-point[j]) for j,name in enumerate(keys)));score_count+=len(keys)
        # Each row gives the signs of the six RMSEs in a separate contrast.
        contrasts={'full_vs_three_original':[0,0,1,0,0,-1],'long_history_with_role':[0,0,0,1,0,-1],
                   'long_history_with_huber':[0,0,1,0,-1,0],'role_with_long_history':[0,0,0,0,1,-1],
                   'role_with_ordinary_history':[0,0,1,-1,0,0],'huber_vs_gaussian_single_seed0':[-1,1,0,0,0,0],
                   'role_gain_difference_long_minus_ordinary':[0,0,-1,1,1,-1]}
        for name,v in contrasts.items():
            r0=report['contrasts'][name]; q=np.percentile(draw@v,[2.5,97.5])
            if (pergame@v>0).sum()!=r0['positive_games']: raise ValueError('Game wins differ: '+name)
            max_interval=max(max_interval,float(np.max(abs(q-r0['ci95']))));max_score=max(max_score,abs(point@v-r0['gain_yards']));interval_count+=1
    if max_score>1e-9 or max_interval>1e-9 or max_game>1e-5: raise ValueError(f'Replay mismatch: {max_game}, {max_score}, {max_interval}')
    rec=dict(result_sha256=sha(result_file),verifier_sha256=sha(Path(__file__)),rows=len(truth),games=len(np.unique(games)),
             scores=score_count,paired_intervals=interval_count,max_game_sse_delta_yards2=max_game,
             max_score_or_point_gain_delta_yards=max_score,max_interval_endpoint_delta_yards=max_interval)
    with receipt.open('x') as f: json.dump(rec,f,indent=2); f.write('\n')
    print(json.dumps(rec,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);parser.add_argument('receipt',type=Path)
    args=parser.parse_args();run(args.directory,args.receipt)
