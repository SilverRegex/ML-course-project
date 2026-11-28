"""Independently repool the timing control from original labels and paired game totals."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pack import HERE, ROOT, check, dump, rd, read, sha


def verify(root):
    out=root/'time_native';result=read(out/'result.json');sources={}
    for name,folder,expected in [('primary',root/'replay',result['primary_seal_sha256']),('timed',out/'replay',result['timed_seal_sha256'])]:
        receipt=read(folder/'seal.json');path=folder/'points.parquet';check(sha(folder/'seal.json')==expected and sha(path)==receipt.get('points',receipt.get('points_sha256')),'Changed replay')
        sources[name]=pd.read_parquet(path).set_index(rd.KEYS,verify_integrity=True).sort_index()
    _,manifest=rd.roster('validation');parts=[]
    for week in (17,18):
        relative=f'data/raw/train/output_2023_w{week}.csv';path=ROOT/relative;check(sha(path)==manifest[relative],'Wrong raw labels')
        parts.append(pd.read_csv(path,usecols=rd.KEYS+['x','y'],float_precision='round_trip'))
    targets=pd.concat(parts).set_index(rd.KEYS,verify_integrity=True).sort_index();check(all(frame.index.equals(targets.index) for frame in sources.values()) and len(targets)==62758,'Wrong raw keys')
    games,inverse,counts=np.unique(targets.index.get_level_values('game_id'),return_counts=True,return_inverse=True);totals={};diff=[]
    for name,score in result['rmse'].items():
        frame=sources['timed' if 'time_native' in name else 'primary'];delta=frame[[name+'_x',name+'_y']].to_numpy()-targets[['x','y']].to_numpy()
        totals[name]=np.array([(delta[inverse==index]**2).sum() for index in range(len(games))]);diff.append(abs(np.sqrt(totals[name].sum()/(2*len(targets)))-score))
    draws=np.random.default_rng(0).choice(len(games),(2000,len(games)),replace=True);denominator=2*counts[draws].sum(1)
    for name,values in result['paired'].items():
        candidate,reference=name.split('_vs_');limits=np.percentile(np.sqrt(totals[reference][draws].sum(1)/denominator)-np.sqrt(totals[candidate][draws].sum(1)/denominator),[2.5,97.5]);diff.extend(abs(limits-[values['ci95_low_yards'],values['ci95_high_yards']]))
        diff.append(abs((np.sqrt(totals[reference].sum())-np.sqrt(totals[candidate].sum()))/np.sqrt(2*len(targets))-values['improvement_yards']))
    path=out/'games.csv';table=pd.DataFrame(dict(game_id=games,rows=counts,**totals))
    if not path.exists():table.to_csv(path,index=False,float_format='%.17g')
    else:np.testing.assert_allclose(table,pd.read_csv(path),rtol=1e-12,atol=1e-12)
    check(max(diff)<1e-12,'Timed scores/intervals differ');record=dict(result_sha256=sha(out/'result.json'),games_sha256=sha(path),source_sha256=sha(Path(__file__)),
        rows=len(targets),games=len(games),scores=len(result['rmse']),intervals=len(result['paired']),max_error_yards=float(max(diff)))
    path=out/'verification.json'
    if path.exists():check(read(path)==record,'Timing check changed')
    else:dump(path,record)
    print(record)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args();check(args.root.resolve().is_relative_to(HERE),'Keep artifacts local');verify(args.root)
