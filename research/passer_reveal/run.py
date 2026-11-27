"""Evaluate passer history against final-facing and geometry-only controls on held games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from features import ARMS, TRACK, build_week

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from research.motion_order.screen import BASE,RECEIPT,check,design,folds,paired_game_bootstrap,pooled_rmse,squared_errors

PROTO='d02c8c1074ffb1ba9b9022ea952e217935fface1e63366e1ae126afed1960804'


def run(out,artifact,workers):
    check(1<=workers<=8 and not out.exists() and not artifact.exists(),'Use fresh outputs and 1–8 file workers')
    check(folds.file_hash(HERE/'protocol.md')==PROTO and folds.file_hash(BASE/'merged/receipt.json')==RECEIPT,'Protocol or teacher provenance differs')
    receipt=json.loads((BASE/'merged/receipt.json').read_bytes());tf=BASE/'merged/teacher.parquet';check(folds.file_hash(tf)==receipt['teacher_sha256'],'Teacher table changed')
    manifest,roster=folds.inputs();hashes={Path(d['path']).name:d['sha256'] for d in manifest['dataset_files']};jobs=[]
    for w,g in roster.groupby('week'):
        jobs.append((int(w),list(g[TRACK[:2]].astype('int64').itertuples(index=False,name=None)),hashes[f'input_2023_w{w:02d}.csv']))
    with ProcessPoolExecutor(max_workers=workers) as pool: pieces=list(pool.map(build_week,jobs))
    C=[f'common_{j}' for j in range(11)]; Arm={a:[f'{a}_{j}' for j in range(21)] for a in ARMS};rc=['xx','xy','yx','yy']
    metadata=pd.DataFrame([row for week in pieces for row in week],columns=TRACK+['h','release_x','release_y']+rc+C+sum(Arm.values(),[])).set_index(TRACK,verify_integrity=True)
    check(len(metadata)==28437 and np.isfinite(metadata.to_numpy()).all(),'Invalid release feature population')
    raw=folds.raw_rows(roster,manifest,folds.RAW,coordinates=True);pred=pd.read_parquet(tf).sort_values(folds.KEYS,ignore_index=True)
    check(len(raw)==498849 and raw[folds.KEYS+['week']].equals(pred[folds.KEYS+['week']]),'Raw and teacher requests differ')
    m=metadata.index.get_indexer(pd.MultiIndex.from_frame(raw[TRACK]));clock=raw.frame_id.to_numpy();defender=m>=0;active=defender & (clock>10)
    check(defender.sum()==356646 and active.sum()==93563 and np.array_equal(np.bincount(m[defender],minlength=len(metadata)),metadata.h),'Wrong defender frame coverage')
    row=m[active];R=metadata[rc].to_numpy()[row].reshape(-1,2,2);release=metadata[['release_x','release_y']].to_numpy()[row]
    y=raw[['x','y']].to_numpy();base=pred[['pred_x','pred_y']].to_numpy(); transform=lambda a:np.einsum('bi,bij->bj',a,R)
    residual=transform((y-base)[active]);uv=clock[active]*.1-1; common=np.column_stack((metadata[C].to_numpy()[row],transform(base[active]-release)))
    X={a:np.column_stack((common,metadata[Arm[a]].to_numpy()[row])) for a in ARMS}
    games=raw.game_id.to_numpy(); fold=pred.fold.to_numpy();covered=np.zeros(len(row),np.int8);d={a:np.full_like(residual,np.nan) for a in ARMS};splits=[]
    for k in (1,2,3):
        eligible=np.unique(games[fold==k]);check(len(eligible)==80,'Expected eighty held games per teacher')
        for j,held in enumerate(np.random.default_rng(8200+k).permutation(eligible).reshape(4,20)):
            test=np.isin(games[active],held)&(fold[active]==k);fit=~test&(fold[active]==k);covered[test]+=1
            check(len(np.unique(games[active][fit]))==60 and len(np.unique(games[active][test]))==20,'Missing correction-fit game')
            for a in ARMS:
                A,B=design(X[a],fit,test,uv);normal=A.T@A;normal.flat[::len(normal)+1]+=.03*len(A)
                d[a][test]=B@np.linalg.solve(normal,A.T@residual[fit])
            splits.append(dict(teacher=k,block=j,held_games=sorted(map(int,held)),fit_rows=int(fit.sum()),held_rows=int(test.sum())))
    check((covered==1).all() and all(np.isfinite(v).all() for v in d.values()),'Incomplete held-game forecast')
    pts={'teacher':base};active_predictions=pred.loc[active,folds.KEYS+['fold']].copy()
    for a in ARMS:
        p=base.copy();p[active]+=np.einsum('bi,bji->bj',d[a],R);check(np.array_equal(p[~active],base[~active]),'Wrong fallback');pts[a]=p
        active_predictions[[a+'_x',a+'_y']]=p[active]
    artifact.parent.mkdir(parents=True,exist_ok=True);active_predictions.to_parquet(artifact,index=False)
    errors={a:squared_errors(p-y) for a,p in pts.items()};results={};parts=[]
    for name,sel in {'all':np.ones(len(base),bool),'late_defenders':active,**{f'teacher_{k}':fold==k for k in (1,2,3)}}.items():
        gs=pd.DataFrame(dict(game_id=games[sel],rows=1,**{a:e[sel] for a,e in errors.items()})).groupby('game_id').sum()
        comp={b:dict(**paired_game_bootstrap(errors['sequence'][sel],errors[b][sel],games[sel],2000,0),games_won=int((gs.sequence<gs[b]).sum())) for b in ('teacher','fixed','uniform')}
        results[name]=dict(rows=int(sel.sum()),rmse={a:pooled_rmse(e[sel]) for a,e in errors.items()},sequence_gain_over=comp);parts.append(gs.reset_index().assign(scope=name))
    for rec in receipt['fold_receipts']:check(abs(results[f'teacher_{rec["fold"]}']['rmse']['teacher']-rec['raw_rmse_yards'])<1e-12,'Teacher did not replay')
    comp=results['all']['sequence_gain_over'];out.mkdir(parents=True);pd.concat(parts).to_csv(out/'games.csv',index=False,float_format='%.17g')
    result=dict(protocol_sha256=PROTO,teacher_sha256=receipt['teacher_sha256'],code={n:folds.file_hash(HERE/n) for n in ('features.py','run.py')},
                inherited_design_sha256=folds.file_hash(ROOT/'research/motion_order/screen.py'),folds=splits,unchanged_rows=int((~active).sum()),
                games_sha256=folds.file_hash(out/'games.csv'),active_predictions_sha256=folds.file_hash(artifact),scores=results,training_weeks=list(range(1,17)),
                promote=all(comp[a]['ci95_low_yards']>0 for a in ('fixed','uniform')) and comp['teacher']['improvement_yards']>=.005,target_reached=results['all']['rmse']['sequence']<=.45)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(results['all'],indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('out',type=Path);cli.add_argument('artifact',type=Path);cli.add_argument('--workers',type=int,default=4);a=cli.parse_args();run(a.out,a.artifact,a.workers)
