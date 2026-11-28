"""Reconstruct the conditional teachers and all reported student scores from raw keys."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']
TRACK = KEY[:3]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def weekly(weeks):
    manifest = {r['path']: r['sha256'] for r in read(ROOT/'data/source_manifest.json')['verified_files']}
    pieces = []
    for w in weeks:
        def csv(kind, columns):
            name = f'data/raw/train/{kind}_2023_w{w:02d}.csv'; path = ROOT/name
            check(sha(path) == manifest[name], 'Changed weekly source: '+name)
            return pd.read_csv(path, usecols=columns, float_precision='round_trip')
        labels = csv('output', KEY+['x', 'y'])
        h = csv('input', KEY+['x','y','player_to_predict','num_frames_output','player_role','play_direction'])
        h = h.loc[h.player_to_predict].sort_values('frame_id').drop_duplicates(TRACK, keep='last')
        last = h[TRACK+['x','y','num_frames_output','player_role','play_direction']].rename(columns={'x':'x0','y':'y0'})
        pieces.append(labels.merge(last,on=TRACK,how='left',validate='many_to_one').assign(week=w))
    frame=pd.concat(pieces,ignore_index=True).set_index(KEY, verify_integrity=True).sort_index()
    check(not frame.isna().any().any(),'Missing request history'); return frame


def teachers(run):
    report=read(run/'teacher.json');ptr=read(ROOT/'research/crossfit_champion/production_merge.json')
    fp=ROOT/'runtime/crossfit_full_cpu/fb16361988e0af7ea97ee9762605780b62ce3df5/merged/teacher.parquet'
    foldpath=ROOT/'research/crossfit_champion/game_folds.json'
    check(sha(fp)==report['teacher']==ptr['teacher_sha256'] and sha(foldpath)==report['folds'],'Unexpected teacher provenance')
    forecasts=pd.read_parquet(fp).set_index(KEY,verify_integrity=True).sort_index(); frame=weekly(range(1,17)).loc[forecasts.index].copy()
    check(len(frame)==498849 and frame.week.equals(forecasts.week),'Wrong training cohort');frame[['px','py']]=forecasts[['pred_x','pred_y']].to_numpy();frame['fold']=forecasts.fold
    frame=frame.reset_index();f=frame.frame_id.to_numpy();late=f>4
    # Join frames 2 and 4 by player keys; short trajectories never enter a late fit.
    prefix=[]
    for j in (2,4):
        q=frame.loc[f==j,TRACK+['x','y','px','py']].set_index(TRACK,verify_integrity=True)
        prefix.append(q.reindex(pd.MultiIndex.from_frame(frame.loc[late,TRACK])).to_numpy())
    late_frame=frame.loc[late]; signs=np.where(late_frame.play_direction.eq('right'),1.,-1.)[:,None]
    truth=late_frame[['x','y']].to_numpy();pred=late_frame[['px','py']].to_numpy();res=(truth-pred)*signs
    tm=late_frame.frame_id.to_numpy()/10; H=late_frame.num_frames_output.to_numpy()/10
    basic=np.column_stack((H,tm,tm/H,(pred-late_frame[['x0','y0']].to_numpy())*signs,(pred-prefix[1][:,2:])*signs))
    e2,e4=[(q[:,:2]-q[:,2:])*signs for q in prefix]
    rich=np.column_stack((basic,e2,e4,(e4-e2)*(tm-.4)[:,None],np.hypot(e4[:,0],e4[:,1])))
    game=late_frame.game_id.to_numpy();roles=late_frame.player_role.to_numpy();fold=late_frame.fold.to_numpy();band=np.where(tm<=1.,0,np.where(tm<=2.,1,2))
    estimate={k:np.full_like(res,np.nan) for k in ('release','prefix')};records=report['regressions'];ncalls=0
    for original in read(foldpath)['folds']:
        parent=original['fold']; games=sorted(original['held_out_games']);check(not set(games)&set(original['training_games']) and set(games)==set(game[fold==parent]),'Bad teacher membership')
        for j in (0,1):
            tr,held=games[j::2],games[1-j::2];r,=[r for r in records if r['parent']==parent and r['fit_games']==tr]
            check(r['held_games']==held and not set(tr)&set(held) and r['late_rows']==int(np.isin(game,held).sum()),'Wrong nuisance groups')
            for role in ('Targeted Receiver','Defensive Coverage'):
                for z in (0,1,2):
                    use=(roles==role)&(band==z);fit=use&np.isin(game,tr);test=use&np.isin(game,held)
                    for k,x in [('release',basic),('prefix',rich)]:
                        center=x[fit].mean(0); scale=np.maximum(.001,x[fit].std(0)); model=Ridge(alpha=.01*fit.sum(),solver='svd')
                        model.fit((x[fit]-center)/scale,res[fit]);estimate[k][test]=model.predict((x[test]-center)/scale);ncalls+=1
    measured={k:float(np.sqrt(np.mean((v-res)**2))) for k,v in estimate.items()}; check(ncalls==72 and int(late.sum())==report['late_rows'] and int((~late).sum())==report['early_rows'] and np.isclose(np.sqrt((res**2).mean()),report['raw_huber_late_rmse'],rtol=0,atol=1e-12) and all(abs(v-report['teacher_late_rmse'][k])<1e-12 for k,v in measured.items()),'Conditional teacher audit failed')
    return dict(late_rows=int(late.sum()),games=len(set(game)),independent_svd_regressions=ncalls,late_rmse=measured)


def students(run):
    result=read(run/'fixed_final/result.json'); sr=read(run/'seal.json');fit=read(run/'fit.json');fn=run/'points.parquet';gf=run/'fixed_final/games.csv'
    check(sha(fn)==sr['points'] and sha(run/'fit.json')==sr['fit'] and sr==result['seal'] and sha(gf)==result['games'] and fit['teacher']==sha(run/'teacher.json') and all(sha(run/(k+'.pt'))==v['sha256'] for k,v in fit['arms'].items()),'Unbound student outputs')
    f=pd.read_parquet(fn).set_index(KEY,verify_integrity=True).sort_index();y=weekly((17,18));check(y.index.equals(f.index) and len(f)==62758,'Development keys differ');gids=y.index.get_level_values('game_id').to_numpy();truth=y[['x','y']].to_numpy();g=f[['gaussian_x','gaussian_y']].to_numpy();v={a:f[[a+'_x',a+'_y']].to_numpy() for a in ('raw','release','prefix','integrated')};v.update({'pair_'+a:(z+g)*.5 for a,z in list(v.items())});e={a:np.square(z-truth).sum(1) for a,z in v.items()};tables=pd.read_csv(gf)
    masks=dict(all=np.ones(len(y),bool),week17=y.week.eq(17),week18=y.week.eq(18),receivers=y.player_role.eq('Targeted Receiver'),late_defenders=y.player_role.eq('Defensive Coverage')&(y.index.get_level_values('frame_id')>10));deltas=[];game_errors=[];intervals=0
    for k,r in result['scopes'].items():
        m=np.asarray(masks[k]);ids,inv,count=np.unique(gids[m],return_inverse=True,return_counts=True); ss={a:np.bincount(inv,weights=z[m]) for a,z in e.items()};draws=np.random.default_rng(0).choice(len(ids),size=(2000,len(ids)),replace=True);counts=2*count[draws].sum(1); archival=tables[tables.scope==k].set_index('game_id').loc[ids];check(np.array_equal(archival.rows,count) and int(m.sum())==r['rows'],'Wrong game exposure')
        for a,z in ss.items():deltas.append(abs(r['rmse'][a]-np.sqrt(z.sum()/(2*m.sum()))));game_errors.append(float(abs(archival[a]-z).max()))
        for label,report in r['pairs'].items():
            a,b=label.split('_vs_');gains=np.sqrt(ss[b][draws].sum(1)/counts)-np.sqrt(ss[a][draws].sum(1)/counts);deltas.extend(abs(np.percentile(gains,[2.5,97.5])-[report['ci95_low_yards'],report['ci95_high_yards']]));check(int((ss[a]<ss[b]).sum())==report['wins'],'Game win count differs');intervals+=1
    check(max(deltas)<1e-11 and max(game_errors)<1e-8 and intervals==30,'Score or paired intervals differ');return dict(rows=len(f),games=len(set(gids)),plays=f.index.droplevel(['nfl_id','frame_id']).nunique(),max_score_delta_yards=float(max(deltas)),max_game_delta_yd2=max(game_errors),paired_intervals=intervals,result_sha256=sha(run/'fixed_final/result.json'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('run',type=Path);a=cli.parse_args();print(json.dumps(dict(teachers=teachers(a.run),students=students(a.run)),indent=2))
