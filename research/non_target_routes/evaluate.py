"""Seal release predictions, then score the weekly player rows and pre-pass runner histories."""
import json
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch
from contexts import build,load_prior
from data import ARM, BASE, HERE, KEY, OUT, PROTOCOL, ROOT, dump, labels, sha
from fit import DefenderHead
from routes import historical_examples
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors


def compare(errors, games):
    out={}
    for a,b in [('learned','constant'),('learned','role'),('constant','role')]:
        first,second=errors[a],errors[b]
        pair=paired_game_bootstrap(first,second,games,resamples=2000,seed=0)
        gains=pd.Series(second-first).groupby(np.asarray(games)).sum()
        pair.update(games_won=int((gains>0).sum()),games_tied=int((gains==0).sum()))
        out[a+'_vs_'+b]=pair
    return out


def historical_score(scenes, weights):
    games_order=np.array(sorted({k[0] for k in scenes})); ng=len(games_order)
    totals=np.zeros((ng,12,3)); histories=[(key[0],scene[1]) for key,scene in scenes.items()]
    for g,x,y,axes,v,delta in historical_examples(histories):
        h=y.shape[1];t=np.arange(1,h+1)*.1
        constant=v[:,None]*t[None,:,None]; residual=8*np.tanh(np.einsum('nf,hfd->nhd',x,weights[:h])/8)
        learned=constant+np.einsum('nhk,nkd->nhd',residual,axes)*t[None,:,None]
        ix=np.searchsorted(games_order,g)
        for j in range(h):
            np.add.at(totals[:,j,0],ix,1.)
            for z,path in enumerate((constant,learned),1):np.add.at(totals[:,j,z],ix,np.square(path[:,j]-delta[:,j]).sum(1))
    bygame=totals.sum(1); draw=np.random.default_rng(0).integers(0,ng,(2000,ng)); sums=bygame[draw].sum(1)
    boot=np.sqrt(sums[:,1]/(2*sums[:,0]))-np.sqrt(sums[:,2]/(2*sums[:,0]));sc=bygame.sum(0)
    bylead=totals.sum(0)
    return dict(runner_tracks=sum(len(xy) for _,xy in histories),games=ng,rows=int(sc[0]),constant_rmse=float(np.sqrt(sc[1]/(2*sc[0]))),
        learned_rmse=float(np.sqrt(sc[2]/(2*sc[0]))),gain_ci95=np.quantile(boot,[.025,.975]).tolist(),games_won=int((bygame[:,1]>bygame[:,2]).sum()),
        by_lead=[{'frame':j+1,'rows':int(n),'constant_rmse':float(np.sqrt(c/(2*n))),'learned_rmse':float(np.sqrt(l/(2*n)))} for j,(n,c,l) in enumerate(bylead)])


def run():
    start=time.monotonic();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    receipts={k:json.loads((HERE/f'{k}_fit.json').read_bytes()) for k in ARM};a,b=receipts.values()
    for key in ('initial_sha256','features_sha256','updates','parameters'):
        if a[key]!=b[key]:raise ValueError(f'Arms differ: {key}')
    if [r['play_order_sha256'] for r in a['epochs']] != [r['play_order_sha256'] for r in b['epochs']]:raise ValueError('Unmatched fit order')
    prior,folds=load_prior();rows,x,meta,scenes=build('dev',prior,folds)
    if (meta['games'],meta['plays'],len(rows))!=(32,1559,62758):raise ValueError('Wrong evaluation universe')
    base=rows[['pred_x','pred_y']].to_numpy();ix=x['indices']; frame=rows[KEY+['week','player_role','horizon']].copy();frame[['role_x','role_y']]=base
    assigned_ids=np.full(len(rows),-1,dtype=np.int64);assigned_ids[ix]=x['assigned_id'];frame['other_runner_id']=assigned_ids
    valid=torch.from_numpy(x['available']);t=torch.from_numpy(x['time']); prior_sha=sha(OUT/'runner_ridges.npz')
    with torch.inference_mode():
        for arm,r in receipts.items():
            p=OUT/f'{arm}.pt';model=DefenderHead().eval();ck=torch.load(p,map_location='cpu',weights_only=True)
            if sha(p)!=r['weights_sha256'] or (ck['role_sha256'],ck['protocol_sha256'],ck['prior_sha256'],ck['arm'])!=(BASE,PROTOCOL,prior_sha,arm):raise ValueError('Incorrect model checkpoint')
            model.load_state_dict(ck['state_dict'],strict=True)
            delta=model(torch.from_numpy(x[arm]),t,valid).numpy();xy=base.copy();xy[ix]+=x['sign'][:,None]*delta
            if not np.isfinite(xy).all() or not np.array_equal(xy[assigned_ids==-1],base[assigned_ids==-1]):raise ValueError('Invalid fallback or nonfinite forecast')
            frame[[arm+'_x',arm+'_y']]=xy
    dest=OUT/'forecasts.parquet';frame.to_parquet(dest,index=False);forecast_sha=sha(dest)
    dump(HERE/'forecast_lock.json',dict(sha256=forecast_sha,rows=len(rows),models_sha256={a:r['weights_sha256'] for a,r in receipts.items()},protocol_sha256=PROTOCOL,release_inputs=meta))
    print(f'Sealed {len(rows)} forecasts before scoring raw development labels.',flush=True)
    frame=pd.read_parquet(dest);pd.testing.assert_frame_equal(frame[KEY],rows[KEY],check_exact=True)
    truth,hashes=labels(rows,'dev'); errors={a:squared_errors(frame[[a+'_x',a+'_y']].to_numpy()-truth) for a in ('role',*ARM)}
    role_rmse=json.loads((ROOT/'research/role_corridor/result.json').read_bytes())['full_scores']['role']['all']
    if abs(role_rmse-pooled_rmse(errors['role']))>2e-10:raise ValueError('Base score differs from independent role replay')
    defender=frame.player_role.eq('Defensive Coverage').to_numpy(); groups={'all':np.ones(len(frame),bool),'defenders':defender,
        'receivers':frame.player_role.eq('Targeted Receiver').to_numpy(),'late_defenders':defender&(frame.frame_id.to_numpy()>10),'week17':frame.week.eq(17).to_numpy(),'week18':frame.week.eq(18).to_numpy()}
    scores={}
    for label,mask in groups.items():
        subset={a:e[mask] for a,e in errors.items()};games=frame.game_id.to_numpy()[mask]
        scores[label]=dict(rows=int(mask.sum()),games=len(np.unique(games)),rmse_yards={a:pooled_rmse(v) for a,v in subset.items()},paired=compare(subset,games))
    gs=pd.DataFrame(errors).assign(game_id=frame.game_id,week=frame.week,rows=1).groupby(['game_id','week']).sum();gs.to_csv(HERE/'games.csv',float_format='%.17g')
    hist=historical_score(scenes,prior[4]);p=scores['all']['paired'];learned_gain=p['learned_vs_role']['improvement_yards']
    out=dict(scores=scores,raw_target_sha256=hashes,forecast_sha256=forecast_sha,role_sha256=BASE,protocol_sha256=PROTOCOL,coverage=meta,
        historical_runner_forecasts=hist,mechanism_supported=bool(p['learned_vs_constant']['ci95_low_yards']>0 and learned_gain>0),
        practical_005=bool(learned_gain>=.005),target_045=bool(scores['all']['rmse_yards']['learned']<=.45),base_replay_rmse_yards=role_rmse,
        dev_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_hashes={p.name:sha(p) for p in HERE.glob('*.py')},game_sums_sha256=sha(HERE/'games.csv'))
    dump(HERE/'result.json',out);print(json.dumps(scores['all'],indent=2),flush=True)
if __name__=='__main__':run()
