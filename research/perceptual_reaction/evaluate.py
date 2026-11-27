"""Seal all three release forecasts and then score weekly raw player-frame keys."""
import json
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch
from data import HERE, OUT, ROOT, REG, HEAD_SHA, ROLE_SHA, KEY, MODES, build, dump, sha, truth
from fit import Reaction, Packed, fingerprint
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors


def load_models():
    recs={m:json.loads((HERE/f'{m}_fit.json').read_text()) for m in MODES}; a,b=recs.values()
    for key in ('initial_sha256','training_sha256','parameters','updates','protocol_sha256','source_sha256'):
        if a[key]!=b[key]:raise ValueError(f'Unmatched fits on {key}')
    for x,y in zip(a['passes'],b['passes'],strict=True):
        if x['order_sha256']!=y['order_sha256'] or x['rows']!=y['rows']:raise ValueError('Training schedules differ')
    models={}
    for m,r in recs.items():
        path=OUT/f'{m}.pt'
        if sha(path)!=r['head_sha256'] or r['updates']!=1176:raise ValueError('Fit receipt mismatch')
        s=torch.load(path,map_location='cpu',weights_only=True)
        if (s['mode'],s['protocol'],s['role'],s['moving'])!=(m,REG,ROLE_SHA,HEAD_SHA):raise ValueError('Wrong fitted model')
        net=Reaction(m).eval().requires_grad_(False);net.load_state_dict(s['state_dict'],strict=True)
        if fingerprint(net)!=r['final_sha256']:raise ValueError('Reload changed parameters')
        models[m]=net
    return models,recs


def pairs(errors, games):
    out={}
    for a,b in [('view','control'),('view','base'),('control','base')]:
        pair=paired_game_bootstrap(errors[a],errors[b],games,resamples=2000,seed=0)
        g=pd.Series(errors[b]-errors[a]).groupby(games).sum()
        pair.update(wins=int((g>0).sum()),ties=int((g==0).sum()),losses=int((g<0).sum()))
        out[a+'_vs_'+b]=pair
    return out


def evaluate():
    start=time.monotonic();torch.set_num_threads(2);models,recs=load_models();rows,base,ix,data,meta=build('dev')
    if (meta['games'],meta['plays'],len(rows),len(ix))!=(32,1559,62758,44792):raise ValueError('Incomplete evaluation scope')
    packed=Packed(data['x'],data['hs']);grid=rows[KEY+['week','horizon','player_role']].copy();grid[['base_x','base_y']]=base
    diagnostics={};tracks=np.arange(len(data['hs']));frame=rows.frame_id.to_numpy()[ix];length=rows.horizon.to_numpy()[ix]
    with torch.inference_mode():
        for name,net in models.items():
            changes=[];gates=[]
            for j in range(0,len(tracks),256):
                x,mask,_=packed.batch(tracks[j:j+256]);delta,g=net(x)
                changes.append(delta[mask].numpy());gates.append(g[mask].numpy())
            delta=np.concatenate(changes);g=np.concatenate(gates);xy=base.copy();xy[ix]+=delta
            if (not np.isfinite(xy).all() or np.any(delta[frame<=2]) or np.any(g[frame<=2])
                    or (g<0).any() or (g>1).any()):raise ValueError('Invalid prediction or delay')
            grid[[name+'_x',name+'_y']]=xy
            diagnostics[name]={}
            for scope,sel in [('defenders',frame>0),('long_defenders',length>=15),('frame3',frame==3),('frame10',frame==10)]:
                diagnostics[name][scope]=dict(n=int(sel.sum()),mean_gate=float(g[sel].mean()),median_gate=float(np.median(g[sel])),
                    correction_rms_yards=float(np.sqrt((delta[sel].astype(float)**2).mean())))
    dest=OUT/'forecasts.parquet';grid.to_parquet(dest,index=False);digest=sha(dest)
    dump(HERE/'forecast_lock.json',dict(forecast_sha256=digest,keys=KEY,meta=meta,protocol_sha256=REG,original_role_sha256=ROLE_SHA,
         original_moving_sha256=HEAD_SHA,weights={k:r['head_sha256'] for k,r in recs.items()}))
    print('Forecasts sealed before loading weekly outcomes.',flush=True)
    grid=pd.read_parquet(dest);y,hashes=truth(grid,'dev');err={a:squared_errors(grid[[a+'_x',a+'_y']].to_numpy()-y) for a in ('base',*MODES)}
    role=grid.player_role;defender=role.eq('Defensive Coverage');long=defender & grid.horizon.ge(15)
    slices={'all':np.ones(len(grid),bool),'long_defender':long,'defender':defender,'receiver':role.eq('Targeted Receiver'),
            'late_defender':defender & grid.frame_id.gt(10),'week17':grid.week.eq(17),'week18':grid.week.eq(18)}
    res={};game_tables=[]
    for scope,mask in slices.items():
        games=grid.game_id.to_numpy()[mask];sub={a:e[mask] for a,e in err.items()}
        res[scope]=dict(rows=int(mask.sum()),games=len(np.unique(games)),rmse_yards={a:pooled_rmse(e) for a,e in sub.items()},paired=pairs(sub,games))
        if scope in ('all','long_defender'):
            game_tables.append(pd.DataFrame(sub).assign(game_id=games,week=grid.week.to_numpy()[mask],coordinate_count=2).groupby(['game_id','week']).sum().reset_index().assign(scope=scope))
    game_path=HERE/'games.csv';pd.concat(game_tables).to_csv(game_path,index=False,float_format='%.17g')
    base_ref=json.loads((ROOT/'research/role_corridor/result.json').read_bytes())['full_scores']['moving']['all']
    if abs(base_ref-res['all']['rmse_yards']['base'])>1e-10:raise ValueError('Incorrect pooled moving-corridor base')
    pair=res['all']['paired'];gain=pair['view_vs_base']['improvement_yards'];r=dict(scores=res,gate_diagnostics=diagnostics,
        view_addition_supported=bool(pair['view_vs_control']['ci95_low_yards']>0 and gain>0),view_gain_005=bool(gain>=.005),
        view_meets_045=bool(res['all']['rmse_yards']['view']<=.45),raw_target_sha256=hashes,forecast_sha256=digest,game_sums_sha256=sha(game_path),
        eval_wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_sha256={n:sha(HERE/n) for n in ['geometry.py','data.py','fit.py','evaluate.py']})
    dump(HERE/'result.json',r);print(json.dumps({s:res[s] for s in ('all','long_defender')},indent=2),flush=True)

if __name__=='__main__':evaluate()
