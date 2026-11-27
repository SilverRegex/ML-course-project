"""Five game folds. Only the privileged response sees the distinct receiver's final xy."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/receiver_endpoint_information'
sys.path.insert(0, str(ROOT/'research/flight_corridor'))
from features import KEY, PLAY, TRACK, RAW, EXTRACT, load_split, anchor, sha, require
from run import labels, MANIFEST

FOLDS = ROOT/'research/proxy_targets/training_game_screen.json'
PROTOCOL = '8ab37bce3bc35a1680419384e991fdda5f0fd01fa8744a24ae437a5a63a2f552'


def motion(week):
    f = pd.read_csv(RAW/f'input_2023_w{week:02d}.csv',usecols=KEY+['player_to_predict','x','y','s','dir','a'])
    f = f[f.player_to_predict].sort_values(KEY)
    g = f.groupby(TRACK,sort=False)
    for axis in ['x','y']:
        f['old_'+axis] = g[axis].shift(3)
    f['short'] = f.old_x.isna().astype(float)
    last = g.tail(1).copy()
    angle = np.deg2rad(last.dir.to_numpy()); speed = last.s.to_numpy()
    last['vx'],last['vy'] = speed*np.sin(angle),speed*np.cos(angle)
    for axis in ['x','y']:
        last['recent_'+axis] = ((last[axis]-last['old_'+axis])/.3).fillna(last['v'+axis])
    return last[TRACK+['x','y','vx','vy','recent_x','recent_y','a','short']]


def ridge(x,y,alpha=.001):
    xm,ym=x.mean(0),y.mean(0)
    scale=x.std(0); scale[scale<1e-8]=1.
    z=(x-xm)/scale
    w=np.linalg.solve(z.T@z+np.eye(z.shape[1])*alpha*len(z), z.T@(y-ym))/scale[:,None]
    return w, ym-xm@w


def apply(x,fit):
    return x@fit[0]+fit[1]


def endpoint_model(x,y,keep):
    a=x[keep]; m=a.mean(0); scale=a.std(0); scale[scale<1e-8]=1.
    rng=np.random.default_rng(427); proj=rng.normal(size=(x.shape[1],128))/np.sqrt(x.shape[1]); bias=rng.normal(size=128)
    z=(x-m)/scale
    design=np.column_stack([x,np.tanh(z@proj+bias)])
    return apply(design,ridge(design[keep],y[keep]))


def summary(err):
    return dict(rows=len(err),sse=float(np.square(err).sum()),mse=float(np.mean(err**2)),rmse=float(np.sqrt(np.mean(err**2))),
                axis_mse=np.mean(err**2,axis=0).tolist(),axis_var=err.var(axis=0).tolist(),variance=float(err.var(axis=0).mean()),axis_mean=err.mean(0).tolist())


def prepare():
    require(sha(EXTRACT/'manifest.json')==MANIFEST and sha(FOLDS)=='98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0','Source hash mismatch')
    man=json.loads((EXTRACT/'manifest.json').read_text()); s=load_split('train',man)
    with ThreadPoolExecutor(4) as pool: m=pd.concat(list(pool.map(motion,range(1,17))))
    tracks=s.rows.drop_duplicates(TRACK).reset_index(drop=True)
    m=tracks[TRACK].merge(m,how='left',on=TRACK,validate='one_to_one',sort=False)
    require(np.array_equal(m[['x','y']],s.path[:,0]) and np.isfinite(m.to_numpy()).all(),'Motion alignment')
    raw=labels(s,'train',man)
    frame=s.landing-s.passer; n=np.linalg.norm(frame,axis=1); fallback=n==0
    frame[fallback]=np.column_stack([s.axes[fallback,0],np.zeros(fallback.sum())]); frame/=np.where(fallback,1,n)[:,None]
    chart=np.stack([frame,np.column_stack([-frame[:,1],frame[:,0]])],axis=1)
    def rotate(x,i=None): return np.einsum('nij,nj->ni',chart if i is None else chart[i],x)
    r=s.track; h=s.horizons; t=s.step*.1; track=np.arange(len(h)); group=s.groups
    rx=np.full(group.max()+1,-1); rx[group[s.receiver]]=track[s.receiver]; ri=rx[group]
    require(np.all(ri>=0) and not np.any(ri[~s.receiver]==track[~s.receiver]) and np.array_equal(np.unique(ri),track[s.receiver]),'Unique distinct receiver required')
    nearest=np.full(len(rx),-1,int); distances=np.linalg.norm(s.path[:,0]-s.path[ri,0],axis=1); distances[s.receiver]=np.inf
    best=np.full(len(rx),np.inf); np.minimum.at(best,group,distances)
    ids=(distances==best[group]) & ~s.receiver; nearest[group[ids][::-1]]=track[ids][::-1]
    peer=np.where(s.receiver,nearest[group],ri); known=peer>=0; peer=np.maximum(peer,0)
    groups=json.loads(FOLDS.read_text())['folds']; lookup={g:i for i,gs in enumerate(groups) for g in gs}; fold=tracks.game_id.map(lookup).to_numpy()
    require(len(lookup)==240 and all(len(gs)==48 for gs in groups) and np.isfinite(fold).all() and set(tracks.week)==set(range(1,17)),'Folds mismatch')
    pos=rotate(s.path[:,0]-s.landing); v=rotate(m[['vx','vy']].to_numpy()); recent=rotate(m[['recent_x','recent_y']].to_numpy()); cv=pos+v*(h*.1)[:,None]
    endpoint_rows=np.flatnonzero(s.step==h[r]); require(np.array_equal(r[endpoint_rows],track),'Endpoint order')
    truth=rotate(raw-s.landing[r],r); end_y=truth[endpoint_rows]
    champ=rotate(s.rows[['pred_x','pred_y']].to_numpy()-s.landing[r],r); end_champ=champ[endpoint_rows]
    np.testing.assert_allclose(np.sum((raw-s.rows[['pred_x','pred_y']].to_numpy())**2,axis=1),np.sum((truth-champ)**2,axis=1),rtol=1e-10,atol=1e-12)
    xy_field=np.where(s.axes[:,:1]>0,s.path[:,0],np.array([120.,53.3])-s.path[:,0]); common=np.column_stack([pos,v,recent,m.a,m.short,h*.1,cv,xy_field,n,frame*s.axes[:,:1],np.bincount(group)[group]])
    history=np.column_stack([common,common[peer]*known[:,None],known,(pos[peer]-pos)*known[:,None]])
    knots=anchor(s.path,h)[:,1:]; ck=np.einsum('nij,nkj->nki',chart,knots-s.landing[:,None]).reshape(len(h),-1)
    x2=np.column_stack([history,ck,ck[peer]*known[:,None]])
    return dict(s=s, track=tracks,ri=ri,h=h,r=r,t=t,fold=fold,pos=pos,v=v,cv=cv,champ=champ,ec=end_champ,truth=truth,ey=end_y,
                history=history,context=x2,endpoint_rows=endpoint_rows,zero_length=int(len(np.unique(group[fallback]))))


def gains(base,e,g,f):
    delta=np.sum(base**2-e**2,axis=1); ids,idx=np.unique(g,return_inverse=True); sizes=2*np.bincount(idx); sums=np.bincount(idx,weights=delta)
    draws=np.random.default_rng(427).integers(0,len(ids),(3000,len(ids))); ci=np.quantile(sums[draws].sum(1)/sizes[draws].sum(1),[.025,.975])
    return dict(sse_gain=float(delta.sum()),mse_gain=float(delta.mean()/2),mse_gain_ci95=ci.tolist(),games=len(ids),wins=int((sums>0).sum()),
                fold_mse_gains=[float(delta[f==i].mean()/2) for i in range(5)])


def design(gates,z):
    return (gates[:,:,None]*z[:,None,:]).reshape(len(z),-1)


def evaluate(a,mode):
    s=a['s']; tracks=a['track']; h,r,t,ri,fold=(a[k] for k in ('h','r','t','ri','fold'))
    receiver=s.receiver; defender=~receiver; did=np.flatnonzero(defender[r]); i=r[did]; j=ri[i]; t=t[did]; step=s.step[did]
    feat=a['history' if mode=='tracking' else 'context']; pos,v=a['pos'],a['v']; end=a['cv' if mode=='tracking' else 'ec']; truth=a['truth']; ey=a['ey']
    proposal=(pos[r]+v[r]*a['t'][:,None]) if mode=='tracking' else a['champ']; endpoint_err=ey-end
    y=truth[did]-proposal[did]; u=step/h[i]; clock=np.digitize(step,[6,11,21]); fold_row=fold[i]; game=tracks.game_id.to_numpy()[i]
    rxrow=a['endpoint_rows'][j] - h[j] + step
    require(np.array_equal(r[rxrow],j) and np.array_equal(s.step[rxrow],step),'Receiver path alignment')
    peer_gap=proposal[rxrow]-proposal[did]; release_gap=pos[j]-pos[i]; d=np.linalg.norm(release_gap,axis=1)
    endpoint_gap=end[j]-end[i]; duration=.1*h[i]
    base_x=np.column_stack([feat[i],proposal[did],proposal[rxrow],end[i],end[j],peer_gap,u,t,t*t,t*duration,
                            peer_gap*u[:,None],release_gap*u[:,None],endpoint_gap*u[:,None],np.linalg.norm(peer_gap,axis=1)])
    gates=np.column_stack([np.ones(len(i)),u,t,np.tanh(d/6),np.tanh(endpoint_gap/6),np.tanh(peer_gap/6)])
    true_z=endpoint_err[j]
    endpoint_pred=np.full_like(ey,np.nan); base=np.full_like(y,np.nan); arm={k:np.full_like(y,np.nan) for k in ['true','estimated']}; est_z=np.full_like(y,np.nan)
    for test in range(5):
        train=fold!=test; out=~train
        for role in [receiver,defender]:
            ep=endpoint_model(feat,endpoint_err,train&role); endpoint_pred[out&role]=ep[out&role]
        z=np.full_like(ey,np.nan); z[out&receiver]=endpoint_pred[out&receiver]
        for inner in range(5):
            if inner==test: continue
            mask=(fold==inner)&receiver
            z[mask]=endpoint_model(feat,endpoint_err,train&receiver&(fold!=inner))[mask]
        estimated=z[j]; est_z[fold_row==test]=estimated[fold_row==test]
        for b in np.unique(clock):
            tr=(fold_row!=test)&(clock==b); val=(fold_row==test)&(clock==b)
            fit=ridge(base_x[tr],y[tr]); res=y[tr]-apply(base_x[tr],fit); base[val]=y[val]-apply(base_x[val],fit)
            for name,aux in [('true',true_z),('estimated',estimated)]:
                zz=design(gates[tr],aux[tr]); w,off=ridge(zz,res)
                arm[name][val]=base[val]-(design(gates[val],aux[val])@w+off)
        print(f'{mode}: outer fold {test+1}/5',flush=True)
    require(all(np.isfinite(arr).all() for arr in [endpoint_pred,base,*arm.values(),est_z]),'Incomplete out-of-fold predictions')
    endpoints={}; end_table=tracks[TRACK+['player_role','horizon','week']].copy(); end_table['fold']=fold
    for name,arr in [('truth_offset',ey),('proposal_offset',end),('estimated_offset',end+endpoint_pred)]:
        end_table[[name+'_along',name+'_across']]=arr
    end_table.to_parquet(OUT/f'{mode}_endpoints.parquet',index=False)
    for role_name,role_mask in [('receiver',receiver),('defender',defender)]:
        for slice_name,mask in [('all',role_mask),('long',role_mask&(h>=11))]:
            errors={'ball':ey[mask],'proposal':endpoint_err[mask],'estimate':(endpoint_err-endpoint_pred)[mask]}
            endpoints[role_name+'_'+slice_name]={k:summary(e) for k,e in errors.items()}
            endpoints[role_name+'_'+slice_name]['estimate_vs_proposal']=gains(errors['proposal'],errors['estimate'],tracks.game_id.to_numpy()[mask],fold[mask])
    # Hard family-specific bound: separate OLS fits on each evaluation stratum,
    # with intercept to contain the downstream ridge's intercept. This uses labels.
    def bound(mask,both):
        total=0.
        for test in range(5):
            for b in np.unique(clock[mask]):
                m=mask&(fold_row==test)&(clock==b)
                if not m.any(): continue
                z=design(gates[m],true_z[m]); z=np.column_stack([np.ones(m.sum()),z]);
                if both: z=np.column_stack([z,design(gates[m],est_z[m])])
                w=np.linalg.lstsq(z,base[m],rcond=None)[0]; total+=np.square(base[m]-z@w).sum()
        return float(total)
    records={}; table=s.rows.iloc[did][KEY+['horizon','week']].reset_index(drop=True); table['fold']=fold_row
    for n,e in [('proposal',y),('base',base),*arm.items()]: table[[n+'_along',n+'_across']]=e
    table.to_parquet(OUT/f'{mode}_defender_errors.parquet',index=False)
    for name,mask in [('all',np.ones(len(i),bool)),('late',step>=11),('21+',step>=21),('terminal',step==h[i]),('interior',step<h[i]),('early',step<=10)]:
        e0=base[mask]; rec={k:summary(e[mask]) for k,e in [('proposal',y),('base',base),*arm.items()]}
        for k,e in arm.items(): rec[k]['vs_base']=gains(e0,e[mask],game[mask],fold_row[mask])
        for kind,both in [('true_only_bound',False),('joint_bound',True)]:
            floor=bound(mask,both); base_sse=rec['base']['sse']; rec[kind]={'minimum_sse':floor,'maximum_sse_gain':base_sse-floor,'maximum_mse_gain':(base_sse-floor)/e0.size}
            assert floor<=rec['true']['sse']+1e-5
            if both: assert floor<=rec['estimated']['sse']+1e-5
        records[name]=rec
    receiver_sse=np.square((truth-proposal)[receiver[r]]).sum(); coords=truth.size
    def budget(group):
        baseline=(receiver_sse+records['all']['base']['sse'])/coords
        sse_needed=(baseline-.45**2)*coords
        return {'baseline_mse':float(baseline),'baseline_rmse':float(np.sqrt(baseline)),'total_rows':len(r),'target_sse':coords*.45**2,
                'signed_sse_gap_to_045':float(sse_needed),'required_mse_gain_per_affected_coordinate_if_positive':float(max(0,sse_needed)/(2*group['base']['rows'])),
                'receiver_rows_held_at_proposal':int(receiver[r].sum())}
    return dict(endpoints=endpoints,defender_paths=records,budget_all_defenders=budget(records['all']),budget_late_only=budget(records['late']))


def main():
    start=time.monotonic(); require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')=='8ab37bce3bc35a1680419384e991fdda5f0fd01fa8744a24ae437a5a63a2f552','Environment/protocol differs')
    a=prepare(); print('Verified raw training observations and outcomes.',flush=True)
    result={name:evaluate(a,name) for name in ['tracking','champion']}
    gap=.479033**2-.45**2
    result['published_reference_budget']={'reference_rmse':.479033,'target_rmse':.45,'required_mse_gain':gap,'required_fraction_sse_gain':gap/.479033**2,
        'reference_rows':62758,'required_sse_gain':gap*2*62758,'conditional_all_defenders_only_required_mse_gain':gap*62758/44792,
        'conditional_late_defenders_only_required_mse_gain':gap*62758/12532,'reference_defender_rows':44792,'reference_late_defender_rows':12532}
    result['receipt']={'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(HERE/'protocol.md'),'manifest_sha256':MANIFEST,'folds_sha256':sha(FOLDS),
        'weeks':list(range(1,17)),'zero_pass_length_plays':a['zero_length'],'wall_seconds':time.monotonic()-start,'artifacts':{p.name:sha(p) for p in OUT.glob('*.parquet')}}
    (HERE/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('Complete.',flush=True)

if __name__=='__main__': main()
