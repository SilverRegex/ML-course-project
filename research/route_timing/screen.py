"""Run prespecified game-excluded timing screen and conditionally admit a development evaluation."""
from dataclasses import dataclass
import json
import time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rebuild import HERE,OUT,ROOT,PROTOCOL,KEY,PLAY,TRACK,TRAIN,TRAIN_HASH,prior,configure,check,sha,put
from warp import GRID,clock,retime,fit_ridge,choose,shuffled
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap,pooled_rmse


@dataclass
class Curves:
    xy:np.ndarray
    keys:np.ndarray
    h:np.ndarray
    defender:np.ndarray
    tr:np.ndarray
    step:np.ndarray
    starts:np.ndarray
    eligible:np.ndarray
    x:np.ndarray
    norm:np.ndarray
    packed:np.ndarray


def load(split):
    training=split=='training'; rec=json.loads((HERE/'extraction.json').read_text());check(rec['protocol_sha256']==PROTOCOL,'Wrong parent receipt')
    if training:
        xyfile=OUT/'training_parent.npy';check(sha(xyfile)==rec['proposal_sha256'],'Parent changed'); xy=np.load(xyfile)
        cache=TRAIN; required=TRAIN_HASH
    else:
        cache=ROOT/'runtime/late_defender_specialist/validation.npz';required='cbb6704128af35964e6f4f7037059bb8b5d402afeae9190d9615f85aab2cff3f'
    check(sha(cache)==required,'Wrong release cache')
    with np.load(cache) as f:
        h=f['h']; keys=f['keys'];defender=f['defender']; x=f['x']
        if not training: xy=f['xy']
    starts=np.r_[0,np.cumsum(h)];tr=np.repeat(np.arange(len(h)),h);step=np.arange(len(tr))-starts[tr]+1
    check(len(xy)==len(tr) and np.isfinite(xy).all() and x.shape==(len(h),292),'Wrong input layout')
    packed=np.zeros((len(h),48,2));packed[tr,step-1]=xy; idx=np.flatnonzero(defender & (h>10));extra=np.zeros((len(idx),4));norm=np.empty((len(idx),len(GRID)))
    for H in np.unique(h[idx]):
        sub=np.flatnonzero(h[idx]==H);p=packed[idx[sub],:H];v=np.linalg.norm(np.diff(p[:,9:],axis=1),axis=-1)*10
        extra[sub]=np.column_stack((np.full(len(sub),np.log1p(H-10)),v.mean(1),v[:,-1],v[:,-1]-v.mean(1)))
        for k,pair in enumerate(GRID):norm[sub,k]=np.square(retime(p,pair)-p[:,10:]).sum((1,2))
    return Curves(xy,keys,h,defender,tr,step,starts,idx,np.column_stack((x[idx].astype(float),extra)),norm,packed)


def native_truth(c,split):
    roster,hashes=prior.parent.roster(split);pieces=[]
    for w,g in roster.groupby('week'):
        f=prior.parent.raw_table('output',w,g,hashes);pieces.append(f)
    joined=pd.concat(pieces,ignore_index=True).set_index(KEY,verify_integrity=True)
    keys=pd.MultiIndex.from_arrays([*(c.keys[c.tr,j] for j in range(3)),c.step],names=KEY)
    check(len(joined)==len(keys) and keys.is_unique and keys.isin(joined.index).all(),'Raw keys differ')
    y=joined.reindex(keys)[['x','y']].to_numpy();check(np.isfinite(y).all(),'Nonfinite raw coordinates')
    if split=='training':
        with np.load(TRAIN) as f:ref=f['target'];sign=f['sign']
        delta=float(np.abs((y-c.xy)*sign[c.tr,None]-ref).max());check(delta<2e-5,'Keyed training residual mismatch')
    return y


def hindsight(c,y):
    n=len(c.eligible);target=np.zeros_like(c.packed);target[c.tr,c.step-1]=y;potential=np.zeros((n,len(GRID)));no_ext=np.zeros_like(potential)
    for H in np.unique(c.h[c.eligible]):
        ix=np.flatnonzero(c.h[c.eligible]==H);rows=c.eligible[ix];p=c.packed[rows,:H];valid=p[:,10:];err=target[rows,10:H]-valid
        for k,pair in enumerate(GRID):
            change=retime(p,pair)-valid;potential[ix,k]=(change*err).sum((1,2))
            d=retime(p,pair,False)-valid;no_ext[ix,k]=2*(d*err).sum((1,2))-np.square(d).sum((1,2))
    gains=2*potential-c.norm; endfixed=np.isclose(GRID.sum(1),0,atol=1e-12)
    oracle={'oracle':gains.argmax(1),'oracle_clamped':no_ext.argmax(1),'oracle_fixed_endpoint':np.where(endfixed,gains,-np.inf).argmax(1)}
    return np.divide(potential,np.sqrt(c.norm),where=c.norm>0,out=np.zeros_like(potential)),oracle


def apply(c,choice,extend=True):
    out=c.xy.copy();h=c.h[c.eligible]
    for H in np.unique(h):
        for k in np.unique(choice[h==H]):
            if k==0:continue
            ix=c.eligible[(h==H)&(choice==k)]; p=c.packed[ix,:H]; positions=c.starts[ix,None]+np.arange(10,H)[None,:]
            out[positions]=retime(p,GRID[k],extend)
    late=c.defender[c.tr]&(c.step>10);check(np.array_equal(out[~late].view('uint64'),c.xy[~late].view('uint64')),'Fallback mismatch')
    return out


def crossfit(c,targets):
    gids=c.keys[:,0]; games=np.unique(gids);check(len(games)==240,'Training games')
    folds={int(g):i%5 for i,g in enumerate(np.random.default_rng(911).permutation(games))};fold=np.array([folds[g] for g in gids[c.eligible]])
    pred=np.full(len(fold),-1); shuf=pred.copy();records=[];coverage=np.zeros(len(fold),int)
    for k in range(5):
        test=fold==k;train=~test; tg=np.unique(gids[c.eligible][test]);fg=np.unique(gids[c.eligible][train]);check(not np.intersect1d(tg,fg).size and len(tg)==48,'Fold overlap or incomplete test games')
        model=fit_ridge(c.x[train],targets[train]);pred[test]=choose(c.x[test],c.norm[test],model);shuf[test]=shuffled(pred[test],c.h[c.eligible[test]],912+k);coverage[test]+=1
        records.append(dict(fold=k,held_games=list(map(int,tg)),fit_games=len(fg),fit_tracks=int(train.sum()),held_tracks=int(test.sum())))
    check(np.all(coverage==1) and (shuf>=0).all() and (pred>=0).all(),'Missing out-of-fold choices')
    return pred,shuf,folds,records


def score(c,y,choices,split):
    actual={'identity':c.xy};actual.update({k:apply(c,v,k!='oracle_clamped') for k,v in choices.items()})
    errors={k:np.square(v-y).sum(1) for k,v in actual.items()};gid=c.keys[c.tr,0];late=c.defender[c.tr]&(c.step>10);ep=c.step==c.h[c.tr]
    masks={'all':np.ones(len(y),bool),'late_defenders':late,'all_endpoints':ep,'eligible_defender_endpoints':late&ep}
    totals={};pairs=[('oracle','identity'),('oracle_clamped','identity'),('oracle_fixed_endpoint','identity'),('learned','identity'),('learned','shuffled'),('shuffled','identity'),('oracle','oracle_clamped')]
    summaries=[];baseline=float(errors['identity'].sum());needed=baseline-2*len(y)*.45**2
    for label,mask in masks.items():
        count=int(mask.sum());games=gid[mask]; grouped=pd.DataFrame({'game_id':games,'rows':1,**{k+'_sse':e[mask] for k,e in errors.items()}}).groupby('game_id',sort=True).sum()
        summaries.append(grouped.assign(subset=label).reset_index());outside=baseline-errors['identity'][mask].sum(); allowance=2*len(y)*.45**2-outside
        native=float(errors['identity'][mask].sum());total={k:pooled_rmse(e[mask]) for k,e in errors.items()}
        record=dict(rows=count,games=len(grouped),rmse_yards=total,identity_sse=native,target_sse_reduction_needed_global_yards2=float(needed),
                    fixed_outside_rmse_floor=math_sqrt(outside/(2*len(y))),required_subset_rmse_to_hit_045=float(np.sqrt(allowance/(2*count))) if allowance>=0 else None,
                    fraction_subset_sse_reduction_needed=float(needed/native),paired={},changes={})
        for a,b in pairs:
            boot=paired_game_bootstrap(errors[a][mask],errors[b][mask],games,resamples=2000,seed=0); d=grouped[b+'_sse']-grouped[a+'_sse'];boot.update(wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()));record['paired'][a+'_over_'+b]=boot
        for a,e in errors.items():
            delta=native-e[mask].sum();record['changes'][a]=dict(sse_yards2=float(e[mask].sum()),sse_reduction_yards2=float(delta),fraction_slice_removed=float(delta/native),signed_fraction_global_gap_closed=float(delta/needed) if needed>0 else None)
        totals[label]=record
    gs=HERE/(split+'_games.csv');pd.concat(summaries,ignore_index=True).to_csv(gs,index=False,float_format='%.17g')
    return totals,errors,actual


def math_sqrt(x):return float(np.sqrt(max(x,0)))


def frequencies(c,choices):
    h=c.h[c.eligible];result={}
    for arm,selected in choices.items():
        counts=np.bincount(selected,minlength=len(GRID));beyond=0
        for H in np.unique(h):
            for ix in np.flatnonzero(np.bincount(selected[h==H],minlength=25)):
                if arm!='oracle_clamped' and clock(H,GRID[ix])[-1]>H+1e-10:beyond+=int(np.sum((h==H)&(selected==ix)))
        result[arm]=dict(counts_in_grid_order=counts.tolist(),identity_tracks=int(counts[0]),endpoint_extended_tracks=beyond)
    return result


def save_rows(c,choices,actual,y,split,folds=None):
    # Full-key, compact representation: store coordinates only once for each
    # predictor; parent and all alternatives are bitwise equal outside the late slice.
    late=c.defender[c.tr]&(c.step>10); frame=pd.DataFrame(c.keys[c.tr],columns=TRACK);frame['frame_id']=c.step.astype('int16');frame['defender']=c.defender[c.tr];frame['horizon']=c.h[c.tr].astype('int16')
    frame[['identity_x','identity_y']]=c.xy;frame[['x','y']]=y
    for name in choices:frame.loc[late,[name+'_x',name+'_y']]=actual[name][late]
    if folds:frame['held_fold']=frame.game_id.map(folds).astype('int8')
    predfile=OUT/(split+'_rows.parquet');frame.to_parquet(predfile,index=False,compression='zstd'); tracks=pd.DataFrame(c.keys[c.eligible],columns=TRACK);tracks['horizon']=c.h[c.eligible]
    for k,v in choices.items():tracks[k]=v.astype(np.int8)
    tracks.to_parquet(OUT/(split+'_choices.parquet'),index=False,compression='zstd');return sha(predfile)


def main():
    configure();start=time.monotonic();c=load('training'); y=native_truth(c,'training');targets,oracle=hindsight(c,y)
    learned,shuf,folds,records=crossfit(c,targets);choice=dict(learned=learned,shuffled=shuf,**oracle)
    result,err,xy=score(c,y,choice,'training');foldrow=np.array([folds[g] for g in c.keys[c.tr,0]]); wins=0
    for item in records:
        selected=foldrow==item['fold']; z={k:pooled_rmse(v[selected]) for k,v in err.items()};gain=z['identity']-z['learned'];wins+=int(gain>0);item.update(rows=int(selected.sum()),rmse_yards=z,gain_yards=gain)
    intervals=result['all']['paired'];passed=bool(wins>=4 and all(intervals['learned_over_'+k]['ci95_low_yards']>0 for k in ('identity','shuffled')))
    psha=save_rows(c,choice,xy,y,'training',folds)
    train_meta=dict(protocol_sha256=PROTOCOL,script_sha256=sha(Path(__file__)),warp_code_sha256=sha(HERE/'warp.py'),checksums= json.loads((HERE/'extraction.json').read_text()),
                    eligible_tracks=len(c.eligible),tracks=len(c.h),plays=len(np.unique(c.keys[:,:2],axis=0)),games=len(folds),folders=records,estimator_features=c.x.shape[1],
                    grid_pairs=GRID.tolist(),counts=frequencies(c,choice),scores=result,positive_folds=wins,prospective_gate=passed,rows_sha256=psha,elapsed_screen_seconds=time.monotonic()-start)
    put(HERE/'training_result.json',train_meta);print('TRAIN',json.dumps(dict(gate=passed,rmse=result['all']['rmse_yards'],fold_wins=wins,learned_vs_identity=intervals['learned_over_identity'],learned_vs_shuffle=intervals['learned_over_shuffled'])),flush=True)
    if not passed:return
    model=fit_ridge(c.x,targets);dev=load('validation');pred=choose(dev.x,dev.norm,model);shuffle=shuffled(pred,dev.h[dev.eligible],917)
    frame=pd.DataFrame(dev.keys[dev.tr],columns=TRACK);frame['frame_id']=dev.step
    for name,v in [('identity',dev.xy),('learned',apply(dev,pred)),('shuffled',apply(dev,shuffle))]:frame[[name+'_x',name+'_y']]=v
    dest=OUT/'development_sealed.parquet';frame.to_parquet(dest,index=False,compression='zstd');put(OUT/'dev_forecast_receipt.json',dict(sha256=sha(dest),training_report_sha256=sha(HERE/'training_result.json')))
    gt=native_truth(dev,'validation');_,oracles=hindsight(dev,gt);cs=dict(learned=pred,shuffled=shuffle,**oracles);met,_,preds=score(dev,gt,cs,'development');ds=save_rows(dev,cs,preds,gt,'development')
    put(HERE/'development_result.json',dict(scores=met,counts=frequencies(dev,cs),rows_sha256=ds,receipt_sha256=sha(OUT/'dev_forecast_receipt.json')))

if __name__=='__main__':main()
