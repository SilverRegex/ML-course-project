"""Fit complement-only heads or publish inference-only held-game forecasts, one fold at a time."""
import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from common import (HERE,ROOT,RUN,ARMS,KEY,FROZEN,BASE,CROSS,SceneHead,objective,sha,require,write,read,folds,configure,
                    memberships,labels,chunks,teacher,verified_merge,weekly)


def preflight():
    manifest,train=folds.inputs();raw=folds.raw_rows(train,manifest,folds.RAW);releases=[]
    for w,grp in train.groupby('week'):
        observed=weekly('input',w,grp,manifest);p=observed.loc[observed.player_to_predict,KEY[:3]+['num_frames_output']].drop_duplicates()
        require(not p.duplicated(KEY[:3]).any(),'Variable request horizon');hs=p.num_frames_output.to_numpy();frames=p.iloc[np.repeat(np.arange(len(p)),hs)][KEY[:3]].reset_index(drop=True)
        frames['frame_id']=np.arange(len(frames))-np.repeat(np.cumsum(hs)-hs,hs)+1;releases.append(frames.assign(week=int(w)))
    requested=pd.concat(releases).sort_values(KEY,ignore_index=True);pd.testing.assert_frame_equal(requested,raw,check_exact=True)
    parts=[];held_once=[]
    for num in (1,2,3):
        _,plan,fit,hold,_,id_,contract=memberships(num);f=plan['folds'][num-1];a=raw[raw.game_id.isin(id_['training_games'])];b=raw[raw.game_id.isin(id_['held_out_games'])]
        require(len(b)==f['held_out_rows'] and folds.key_hash(b)==f['held_out_keys_sha256'] and len(a)+len(b)==498849,'Raw fold membership mismatch');held_once.extend(id_['held_out_games'])
        parts.append(dict(fold=num,fit_games=fit.game_id.nunique(),held_games=hold.game_id.nunique(),fit_plays=len(fit),held_plays=len(hold),fit_rows=len(a),held_rows=len(b),fit_key_hash=folds.key_hash(a),held_key_hash=folds.key_hash(b),normalization_sha256=contract['contract_sha256'],identity_sha256=folds.hash_json(id_)))
    require(len(held_once)==len(set(held_once))==240 and folds.key_hash(requested)==plan['cohort_forecast_keys_sha256'],'Unexpected pooled held cohort')
    write(HERE/'preflight.json',dict(protocol_sha256=FROZEN,fit_and_held_raw_keys_verified=True,folds=parts,raw_rows=len(raw),weeks=list(range(1,17)),cohort_sha256=folds.key_hash(raw)))
    print('Full input-derived keys and all three fit/held memberships verified.',flush=True)


def fit(num,out,smoke):
    start=time.monotonic();info,model,rec=teacher(num,smoke);manifest,plan,roster,held,_,id_,contract=info
    truth=labels(roster,manifest).set_index(KEY,verify_integrity=True);inputs=[];visit=[];counts=[];lengths=[];errors=[]
    for p,x,native,sign in chunks(roster,manifest,model,contract):
        h=p.horizon;n=len(p.ids);keys=pd.MultiIndex.from_arrays([np.full(n*h,p.game),np.full(n*h,p.play),np.repeat(p.ids,h),np.tile(np.arange(1,h+1),n)],names=KEY)
        target=truth.loc[keys,['x','y']].to_numpy().reshape(n,h,2);err=np.zeros((n,48,2),np.float32);err[:,:h]=((target-native)*sign).astype(np.float32)
        inputs.append(x);counts.append(n);lengths.extend([h]*n);errors.append(err);visit.append((p.game,p.play))
    require(set(visit)==set(map(tuple,roster[KEY[:2]].astype(int).to_numpy())) and len(visit)==len(set(visit)) and sum(lengths)==len(truth),'Training extraction incomplete')
    count=torch.tensor(counts);plays=torch.repeat_interleave(torch.arange(len(count)),count);slot=torch.arange(len(plays))-(count.cumsum(0)-count)[plays];shape=(len(count),int(count.max()));x=torch.zeros(*shape,269);y=torch.zeros(*shape,48,2);length=torch.zeros(shape,dtype=torch.long)
    x[plays,slot]=torch.from_numpy(np.concatenate(inputs));y[plays,slot]=torch.from_numpy(np.concatenate(errors));length[plays,slot]=torch.tensor(lengths);del inputs,errors,model,truth
    epochs=1 if smoke else 8;fits={};out.mkdir(parents=True,exist_ok=True)
    for arm in ARMS:
        torch.manual_seed(37);rng=np.random.default_rng(37);head=SceneHead();initial=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in head.state_dict().values())).hexdigest();orders=hashlib.sha256();opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001);history=[]
        for epoch in range(epochs):
            order=rng.permutation(len(count));orders.update(order.tobytes());rows=0;total=0.;updates=0
            for low in range(0,len(order),64):
                ix=order[low:low+64];width=int(count[ix].max());paths,logits,mask=head(x[ix,:width],length[ix,:width]);loss=objective(arm,paths,logits,y[ix,:width,:mask.shape[2]],mask)
                require(torch.isfinite(loss),'Nonfinite fit loss');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step();size=int(mask.sum());rows+=size;total+=size*loss.item();updates+=1
            require(rows==sum(lengths) and updates==math.ceil(len(count)/64),'Incomplete fit pass');history.append(dict(rows=rows,updates=updates,objective=total/rows));print(f'fold {num} {arm} pass {epoch+1}/{epochs} loss {total/rows:.6f}',flush=True)
        path=out/(arm+'.pt');torch.save(dict(arm=arm,fold=num,smoke=smoke,teacher=rec['state_sha256'],normalization=contract['contract_sha256'],protocol=FROZEN,state_dict=head.state_dict()),path)
        fits[arm]=dict(sha256=sha(path),parameters=sum(p.numel() for p in head.parameters()),initial_sha256=initial,orders_sha256=orders.hexdigest(),epochs=history,updates=sum(r['updates'] for r in history))
    for k in ('parameters','initial_sha256','orders_sha256','updates'):require(fits[ARMS[0]][k]==fits[ARMS[1]][k],'Unmatched heads')
    write(out/'fit.json',dict(fold=num,protocol=FROZEN,smoke=smoke,source_state_sha256=rec['state_sha256'],normalization=contract['contract_sha256'],fit_games=id_['training_games'],fit_plays=len(count),fit_rows=sum(lengths),fit_play_order_sha256=folds.hash_json(visit),held_games_excluded=set(id_['held_out_games']).isdisjoint(id_['training_games']),heads=fits,seconds=time.monotonic()-start))


@torch.inference_mode()
def forecast(num,out,fitdir,smoke):
    tick=time.monotonic();info,model,rec=teacher(num,smoke);manifest,plan,fitr,roster,_,id_,contract=info;record=read(fitdir/'fit.json');require((record['fold'],record['smoke'],record['protocol'],record['source_state_sha256'],record['normalization'])==(num,smoke,FROZEN,rec['state_sha256'],contract['contract_sha256']) and record['fit_games']==id_['training_games'],'Cross-fold fit contamination')
    heads={};out.mkdir(parents=True,exist_ok=True)
    for arm in ARMS:
        path=fitdir/(arm+'.pt');require(sha(path)==record['heads'][arm]['sha256'],'Wrong saved head');ck=torch.load(path,weights_only=True,map_location='cpu');require((ck['arm'],ck['fold'],ck['smoke'],ck['teacher'],ck['normalization'],ck['protocol'])==(arm,num,smoke,rec['state_sha256'],contract['contract_sha256'],FROZEN),'Head identity mismatch');heads[arm]=SceneHead().eval();heads[arm].load_state_dict(ck['state_dict'],strict=True)
    from common import sys,SOURCE
    sys.path.insert(0,str(ROOT/'research/episodic_release_adapter'));from predict import seal
    paths=[folds.RAW/f'input_2023_w{w:02d}.csv' for w in roster.week.unique()];allow=paths+[SOURCE,out,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')];fit_sha=sha(fitdir/'fit.json');abi=seal(allow)
    for blocked in (folds.RAW/'output_2023_w01.csv',folds.CACHE/'data.pkl',folds.RAW/'input_2023_w17.csv'):
        try:
            with blocked.open('rb') as f:f.read(1)
        except PermissionError:pass
        else:raise ValueError('Scoring data readable during held forecast')
    frames=[];weights=[];offsets={a:[] for a in ARMS};buffer=[]
    def emit():
        width=max(len(p.ids) for p,_,_,_ in buffer);x=torch.zeros(len(buffer),width,269);length=torch.zeros(len(buffer),width,dtype=torch.long)
        for j,(p,feat,_,_) in enumerate(buffer):n=len(p.ids);x[j,:n]=torch.from_numpy(feat);length[j,:n]=p.horizon
        atoms={};probs={}
        for arm,head in heads.items():
            d,logit,_=head(x,length);atoms[arm]=d.numpy();probs[arm]=logit.double().softmax(-1).numpy()
        for j,(p,feat,xy,sign) in enumerate(buffer):
            h=p.horizon;n=len(p.ids);native=xy.reshape(-1,2);row=dict(game_id=p.game,play_id=p.play,nfl_id=np.repeat(p.ids,h),frame_id=np.tile(np.arange(1,h+1),n),fold=num,week=p.week,player_role=np.repeat(p.roles,h),native_x=native[:,0],native_y=native[:,1]);pr=dict(game_id=p.game,play_id=p.play)
            for arm in ARMS:
                z=sign*atoms[arm][j,:,:n,:h].reshape(4,-1,2).transpose(1,0,2);offsets[arm].append(z);w=probs[arm][j];point=native+np.einsum('k,rkd->rd',w,z);row[arm+'_x'],row[arm+'_y']=point.T
                for k in range(4):pr[f'{arm}_{k}']=w[k]
            frames.append(pd.DataFrame(row));weights.append(pr)
        buffer.clear()
    for t in chunks(roster,manifest,model,contract):
        buffer.append(t)
        if len(buffer)==64:emit()
    if buffer:emit()
    frame=pd.concat(frames,ignore_index=True).sort_values(KEY);order=frame.index.to_numpy();frame=frame.reset_index(drop=True)
    require(len(frame)==rec['rows'] and folds.key_hash(frame)==rec['prediction_keys_sha256'] and len(weights)==len(roster),'Incomplete held fold')
    frame.to_parquet(out/'predictions.parquet',index=False);pd.DataFrame(weights).sort_values(KEY[:2]).to_parquet(out/'probabilities.parquet',index=False)
    np.savez_compressed(out/'offsets.npz',**{a:np.concatenate(parts)[order] for a,parts in offsets.items()})
    names=('predictions.parquet','probabilities.parquet','offsets.npz');hashes={n:sha(out/n) for n in names}
    for n in names:(out/n).chmod(0o444)
    write(out/'seal.json',dict(fold=num,smoke=smoke,fit_sha256=fit_sha,protocol=FROZEN,rows=len(frame),plays=len(weights),held_games=id_['held_out_games'],key_sha256=folds.key_hash(frame),files=hashes,landlock_abi=abi,source_state_sha256=rec['state_sha256'],seconds=time.monotonic()-tick));print('Sealed',num,len(frame),'held requests',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['preflight','fit','forecast']);parser.add_argument('--fold',type=int,choices=[1,2,3]);parser.add_argument('--smoke',action='store_true');parser.add_argument('--out',type=Path);parser.add_argument('--fitdir',type=Path);a=parser.parse_args();configure()
    if a.action=='preflight':preflight()
    elif a.action=='fit':fit(a.fold,a.out,a.smoke)
    else:forecast(a.fold,a.out,a.fitdir,a.smoke)
