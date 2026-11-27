"""Fit one fractional energy head, or seal its original-field held-game predictions."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from objective import energy

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; PARENT=ROOT/'research/held_game_energy'
sys.path.insert(0,str(PARENT))
from common import (KEY,SOURCE,SceneHead,chunks,configure,folds,labels,read,require,sha,teacher,write)

PROTO='f5a15d8cefde433a3e48bf745e04496eb8c835a599f0f42d2922c0818dd8aae2'
PARENT_RESULT='bc9f7463f5423883bf7a628a5838464e9314f22ff7160a090f71cc77ae6f62a4'
OLD=ROOT/'runtime/held_game_energy/production'; RUN=ROOT/'runtime/power_energy'


def pins():
    require(sha(HERE/'protocol.md')==PROTO and sha(PARENT/'result.json')==PARENT_RESULT and
            sha(PARENT/'common.py')=='7e7e4c50ca148728abd6d7050dfd00f6c4867508256ab60b8872c29843337902','Protocol or teacher dependency changed')
    return {p.name:sha(p) for p in (HERE/'protocol.md',HERE/'objective.py',Path(__file__))}


def controls(num):
    parent=read(PARENT/'result.json'); orig=OLD/f'fold_{num}'; seal=orig/'release/seal.json'; r=read(seal)
    require(sha(seal)==parent['native_replays'][num-1]['seal_sha256'] and sha(orig/'fit/fit.json')==r['fit_sha256'] and r['fold']==num,'Wrong control fit or forecast')
    return read(orig/'fit/fit.json'),r


def fit(num,folder):
    code=pins();ref,_=controls(num); info,back,receipt=teacher(num,False);manifest,_,roster,_,_,identity,contract=info
    truth=labels(roster,manifest).set_index(KEY,verify_integrity=True); data=[]; visits=[]; frames=0
    for play,feat,base,sign in chunks(roster,manifest,back,contract):
        n=len(play.ids);h=play.horizon;keys=pd.MultiIndex.from_arrays([np.full(n*h,play.game),np.full(n*h,play.play),np.repeat(play.ids,h),np.tile(np.arange(1,h+1),n)],names=KEY)
        y=(truth.loc[keys,['x','y']].to_numpy().reshape(n,h,2)-base)*sign
        data.append((feat,y.astype('float32')));visits.append((play.game,play.play)); frames+=n*h
    require(len(data)==ref['fit_plays'] and frames==len(truth)==ref['fit_rows'] and folds.hash_json(visits)==ref['fit_play_order_sha256']
            and identity['training_games']==ref['fit_games'] and ref['held_games_excluded'] and receipt['state_sha256']==ref['source_state_sha256'],'Different fitting roster or teacher')
    del back,truth
    count=np.array([len(t[0]) for t in data]);shape=(len(count),int(count.max()));x=torch.zeros(*shape,269);y=torch.zeros(*shape,48,2);length=torch.zeros(shape,dtype=torch.long)
    for i,(fx,dy) in enumerate(data):
        n,h,_=dy.shape;x[i,:n]=torch.from_numpy(fx);y[i,:n,:h]=torch.from_numpy(dy);length[i,:n]=h
    del data
    torch.manual_seed(37);rng=np.random.default_rng(37);head=SceneHead();init=hashlib.sha256(b''.join(t.numpy().tobytes() for t in head.state_dict().values())).hexdigest()
    orders=hashlib.sha256();opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001); history=[]
    for epoch in range(8):
        perm=rng.permutation(len(count));orders.update(perm.tobytes());seen=updates=0;total=0.
        for start in range(0,len(perm),64):
            ix=perm[start:start+64];width=int(count[ix].max());paths,logits,mask=head(x[ix,:width],length[ix,:width])
            v=energy(paths,logits,y[ix,:width,:mask.shape[2]],mask);require(v.isfinite(),'Nonfinite fractional energy')
            opt.zero_grad(set_to_none=True);v.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step()
            rows=int(mask.sum());seen+=rows;updates+=1;total+=v.item()*rows
        require(seen==frames,'Training exposure mismatch');history.append(dict(rows=seen,updates=updates,objective=total/seen))
        print(f'fold {num}, pass {epoch+1}/8, {seen} rows, {updates} updates',flush=True)
    identity_fields=dict(initial_sha256=init,orders_sha256=orders.hexdigest(),parameters=sum(t.numel() for t in head.parameters()),updates=sum(e['updates'] for e in history))
    for control in ref['heads'].values():require(all(control[k]==v for k,v in identity_fields.items()),'Unmatched fit initialization/order/budget')
    fp=folder/'head.pt';torch.save(dict(state_dict=head.state_dict(),fold=num,protocol=PROTO,teacher=receipt['state_sha256'],normalization=contract['contract_sha256']),fp)
    write(folder/'fit.json',dict(**identity_fields,code=code,history=history,fold=num,fit_games=identity['training_games'],fit_plays=len(count),fit_rows=frames,
                                 head_sha256=sha(fp),teacher_sha256=receipt['state_sha256'],control_fit_sha256=sha(OLD/f'fold_{num}/fit/fit.json')))


@torch.inference_mode()
def forecast(num,folder):
    code=pins();record=read(folder/'fit.json'); info,back,rec=teacher(num,False);manifest,_,_,roster,_,identity,contract=info
    require(record['code']==code and record['fold']==num and record['teacher_sha256']==rec['state_sha256'] and record['fit_games']==identity['training_games'] and
            record['head_sha256']==sha(folder/'head.pt'),'Unbound fitted head'); fitsha=sha(folder/'fit.json');ck=torch.load(folder/'head.pt',map_location='cpu',weights_only=True)
    require((ck['fold'],ck['protocol'],ck['normalization'],ck['teacher'])==(num,PROTO,contract['contract_sha256'],rec['state_sha256']),'Wrong head');head=SceneHead().eval();head.load_state_dict(ck['state_dict'])
    dest=folder/'release';dest.mkdir();sys.path.insert(0,str(ROOT/'research/episodic_release_adapter'));from predict import seal
    allowed=[folds.RAW/f'input_2023_w{w:02d}.csv' for w in roster.week.unique()]
    abi=seal(allowed+[SOURCE,dest,Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')])
    for forbidden in (folds.RAW/'output_2023_w01.csv',folds.CACHE/'data.pkl',folds.RAW/'input_2023_w17.csv'):
        try:
            with forbidden.open('rb') as f:f.read(1)
        except PermissionError:continue
        raise RuntimeError('Scoring information readable during forecasting')
    pieces=[]; offsets=[]; scene_weights=[];batch=[]
    def emit():
        width=max(len(p.ids) for p,_,_,_ in batch);xx=torch.zeros(len(batch),width,269);ll=torch.zeros(len(batch),width,dtype=torch.long)
        for j,(p,feat,_,_) in enumerate(batch): n=len(p.ids);xx[j,:n]=torch.from_numpy(feat);ll[j,:n]=p.horizon
        paths,logit,_=head(xx,ll); weights=logit.double().softmax(1).numpy();atoms=paths.numpy()
        for j,(p,_,xy,sign) in enumerate(batch):
            n=len(p.ids);h=p.horizon;base=xy.reshape(-1,2);d=sign*atoms[j,:,:n,:h].reshape(4,-1,2).transpose(1,0,2);w=weights[j]
            pred=base+np.einsum('k,rkd->rd',w,d)
            pieces.append(pd.DataFrame(dict(game_id=p.game,play_id=p.play,nfl_id=np.repeat(p.ids,h),frame_id=np.tile(np.arange(1,h+1),n),
                week=p.week,fold=num,player_role=np.repeat(p.roles,h),native_x=base[:,0],native_y=base[:,1],power_x=pred[:,0],power_y=pred[:,1])))
            offsets.append(d);scene_weights.append([p.game,p.play,*w])
        batch.clear()
    for play in chunks(roster,manifest,back,contract):
        batch.append(play)
        if len(batch)==64:emit()
    if batch:emit()
    f=pd.concat(pieces,ignore_index=True).sort_values(KEY);order=f.index.to_numpy();f=f.reset_index(drop=True)
    require(len(f)==rec['rows'] and folds.key_hash(f)==rec['prediction_keys_sha256'] and len(scene_weights)==len(roster),'Incomplete held release')
    f.to_parquet(dest/'points.parquet',index=False);np.savez_compressed(dest/'law.npz',offsets=np.concatenate(offsets)[order],scene=np.asarray(scene_weights,dtype=np.float64))
    write(dest/'seal.json',dict(fold=num,fit_sha256=fitsha,held_games=identity['held_out_games'],rows=len(f),key_sha256=rec['prediction_keys_sha256'],landlock_abi=abi,
                                files={n:sha(dest/n) for n in ('points.parquet','law.npz')}));print(f'Sealed fold {num}, {len(f)} original rows',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('action',choices=['fit','forecast']);cli.add_argument('fold',type=int,choices=[1,2,3]);args=cli.parse_args();configure()
    folder=RUN/f'fold_{args.fold}'
    if args.action=='fit': folder.mkdir(parents=True,exist_ok=False);fit(args.fold,folder)
    else: forecast(args.fold,folder)
