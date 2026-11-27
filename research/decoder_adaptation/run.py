"""Fixed-budget continuation of just the trajectory decoder; one CPU process per arm."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from fold_shared_readout import sha
from nfl_champion import ChampionModel
from nfl_robust_losses import temporal_huber_loss
from nfl_leading_dataset import LeadingPlayDataset,leading_collate
from nfl_reference_predict import _load_reference
from evaluate_discovery_final import load_inputs,read_raw
from train_leading import evaluate
from analyze_leading import KEYS,pooled_rmse,squared_errors
import fit_leading_normalization as norm

CK='940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'

class PairedDataset(LeadingPlayDataset):
    def __init__(self,*args,actual_origin,**kwargs):
        super().__init__(*args,**kwargs)
        original=self.source.__frame_shift__
        def choose(history,future):
            h,y,k=original(history,future);self.candidate_shift=int(k)
            if actual_origin:
                self.source.last_forecast_shift=0
                return history,future,0
            return h,y,k
        self.source.__frame_shift__=choose

    def __getitem__(self,i):
        self.candidate_shift=None
        s=super().__getitem__(i)
        if self.candidate_shift is None:raise ValueError('Did not exercise original forecast-origin selector')
        s['candidate_shift']=torch.tensor(self.candidate_shift);return s


def context(model,b):
    dynamic=b['dynamic']; static=b['static']; bs,p=static.shape[:2]
    with torch.no_grad():
        d=model.sequence_stem(dynamic.permute(0,1,3,2).reshape(bs*p,10,20))
        s=model.feature_stem(static.reshape(bs*p,12,1)); m=model.merge_layer(torch.cat((d[:,:,-1:],s),1))
        return model.encoder(m.reshape(bs,p,256).contiguous(),key_padding_mask=~b['player_mask'])


def packed_mean(model,state,selected):
    x=model.pred_sequence_layer(state[selected].unsqueeze(-1)).reshape(-1,32,48)
    return model.head.head_mu(model.head.model(x)).transpose(1,2)


def run(a):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or a.output.exists() or sha(a.checkpoint)!=CK:raise ValueError('Require fresh CPU experiment and verified source')
    a.output.mkdir(parents=True);torch.set_num_threads(a.threads);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    if a.loss=='huber' and a.arm!='mixed':raise ValueError('Only the matching mixed Huber arm is prespecified')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cond=ck['conditions'];c,n=load_inputs(ROOT/'data/cache/leading_reference',cond,norm);ref,cfg=_load_reference(norm.SOURCE);ref=norm.apply_normalization(ref,n)
    model=ChampionModel().eval();model.load_state_dict(ck['state_dict']);model.requires_grad_(False)
    for block in (model.pred_sequence_layer,model.head.model,model.head.head_mu):block.requires_grad_(True)
    params={k:v for k,v in model.named_parameters() if v.requires_grad}; ema={k:v.detach().clone() for k,v in params.items()}
    opt=torch.optim.AdamW(params.values(),lr=.0001,weight_decay=.0001)
    ds=PairedDataset(ref,cfg,c['training'],c['data'],train=True,seed=0,actual_origin=a.arm=='true');val=c['validation'];h=[];started=time.monotonic();updates=0;parity=None
    if len(ds)!=12544 or set(c['training'].week)!=set(range(1,17)):raise ValueError('Wrong training split')
    for epoch in (121,122,123):
        ds.epoch=epoch;order=np.random.default_rng(20261127+epoch).permutation(len(ds));dl=torch.utils.data.DataLoader(ds,batch_size=64,sampler=order.tolist(),num_workers=2,collate_fn=leading_collate)
        candidate=hashlib.sha256(); applied=hashlib.sha256(); axes=hashlib.sha256(); positive=0;rows=0;total=0.
        for it,b in enumerate(dl):
            indices=b['index'];cand=b['candidate_shift'];actual=b['forecast_shift'];valid=b['target_mask'];targets=valid.any(-1)
            if not torch.equal(actual,torch.zeros_like(cand) if a.arm=='true' else cand):raise ValueError('Shift not consistent with arm')
            if not np.array_equal(indices.numpy(),order[it*64:(it+1)*64]):raise ValueError('Unexpected minibatch order')
            candidate.update(cand.numpy().tobytes());applied.update(actual.numpy().tobytes());axes.update(b['field_axes'].numpy().round(5).tobytes());positive+=int((cand>0).sum());
            opt.zero_grad(set_to_none=True);pred=packed_mean(model,context(model,b),targets)
            if parity is None:
                with torch.no_grad():full=model({k:b[k] for k in ('static','dynamic','player_mask')})['mean'];parity=float((pred.detach()-full[targets]).abs().max())
                if parity>1e-5:raise ValueError(f'Packed head replay discrepancy {parity}')
            mask=valid[targets];e=(pred[mask]-b['target'][targets][mask])*b['target_std'];loss=e.square().mean() if a.loss=='mse' else temporal_huber_loss(
                pred.unsqueeze(0),b['target'][targets].unsqueeze(0),mask.unsqueeze(0),b['target_mean'],b['target_std'],delta_yards=.5,time_decay=.03)
            if not torch.isfinite(loss):raise ValueError('Nonfinite MSE')
            loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for k,v in params.items():ema[k].lerp_(v,.01)
            rows+=int(mask.sum());total+=float(e.detach().square().sum());updates+=1
            if it%50==0:print(a.arm,epoch,it+1,'of',len(dl),'seconds',round(time.monotonic()-started,1),flush=True)
        if rows<498849 or (a.arm=='true' and rows!=498849) or not 0<positive<len(ds):raise ValueError('Unexpected training exposure')
        h.append(dict(pass_number=epoch,order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),candidate_shift_sha256=candidate.hexdigest(),actual_shift_sha256=applied.hexdigest(),field_axes_rounded_sha256=axes.hexdigest(),candidate_positives=positive,target_rows=rows,train_coordinate_mse=total/(2*rows)))
        print(h[-1],flush=True)
    with torch.no_grad():
        for k,v in params.items():v.copy_(ema[k])
    state=model.state_dict();changed={k for k,v in state.items() if not torch.equal(v,ck['state_dict'][k])}
    if updates!=588 or not changed<=params.keys() or not changed:raise ValueError('Changed frozen state or incomplete training')
    dest=a.output/'model.pt';torch.save(dict(model='champion',state_dict=state,normalization=n,source_sha256=CK,adaptation=a.arm,loss=a.loss),dest)
    m=ChampionModel().eval();m.load_state_dict(torch.load(dest,weights_only=True,map_location='cpu')['state_dict']);vd=LeadingPlayDataset(ref,cfg,val,c['data']);score,frame=evaluate(m,torch.utils.data.DataLoader(vd,batch_size=64,num_workers=2,collate_fn=leading_collate),vd,torch.device('cpu'))
    for k in KEYS:frame[k]=frame[k].astype('int64')
    f=frame.sort_values(KEYS).reset_index(drop=True);raw,raw_hashes=read_raw(ROOT/'data/raw/train',val,cond['cache_manifest']['dataset_files'],False)
    if len(f)!=62758 or not raw[KEYS].equals(f[KEYS]) or not np.array_equal(raw[['x','y']],f[['x','y']]):raise ValueError('Incomplete raw request/label parity')
    err=squared_errors(f[['pred_x','pred_y']].to_numpy()-raw[['x','y']].to_numpy());rmse=pooled_rmse(err)
    if abs(rmse-score)>1e-12:raise ValueError('Raw replay mismatch')
    predfile=a.output/'predictions.parquet';f.to_parquet(predfile,index=False);result=dict(arm=a.arm,loss=a.loss,protocol='db9d8cc' if a.loss=='huber' else 'e3b30e8',source_sha256=CK,script_sha256=sha(Path(__file__)),head_parity_max=parity,optimizer_updates=updates,changed_tensors=sorted(changed),total_parameters=sum(v.numel() for v in m.parameters()),trainable_parameters=sum(v.numel() for v in params.values()),training=h,validation_rows=len(f),games=int(f.game_id.nunique()),rmse_yards=rmse,model_sha256=sha(dest),prediction_sha256=sha(predfile),raw_sha256=raw_hashes,wall_seconds=time.monotonic()-started)
    (a.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(a.arm,rmse,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--loss',choices=['mse','huber'],default='mse');p.add_argument('--arm',required=True,choices=['true','mixed']);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=8);run(p.parse_args())
