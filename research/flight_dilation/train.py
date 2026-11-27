"""Paired real-pass continuation using the frozen hindsight-routes optimizer recipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts'), str(ROOT/'research/decoder_adaptation')]
from transform import design, digest, dilate, eligible, new_horizon
from run import packed_mean
from evaluate_discovery_final import KEYS, file_hash, load_inputs, read_raw
import fit_leading_normalization as norm
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from train_leading import evaluate

SOURCE = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
PROTOCOL = '1ad7cb652c283eea2d9e6aa9715bebfb6d2ecf18739f23971dd618e360a58bd3'


def only_mean(model, batch):
    dynamic,static = batch['dynamic'],batch['static']; b,p = static.shape[:2]
    padding = ~batch['player_mask']
    with torch.no_grad():
        d = model.sequence_stem(dynamic.permute(0,1,3,2).reshape(b*p,10,20))[:,:,-1:]
        s = model.feature_stem(static.reshape(b*p,12,1))
        x = model.merge_layer(torch.cat((d,s),1)).reshape(b,p,256).contiguous()
        for layer in model.encoder.layers[:-1]: x=layer(x,key_padding_mask=padding)
    x = model.encoder.layers[-1](x,key_padding_mask=padding)
    mask = batch['target_mask']; selected=mask.any(-1)
    return packed_mean(model,x,selected),mask[selected],selected


def run(args):
    if os.getenv('CUDA_VISIBLE_DEVICES') != '' or args.output.exists() or file_hash(HERE/'protocol.md') != PROTOCOL:
        raise ValueError('Require frozen protocol, fresh directory, and CPU-only execution')
    args.output.mkdir(parents=True); torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    torch.manual_seed(0); torch.use_deterministic_algorithms(True)
    path=ROOT/'runtime/role_priority/champion_huber_final.pt'
    if file_hash(path)!=SOURCE: raise ValueError('Wrong initial champion')
    ck=torch.load(path,map_location='cpu',weights_only=True); cond=ck['conditions']
    c,n=load_inputs(ROOT/'data/cache/leading_reference',cond,norm)
    ref,cfg=_load_reference(norm.SOURCE); ref=norm.apply_normalization(ref,n)
    frame=c['training']; store=c['data']; main=LeadingPlayDataset(ref,cfg,frame,store,train=True,seed=0)
    pool=eligible(frame,store); print('eligible',len(pool),'of',len(frame),flush=True)
    if set(frame.game_id)&set(c['validation'].game_id):raise ValueError('Train/dev game overlap')
    if args.arm=='dilated':
        transformed={key:dilate(store[key]) for key in frame.game_play_id.iloc[pool]}
    else:transformed=store
    m=ChampionModel().eval(); m.load_state_dict(ck['state_dict']); m.requires_grad_(False)
    for module in (m.encoder.layers[-1],m.pred_sequence_layer,m.head.model,m.head.head_mu):module.requires_grad_(True)
    params={k:v for k,v in m.named_parameters() if v.requires_grad}
    ema={k:v.detach().clone() for k,v in params.items()}; opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=1e-4)
    started=time.monotonic(); log=[]; updates=0
    for epoch in (121,122,123):
        draw=design(epoch,pool,len(frame)//4);fr=frame.iloc[draw].reset_index(drop=True);items=transformed
        receipt=[[k,store[k]['o_data'].shape[1],new_horizon(store[k]['o_data'].shape[1])] for k in fr.game_play_id]
        spec_sha=digest(receipt)
        aux=LeadingPlayDataset(ref,cfg,fr,items,train=True,seed=1); aux.source.frame_shift_rate=0.
        aux.epoch=main.epoch=epoch
        order=np.random.default_rng(20261127+epoch).permutation(len(frame)).tolist()
        dl=lambda ds,b,sampler: torch.utils.data.DataLoader(ds,batch_size=b,sampler=sampler,num_workers=2,collate_fn=leading_collate)
        row_counts=[0,0]; hashed=hashlib.sha256(); extra_geometry=hashlib.sha256()
        for it,(a,b) in enumerate(zip(dl(main,64,order),dl(aux,16,range(len(fr))),strict=True)):
            if not torch.equal(a['index'],torch.tensor(order[it*64:(it+1)*64])) or b['forecast_shift'].any():
                raise ValueError('Mismatched training protocol')
            extra_geometry.update(b['field_axes'].numpy().round(5).tobytes())
            hashed.update(a['field_axes'].numpy().round(5).tobytes());hashed.update(a['forecast_shift'].numpy().tobytes())
            opt.zero_grad(set_to_none=True); losses=[]
            for j,batch in enumerate((a,b)):
                y,mask,sel=only_mean(m,batch); target=batch['target'][sel]
                if updates==0:
                    with torch.no_grad():full=m({k:batch[k] for k in ('dynamic','static','player_mask')})['mean'][sel]
                    if not torch.allclose(y.detach(),full,rtol=1e-5,atol=1e-5):raise ValueError('Packed training output disagrees with full champion')
                losses.append(((y[mask]-target[mask])*batch['target_std']).square().mean()); row_counts[j]+=int(mask.sum())
            loss=.75*losses[0]+.25*losses[1]
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for k,v in params.items():ema[k].lerp_(v,.01)
            updates+=1
            if it%25==0:print(f'{args.arm} pass={epoch} update={updates}/588 elapsed={time.monotonic()-started:.1f}s',flush=True)
        log.append(dict(epoch=epoch,main_order=digest(order),main_geometry_and_shift=hashed.hexdigest(),extra_design=spec_sha,supplemental_axes=extra_geometry.hexdigest(),supplemental_draws=len(fr),unique_supplemental_plays=len(set(draw)),main_rows=row_counts[0],extra_rows=row_counts[1]))
    with torch.no_grad():
        for k,v in params.items():v.copy_(ema[k])
    changed={k for k,v in m.state_dict().items() if not torch.equal(v,ck['state_dict'][k])}
    if not changed or not changed <= params.keys() or updates!=588:raise ValueError('Frozen weights changed or updates missing')
    weight=args.output/'model.pt'; torch.save(dict(model='champion',state_dict=m.state_dict(),normalization=n,arm=args.arm,source_sha256=SOURCE),weight)
    replay=ChampionModel().eval(); replay.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True)['state_dict'])
    dev=LeadingPlayDataset(ref,cfg,c['validation'],store);score,pred=evaluate(replay,dl(dev,64,range(len(dev))),dev,torch.device('cpu'))
    for k in KEYS:pred[k]=pred[k].astype('int64')
    pred=pred.sort_values(KEYS).reset_index(drop=True);truth,hashes=read_raw(ROOT/'data/raw/train',c['validation'],cond['cache_manifest']['dataset_files'],False)
    if not pred[KEYS].equals(truth[KEYS]) or len(pred)!=62758 or not np.array_equal(pred[['x','y']],truth[['x','y']]):raise ValueError('Raw label or coverage mismatch')
    rmse=np.sqrt(np.mean((pred[['pred_x','pred_y']].to_numpy()-truth[['x','y']].to_numpy())**2))
    if abs(rmse-score)>1e-12:raise ValueError('Reloaded score differs')
    out=args.output/'predictions.parquet';pred.to_parquet(out,index=False)
    report=dict(arm=args.arm,rmse=float(rmse),model_sha256=file_hash(weight),prediction_sha256=file_hash(out),training=log,source_sha256=SOURCE,
                cache_sha256=cond['cache_sha256'],normalization_sha256=n['contract_sha256'],eligible=len(pool),eligible_play_digest=digest(frame.game_play_id.iloc[pool].tolist()),trainable_parameters=sum(p.numel() for p in params.values()),total_parameters=sum(p.numel() for p in m.parameters()),changes=sorted(changed),updates=updates,original_target_hashes=hashes,
                dependencies={str(p.relative_to(ROOT)):file_hash(p) for p in (Path(__file__).resolve(),HERE/'protocol.md',HERE/'transform.py',ROOT/'research/decoder_adaptation/run.py')},
                seconds=time.monotonic()-started,threads=args.threads,command=sys.argv)
    (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('verified',args.arm,rmse,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arm',choices=['dilated','real'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=8);run(p.parse_args())
