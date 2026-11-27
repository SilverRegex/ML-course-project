"""Matched CPU pilot of historical runner relabeling; no evaluation-time augmentation."""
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
from data import make_virtual
from run import packed_mean
from evaluate_discovery_final import KEYS, file_hash, load_inputs, read_raw
import fit_leading_normalization as norm
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from train_leading import evaluate

SOURCE = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
PROTOCOL = 'a43d5d1dca441f1dcf2451dc09362b5b9a41f619c3f5fae7ed737ba248153f67'


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def prepare(frame, store):
    if len(frame) != 12544 or set(frame.week) != set(range(1,17)) or not frame.game_play_id.is_unique:
        raise ValueError('Only retained training plays may supply context or donors')
    keys = frame.game_play_id.tolist()
    donors = [[], [], []]; eligible = []
    for i, (key, row) in enumerate(zip(keys, frame.itertuples(index=False), strict=True)):
        item = store[key]; info = item['i_info_df']; roles = info.player_role.to_numpy()
        rec = np.flatnonzero(roles == 'Targeted Receiver'); idx = int(rec.item())
        h = item['o_data'].shape[1]; g = int(row.game_id)
        if not info.player_to_predict.iloc[idx] or idx >= len(item['o_data']):
            raise ValueError('Training landing donor lacks receiver target')
        offset = np.asarray(item['ball_land_xy'] - item['o_data'][idx, -1], dtype=np.float64)
        if not np.isfinite(offset).all(): raise ValueError('Nonfinite landing offset')
        b = int(h>=10) + int(h>=15)
        donors[b].append((g,key,offset))
        runners = sorted(int(p) for p in info.nfl_id[roles == 'Other Route Runner'])
        length = item['i_data'].shape[1]
        if length-h >= 5 and runners and np.sum(roles=='Defensive Coverage') >= 2 and np.sum(roles=='Passer') == 1:
            eligible.append((i,g,length,h,b,runners))
    return keys, eligible, donors


def supplemental(epoch, arm, frame, store, specification):
    keys, eligible, donors = specification
    rng = np.random.default_rng(72419+epoch)
    extra_idx = rng.permutation(len(eligible))[:len(frame)//4]
    data = {}; order = []; receipt = []
    for j in extra_idx:
        i,g,l,h,b,runners = eligible[j]
        end = int(rng.integers(max(h+5,l-5),l+1)); runner = int(rng.choice(runners))
        while True:
            dg,dk,offset = donors[b][int(rng.integers(len(donors[b])))]
            if dg != g: break
        k=keys[i]; order.append(i); receipt.append([k, end, h, runner, dk, offset.tolist()])
        data[k] = make_virtual(store[k],h,runner,end,offset) if arm=='virtual' else store[k]
    if len(data) != len(frame)//4: raise ValueError('Wrong supplemental workload')
    return frame.iloc[order].reset_index(drop=True), data, digest(receipt)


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
    spec=prepare(frame,store); print('eligible',len(spec[1]),'of',len(frame),flush=True)
    m=ChampionModel().eval(); m.load_state_dict(ck['state_dict']); m.requires_grad_(False)
    for module in (m.encoder.layers[-1],m.pred_sequence_layer,m.head.model,m.head.head_mu):module.requires_grad_(True)
    params={k:v for k,v in m.named_parameters() if v.requires_grad}
    ema={k:v.detach().clone() for k,v in params.items()}; opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=1e-4)
    started=time.monotonic(); log=[]; updates=0
    for epoch in (121,122,123):
        fr,items,spec_sha=supplemental(epoch,args.arm,frame,store,spec)
        aux=LeadingPlayDataset(ref,cfg,fr,items,train=True,seed=1); aux.source.frame_shift_rate=0.
        aux.epoch=main.epoch=epoch
        order=np.random.default_rng(20261127+epoch).permutation(len(frame)).tolist()
        dl=lambda ds,b,sampler: torch.utils.data.DataLoader(ds,batch_size=b,sampler=sampler,num_workers=2,collate_fn=leading_collate)
        row_counts=[0,0]; hashed=hashlib.sha256()
        for it,(a,b) in enumerate(zip(dl(main,64,order),dl(aux,16,range(len(fr))),strict=True)):
            if not torch.equal(a['index'],torch.tensor(order[it*64:(it+1)*64])) or b['forecast_shift'].any():
                raise ValueError('Mismatched training protocol')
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
        log.append(dict(epoch=epoch,main_order=digest(order),main_geometry_and_shift=hashed.hexdigest(),extra_design=spec_sha,main_rows=row_counts[0],extra_rows=row_counts[1]))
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
                cache_sha256=cond['cache_sha256'],normalization_sha256=n['contract_sha256'],eligible=len(spec[1]),changes=sorted(changed),updates=updates,original_target_hashes=hashes,
                dependencies={str(p.relative_to(ROOT)):file_hash(p) for p in (Path(__file__).resolve(),HERE/'protocol.md',HERE/'data.py',ROOT/'research/decoder_adaptation/run.py')},
                seconds=time.monotonic()-started,threads=args.threads,command=sys.argv)
    (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('verified',args.arm,rmse,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arm',choices=['virtual','real'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=8);run(p.parse_args())
