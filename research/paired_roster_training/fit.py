"""Fit the identical residual heads, changing only which Gram entries provide supervision."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from prepare import HERE, ROOT, check, dump, read, sha

PROTO='dfcdfbf462573b466a755fc54f7b63edec0ddfe591e37fcfa25e005290823cf4'
ARMS=('motion_norm','full_gram')


def now():return datetime.now(timezone.utc).isoformat()


def digest(values):
    output=hashlib.sha256()
    for value in values:output.update(np.ascontiguousarray(value).tobytes())
    return output.hexdigest()


def load(root,training):
    manifest=read(root/'packed/manifest.json');check(manifest['protocol']==PROTO==sha(HERE/'protocol.md') and manifest['source']==sha(HERE/'prepare.py') and
        manifest['upstream']==sha(ROOT/'research/path_responsibility/prepare.py'),'Changed source or protocol')
    arrays=defaultdict(list);columns={'features','keys','horizon','sign','release','gaussian','energy'}|({'label'} if training else set())
    for row in manifest['weeks']:
        if (row['week']<=16)!=training:continue
        path=root/f'packed/week_{row["week"]:02}.npz';check(sha(path)==row['sha256'],'Changed packed inputs')
        with np.load(path,allow_pickle=False) as pack:
            check(set(pack.files)==columns,'Wrong split contents')
            for key in columns:arrays[key].append(pack[key])
    data={key:np.concatenate(parts) for key,parts in arrays.items()};keys=data['keys'];length=data['horizon']
    check(len(np.unique(keys,axis=0))==len(keys) and np.all((length>0)&(length<=48)) and np.isin(data['sign'],[-1,1]).all() and
          all(np.isfinite(item).all() for item in data.values()),'Invalid roster')
    return data


def rows(length):
    track=np.repeat(np.arange(len(length)),length);start=np.r_[0,length.cumsum()[:-1]]
    return track,np.arange(len(track))-start[track]


def scene_index(keys,length):
    scene,inv,count=np.unique(keys[:,:2],axis=0,return_inverse=True,return_counts=True);slots=np.full((len(scene),count.max()),-1,dtype='int64')
    order=np.argsort(inv,kind='stable');slot=np.arange(len(order))-np.repeat(np.r_[0,count.cumsum()[:-1]],count);slots[inv[order],slot]=order
    good=slots>=0;check(np.array_equal(keys[slots[good],:2],np.broadcast_to(scene[:,None,:],(*slots.shape,2))[good]) and
        np.all((length[slots]==length[slots[:,:1]])|~good) and np.array_equal(np.sort(slots[good]),np.arange(len(keys))),'Crossed play or horizon in roster')
    return slots


class Head(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(276,32),nn.SiLU(),nn.Linear(32,6));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,features,basis):
        velocity=self.net(features).tanh().unflatten(-1,(3,2));return basis@velocity


def time_basis(length):
    steps=np.arange(1,49,dtype='float64')[None,:];fraction=np.minimum(steps/length[:,None],1);values=np.stack(((1-fraction)**2,2*fraction*(1-fraction),fraction**2),-1)
    return (values*(steps/10)[...,None]).astype('float32')


def criterion(prediction,label,parent,valid,relational):
    prediction,label,parent=(torch.where(valid[...,None],item,0.) for item in (prediction,label,parent))
    scale=(2*(1+parent.norm(dim=-1))).rsqrt();left=(prediction*scale[...,None]).transpose(1,2);right=(label*scale[...,None]).transpose(1,2)
    err=left@left.transpose(-2,-1)-right@right.transpose(-2,-1);diagonal=err.diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
    selected=torch.where(relational,err,diagonal);eligible=valid.transpose(1,2);pairs=eligible.unsqueeze(-1)&eligible.unsqueeze(-2)
    count=valid.sum();coordinate=(prediction-label).square().sum()/(2*count)
    auxiliary=(selected.square().masked_fill(~pairs,0.).sum(-1)/eligible.sum(-1,keepdim=True).clamp_min(1)).sum()/count
    return coordinate,auxiliary,count,pairs.sum()


def checks():
    pred=torch.tensor([[[[1.,0.],[2.,0.]],[[0.,1.],[0.,2.]]]],requires_grad=True);truth=pred.detach().clone();truth[:,1]=truth[:,0];base=torch.zeros_like(pred)
    valid=torch.ones_like(pred[...,0],dtype=torch.bool);off=torch.tensor(False);on=torch.tensor(True)
    control=criterion(pred,truth,base,valid,off);full=criterion(pred,truth,base,valid,on)
    check(control[1].item()==0 and full[1].item()>0 and torch.autograd.grad(full[1],pred)[0].abs().sum().item()>0,'Lost same-norm direction supervision')
    for flag in (on,off):
        result=criterion(pred,truth,base,valid,flag)
        for matrix in (torch.tensor([[0.,1.],[-1.,0.]]),torch.tensor([[-1.,0.],[0.,1.]])):
            rotated=criterion(pred.flip(1)@matrix,truth.flip(1)@matrix,base.flip(1)@matrix,valid.flip(1),flag)
            for actual,expected in zip(rotated,result):torch.testing.assert_close(actual,expected)
        poison=torch.full_like(pred[:,:1],float('nan'));pad=torch.zeros_like(valid[:,:1]);extended=criterion(*(torch.cat((item,poison),1) for item in (pred,truth,base)),torch.cat((valid,pad),1),flag)
        for actual,expected in zip(extended,result):torch.testing.assert_close(actual,expected)
        mixed=criterion(torch.cat([pred,truth]),torch.cat([truth,truth]),torch.cat([base,base]),torch.cat([valid,valid]),flag)
        for actual,expected in zip(mixed[:2],result[:2]):torch.testing.assert_close(actual*2,expected)
    single=[criterion(pred[:,:1],truth[:,:1]+1,base[:,:1],valid[:,:1],flag) for flag in (off,on)];torch.testing.assert_close(single[0],single[1])
    basis=time_basis(np.array([1,48]));np.testing.assert_allclose(basis[1].sum(-1),np.arange(1,49)/10,atol=1e-6)
    check(np.all(basis[1,-1]==[0,0,np.float32(4.8)]),'Endpoint units mismatch')
    return dict(orthogonal_motion_norm=control[1].item(),orthogonal_full=full[1].item(),singleton='equal',reflection_rotation='pass',mask='NaN ignored',scene_isolation='pass')


def run(root,arm):
    device='cuda';physical=os.environ['CUDA_VISIBLE_DEVICES'];check(physical in ('2','3') and torch.cuda.device_count()==1,'Wrong GPU');torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    dest=root/arm;dest.mkdir(exist_ok=False);test=checks();train=load(root,True);keys=train['keys'];length=train['horizon'];slots=scene_index(keys,length);width=slots.shape[1]
    track,step=rows(length);scenes=len(slots);count=len(keys);frames=len(track);check((scenes,count,frames,len(np.unique(keys[:,0])))==(12544,40981,498849,240),'Incomplete training set')
    cast=lambda arr:torch.as_tensor(arr,device=device);features=train['features'];mean=features.mean(0,dtype='float64').astype('float32');scale=features.std(0,dtype='float64').clip(.001).astype('float32')
    features=cast((features-mean)/scale);basis=cast(time_basis(length));valid=cast(np.arange(48)[None,:]<length[:,None]);sgn=train['sign'][track,None];release=train['release'][track]
    def padded(point):
        array=np.zeros((count,48,2),dtype='float32');array[track,step]=(point-release)*sgn;return cast(array)
    parent=padded((train['gaussian']+train['energy'])*.5);label=padded(train['label']);roster=cast(slots);mode=cast(arm=='full_gram')
    torch.manual_seed(37);head=Head().to(device);initial=digest([p.detach().cpu().numpy() for p in head.parameters()]);rng=np.random.default_rng(37);ordering=hashlib.sha256()
    check(head(features[:64],basis[:64]).count_nonzero().item()==0,'Nonzero initial correction');opt=torch.optim.AdamW(head.parameters(),lr=.0003,weight_decay=.0001)
    eligible_per_pass=int((np.square((slots>=0).sum(1))*length[slots[:,0]]).sum());parameters=sum(v.numel() for v in head.parameters());started=time.monotonic()
    dump(dest/'launch.json',dict(utc=now(),arm=arm,physical_gpu=physical,torch=str(torch.__version__),device=torch.cuda.get_device_name(),protocol=PROTO,
         fit_source=sha(HERE/'fit.py'),manifest=sha(root/'packed/manifest.json'),parameters=parameters,initial=initial,norm=digest([mean,scale]),
         budget=dict(epochs=4,batch_plays=64,updates=784,games=240,scenes=scenes,tracks=count,frames=frames,pair_cells=eligible_per_pass,max_slots=width),checks=test))
    print(f'{now()} {arm}: launched on GPU {physical}; {scenes} whole plays; {parameters} parameters; {eligible_per_pass} valid Gram cells/pass',flush=True);metrics=[];updates=0
    for epoch in range(1,5):
        order=rng.permutation(scenes);ordering.update(order.tobytes());summary=torch.zeros(4,device=device,dtype=torch.float64)
        for batch in cast(order).split(64):
            ids=roster[batch];mask=valid[ids]&(ids>=0)[...,None];point=parent[ids];pred=point+.5*head(features[ids],basis[ids]);coordinate,auxiliary,nframes,cells=criterion(pred,label[ids],point,mask,mode)
            loss=coordinate+.25*auxiliary;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step();updates+=1
            summary+=torch.stack((coordinate.detach()*nframes,auxiliary.detach()*nframes,nframes,cells)).double()
        direct,aux,nframes,cells=summary.tolist();check((nframes,cells)==(frames,eligible_per_pass),'Mismatched valid target budget');row=dict(epoch=epoch,updates=updates,coordinate_mse=direct/nframes,auxiliary_mse=aux/nframes,seconds=time.monotonic()-started)
        metrics.append(row);print(row,flush=True)
    check(updates==784 and metrics[-1]['coordinate_mse']>0,'Incomplete fit');path=dest/'head.pt';torch.save(dict(state={k:v.detach().cpu() for k,v in head.state_dict().items()},mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),arm=arm,protocol=PROTO),path)
    dump(dest/'fit.json',dict(utc=now(),head=sha(path),launch=sha(dest/'launch.json'),order=ordering.hexdigest(),updates=updates,epochs=metrics))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('arm',choices=ARMS);args=parser.parse_args();run(args.root,args.arm)
