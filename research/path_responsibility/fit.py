"""Fit three equal-budget release-only mixture heads for one registered objective."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from prepare import HERE, ROOT, PROTO, SOLVER, KEY, check, dump, read, sha
from research.path_support.project import solve

ARMS=('direct','distilled'); now=lambda:datetime.now(timezone.utc).isoformat()


def load(root,seed,training):
    manifest=read(root/'packed/manifest.json');check(manifest['protocol']==PROTO and manifest['source']==sha(HERE/'prepare.py'),'Changed packing code')
    required={'features','prior','length','keys'}|({'gram','cross','constant'} if training else {'gaussian','corridor','offset'})
    parts=defaultdict(list)
    for week in range(1,17) if training else range(17,19):
        path=root/f'packed/week_{week:02}_seed_{seed}.npz';entry=manifest['weeks'][week-1]
        check(entry['week']==week and sha(path)==entry['files'][str(seed)],'Wrong seed/week contents')
        with np.load(path,allow_pickle=False) as archive:
            check(set(archive.files)==required,'Training/evaluation boundary violated')
            for name in required:parts[name].append(archive[name])
    data={name:np.concatenate(values) for name,values in parts.items()}; expected=(40981,498849) if training else (5038,62758)
    check((len(data['keys']),data['length'].sum())==expected and len(np.unique(data['keys'],axis=0))==len(data['keys']),'Wrong roster')
    return data


class Reweight(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(280,32),nn.SiLU(),nn.Linear(32,4))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('center',torch.zeros(280));self.register_buffer('scale',torch.ones(280))

    def forward(self,features,prior):
        return prior+self.net((features-self.center)/self.scale).double()


def fit_seed(root,arm,seed):
    raw=load(root,seed,True);out=root/arm/f'seed_{seed}';out.mkdir(exist_ok=False)
    teacher=None;oracle={}
    if arm=='distilled':
        best,violation=solve(raw['gram'],raw['cross']);teacher=torch.from_numpy(best).cuda()
        oracle=dict(max_train_relative_kkt=violation,train_active_counts=np.bincount((best>1e-7).sum(1),minlength=5)[1:].tolist())
    torch.manual_seed(37);model=Reweight();initial=hashlib.sha256(b''.join(param.detach().numpy().tobytes() for param in model.parameters())).hexdigest()
    model.center.copy_(torch.from_numpy(raw['features'].mean(0,dtype=np.float64)))
    model.scale.copy_(torch.from_numpy(raw['features'].std(0,dtype=np.float64).clip(.001)))
    normalization=hashlib.sha256(model.center.numpy().tobytes()+model.scale.numpy().tobytes()).hexdigest();model.cuda()
    data={key:torch.from_numpy(value).cuda() for key,value in raw.items() if key!='keys'};del raw
    x,prior,length=data['features'],data['prior'],data['length'];gram,cross,constant=(data[name] for name in ('gram','cross','constant'))
    with torch.no_grad():
        start_delta=float((model(x,prior).softmax(-1)-prior.exp()).abs().max().item());check(start_delta<1.e-12,'Initial mixture changed')
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001);rng=np.random.default_rng(37);order_hash=hashlib.sha256();trace=[];updates=0
    for epoch in range(1,9):
        order=rng.permutation(len(x));order_hash.update(order.tobytes());rows=0;numerator=0.;squared=0.
        for idx in torch.from_numpy(order).cuda().split(256):
            logits=model(x[idx],prior[idx]);logprob=logits.log_softmax(-1);weights=logprob.exp()
            ss=(weights[:,None]@gram[idx]@weights[:,:,None]).flatten()-2*(weights*cross[idx]).sum(-1)+constant[idx]
            count=length[idx].sum();check(torch.isfinite(ss).all() and ss.min()>-1e-8,'Invalid physical squared error')
            loss=ss.sum()/(2*count) if arm=='direct' else (-(logprob*teacher[idx]).sum(1)*length[idx]).sum()/count
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            size=count.item();rows+=size;numerator+=loss.item()*size;squared+=ss.detach().sum().item();updates+=1
        check(rows==498849,'Lost training frames');trace.append(dict(epoch=epoch,objective=numerator/rows,online_pair_rmse_yards=(squared/(2*rows))**.5))
        print(arm,seed,trace[-1],flush=True)
    ck=out/'head.pt';torch.save(dict(arm=arm,seed=seed,protocol=PROTO,state_dict=model.cpu().state_dict()),ck)
    dump(out/'fit.json',dict(arm=arm,seed=seed,protocol=PROTO,updates=updates,parameters=sum(p.numel() for p in model.parameters()),
         initial_sha256=initial,normalization_sha256=normalization,shuffle_sha256=order_hash.hexdigest(),initial_probability_delta=start_delta,
         solver_sha256=(SOLVER if arm=='distilled' else None),source_receipt=read(root/'packed/manifest.json')['receipts'][seed],
         head_sha256=sha(ck),epochs=trace,training_tracks=40981,training_frames=498849,**oracle))


@torch.inference_mode()
def predict_seed(root,arm,seed):
    out=root/arm/f'seed_{seed}';fit=read(out/'fit.json');ck=out/'head.pt';check(fit['head_sha256']==sha(ck),'Head weight changed')
    state=torch.load(ck,map_location='cpu',weights_only=True);check((state['arm'],state['seed'],state['protocol'])==(arm,seed,PROTO),'Wrong fit')
    model=Reweight();model.load_state_dict(state['state_dict']);model.eval();data=load(root,seed,False);keys=data['keys'];length=data['length']
    logit=model(torch.from_numpy(data['features']),torch.from_numpy(data['prior']));weights=logit.softmax(-1).numpy();native=np.exp(data['prior'])
    check(np.isfinite(weights).all() and weights.min()>=0 and np.allclose(weights.sum(1),1,atol=1e-12,rtol=0),'Invalid weights')
    track=np.repeat(np.arange(len(keys)),length);first=np.r_[0,length.cumsum()[:-1]];step=1+np.arange(len(track))-first[track];frame=pd.DataFrame(keys[track],columns=KEY[:3]);frame['frame_id']=step
    for name,mix in [('native',native),('adapted',weights)]:
        frame[[name+'_x',name+'_y']]=data['corridor']+np.einsum('nk,nkd->nd',mix[track],data['offset'])
    frame[['gaussian_x','gaussian_y']]=data['gaussian'];frame.sort_values(KEY,ignore_index=True,inplace=True)
    path=out/'members.parquet';frame.to_parquet(path,index=False);wp=out/'weights.parquet';wf=pd.DataFrame(keys,columns=KEY[:3])
    for component in range(4):wf[f'w{component}']=weights[:,component]
    wf.sort_values(KEY[:3],ignore_index=True).to_parquet(wp,index=False)
    dump(out/'seal.json',dict(rows=len(frame),tracks=len(keys),fit_sha256=sha(out/'fit.json'),forecasts_sha256=sha(path),
         weights_sha256=sha(wp),mean_total_variation=float(.5*np.abs(weights-native).sum(1).mean()),utc=now()))


def run(root,arm):
    gpu=os.environ['CUDA_VISIBLE_DEVICES'];check(gpu=={'direct':'2','distilled':'3'}[arm] and sha(HERE/'protocol.md')==PROTO
        and sha(ROOT/'research/path_support/project.py')==SOLVER,'Unexpected device, solver or protocol')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    directory=root/arm;directory.mkdir(exist_ok=False);clock=time.monotonic()
    dump(directory/'launch.json',dict(arm=arm,seeds=[0,1,2],pid=os.getpid(),device=gpu,utc=now(),command=sys.argv,torch=str(torch.__version__),
         hardware=torch.cuda.get_device_name(),protocol=PROTO,fit_code=sha(Path(__file__)),prepare_code=sha(HERE/'prepare.py'),manifest=sha(root/'packed/manifest.json')))
    for seed in range(3):fit_seed(root,arm,seed)
    for seed in range(3):predict_seed(root,arm,seed)
    print(arm,'three seeds sealed, seconds',time.monotonic()-clock,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('arm',choices=ARMS);parser.add_argument('root',type=Path)
    args=parser.parse_args();run(args.root,args.arm)
