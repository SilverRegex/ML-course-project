"""Shared four-atom scene decoder in canonical yards, with one categorical draw per play."""
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/joint_energy_decoder'
sys.path.insert(0,str(ROOT/'src'))
from nfl_primary_path_scores import joint_scene_energy

PROTOCOL = '35cafac55047cbad48fe0e1fb869a4b7b97e8c48cc22dbdc18c1758871b70e50'
PARENT = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
PRIMITIVE = '6f6ab46094c9b805d71ac1cc51234bd336224ccca5abd46bc909f485ac92cea4'
PHASE_HASH = '59e7a0dead3b0e07ebac49800ba50d0a80faebd5c41dc9ec474adbaa63c1ab20'
ARMS = ('mean_mse','player_energy','joint_energy')


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok,msg):
    if not ok: raise ValueError(msg)


def write_json(path,value):
    with path.open('x') as f: f.write(json.dumps(value,indent=2,allow_nan=False)+'\n')


def configure():
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'Use CPU with at most four cores')
    require(sha(HERE/'protocol.md')==PROTOCOL and sha(ROOT/'src/nfl_primary_path_scores.py')==PRIMITIVE,'Source or protocol changed')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)


class SceneHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(269,64),nn.SiLU())
        self.controls=nn.Linear(64,4*4*2)
        self.logits=nn.Linear(64,4)
        for out in (self.controls,self.logits):
            nn.init.zeros_(out.weight);nn.init.zeros_(out.bias)
        self.register_buffer('initial_velocity',torch.tensor([[.35,.35],[-.35,-.35],[.35,-.35],[-.35,.35]]))

    def forward(self,x,length):
        valid=length>0
        require(valid.any(-1).all(),'Each scene needs at least one requested player')
        hidden=self.embed(x.masked_fill(~valid[...,None],0.)).masked_fill(~valid[...,None],0.)
        logits=self.logits(hidden.sum(1)/valid.sum(1,keepdim=True))
        coeff=self.controls(hidden).reshape(*length.shape,4,4,2)+self.initial_velocity[:,None,:]
        clock=torch.arange(1,int(length.max())+1,device=x.device)
        q=(clock/length.clamp_min(1)[...,None]).clamp_max(1.)
        basis=torch.stack(((1-q)**3,3*q*(1-q)**2,3*q*q*(1-q),q**3),dim=-1)
        paths=torch.einsum('bpht,bpktc->bkphc',basis,coeff)*(clock[:,None]/10.)
        mask=clock<=length[...,None]
        return paths.masked_fill(~mask[:,None,:,:,None],0.),logits,mask


def expectation(paths,logits):
    return (paths.double()*logits.double().softmax(1)[:,:,None,None,None]).sum(1)


def objective(arm,paths,logits,y,mask):
    if arm=='mean_mse': return (expectation(paths,logits)[mask]-y[mask].double()).square().mean()
    if arm=='joint_energy': return joint_scene_energy(paths,logits,y,mask)
    require(arm=='player_energy','Unknown scene objective')
    b,p,t,_=y.shape
    atoms=paths.transpose(1,2).reshape(b*p,4,1,t,2)
    shared=logits[:,None,:].expand(b,p,4).reshape(b*p,4)
    return joint_scene_energy(atoms,shared,y.reshape(b*p,1,t,2),mask.reshape(b*p,1,t))


def sanity():
    torch.random.default_generator.manual_seed(37)
    model=SceneHead();length=torch.tensor([[3,1,0],[4,4,2]])
    x=torch.randn(2,3,269);x[0,2]=torch.nan
    paths,logits,mask=model(x,length)
    initial=float(expectation(paths,logits)[mask].abs().max().detach())
    require(initial==0 and (paths[0,:,0,0].unique(dim=0).shape[0]==4),'Initial mean or atom separation')
    logits=torch.tensor([[.3,-.4,1.,0.],[1.,-2.,.5,.9]],dtype=torch.float64,requires_grad=True)
    paths=paths.detach().double().masked_fill(~mask[:,None,:,:,None],float('nan')).requires_grad_()
    y=torch.randn(2,3,4,2,dtype=torch.float64).masked_fill(~mask[...,None],float('nan'))
    perm=[2,0,3,1];shift=torch.tensor([3.4,-7.6]);deltas={}
    for a in ARMS:
        score=objective(a,paths,logits,y,mask)
        torch.testing.assert_close(score,objective(a,paths[:,perm],logits[:,perm],y,mask),rtol=1e-13,atol=1e-13)
        torch.testing.assert_close(score,objective(a,paths+shift,logits,y+shift,mask),rtol=1e-12,atol=1e-12)
        scaled=objective(a,paths*2,logits,y*2,mask)
        torch.testing.assert_close(scaled,score*(4 if a=='mean_mse' else 2))
        g,=torch.autograd.grad(score,paths,retain_graph=True);require(g.isfinite().all() and g.masked_select(~mask[:,None,:,:,None]).eq(0).all(),'Padding gradients')
        deltas[a]=float(score.detach())
    return dict(initial_mean_max_yards=initial,distinct_atoms=4,masked_permutation_translation_and_scaling_checks=deltas)
