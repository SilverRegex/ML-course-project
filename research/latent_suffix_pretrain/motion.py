"""Causal all-player windows, factual suffix labels, and a fixed motion-only teacher."""
import hashlib

import numpy as np
import torch

from pack import HERE, MOTION_COLUMNS, check, read, sha

PROTO='d758523f1c1149601860307015fa3f57c0fa3dd849d7a697fcdf38c619ef4e76'
NAMES=('x','y','ori_sin','ori_cos','dir_sin_s','dir_cos_s')


def schedule(meta,epoch):
    rng=np.random.default_rng(280700+epoch);order=rng.permutation(len(meta));cuts=rng.integers(8,meta[order,3]-15)
    check(((cuts>=8)&(cuts+15<meta[order,3])).all(),'Suffix crosses release')
    return order,cuts,hashlib.sha256(np.column_stack((meta[order,:2],cuts)).astype('<i8').tobytes()).hexdigest()


def encode(raw,valid,center,scale):
    values=((raw-center)/scale).masked_fill(~valid[...,None],0.)
    encoded=raw.new_zeros((len(raw),10,20));encoded[:,:4]=values[:,:,:4].transpose(1,2);encoded[:,8:]=values[:,:,4:].transpose(1,2)
    return encoded


class Windows:
    def __init__(self,root,norm,device):
        folder=root/'pack'; receipt=read(folder/'manifest.json');self.device=device
        check(receipt['protocol']==sha(HERE/'protocol.md')==PROTO and receipt['source']==sha(HERE/'pack.py') and
              receipt['columns']==MOTION_COLUMNS,'Unbound packed observations')
        tables=[]; motions=[]; offset=0
        for entry in receipt['weeks']:
            path=folder/f"week_{entry['week']:02}.npz";check(entry['sha256']==sha(path),'Changed packed week')
            with np.load(path,allow_pickle=False) as data:
                check(set(data.files)=={'motion','meta','players'},'Unexpected historical input')
                meta=data['meta'];ids=data['players'];check(np.array_equal((ids>0).sum(1),meta[:,2]),'Wrong player roster')
                meta[:,4]+=offset;tables.append(meta);motion=data['motion'];motions.append(motion);offset+=len(motion)
        self.meta=np.concatenate(tables);self.meta=self.meta[np.lexsort((self.meta[:,1],self.meta[:,0]))]
        self.gmeta=torch.as_tensor(self.meta,device=device);self.motion=torch.as_tensor(np.concatenate(motions),device=device)
        self.center,self.scale=[torch.tensor([norm[key][name] for name in NAMES],dtype=torch.float32,device=device) for key in ('feature_mean','feature_std')]
        check((len(self.meta),self.meta[:,2].sum(),len(self.motion))==(8252,101454,3298560),'Unexpected history population')
        check([norm['feature_names'].index(name) for name in NAMES]==[0,1,2,3,8,9],'Unexpected champion channel order')

    def batch(self,order,cuts):
        meta=self.gmeta[torch.as_tensor(order,device=self.device)];cut=torch.as_tensor(cuts,device=self.device)
        scene,slot=torch.where(torch.arange(22,device=self.device)[None]<meta[:,2:3]);base=meta[scene,4]+slot*meta[scene,3];cut=cut[scene]
        past_time=cut[:,None]+torch.arange(-20,0,device=self.device);future_time=cut[:,None]+torch.arange(15,device=self.device)
        past=self.motion[base[:,None]+past_time.clamp_min(0)];future=self.motion[base[:,None]+future_time]
        prefix=encode(past,past_time>=0,self.center,self.scale)
        later=torch.nn.functional.pad(future,(0,0,5,0));valid=torch.arange(20,device=self.device).expand(len(scene),-1)>=5
        suffix=encode(later,valid,self.center,self.scale)
        return prefix,suffix,(future[:,:,:2]-past[:,-1:,:2]).flatten(1)


def projection(device):
    generator=torch.Generator(device='cpu').manual_seed(280700);matrix=torch.randn((256,30),dtype=torch.float64,generator=generator)
    return torch.linalg.qr(matrix,mode='reduced')[0].float().to(device)


@torch.no_grad()
def latent(teacher,suffix,matrix):
    states=teacher(suffix)[:,:,-1];return torch.cat((states[:,128:256],states[:,512:]),dim=1)@matrix
