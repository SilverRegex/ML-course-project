"""Release-only state estimates and a smooth physical-time trajectory residual."""
import numpy as np
import torch
from torch import nn


class Observer(nn.Module):
    def __init__(self,width):
        super().__init__();self.encoder=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.states=nn.Linear(64,3);self.correction=nn.Linear(67,6);nn.init.zeros_(self.correction.weight);nn.init.zeros_(self.correction.bias)

    def forward(self,x):
        hidden=self.encoder(x);state=self.states(hidden)
        summary=torch.cat((state[:,:2],state[:,2:].sigmoid()),dim=1)
        return self.correction(torch.cat((hidden,summary),dim=1)).reshape(-1,3,2),state


def clock(t):
    return np.stack((t,.5*t*t/(1+t/.8),t*np.square(-np.expm1(-t/.6))),axis=-1)


def standardize(x,mean,std,last):
    out=np.clip((x-mean)/std,-8,8);out[~np.isfinite(x)]=0;out[:,last:]=0
    return torch.from_numpy(out.astype(np.float32))


def sufficient(data,truth):
    """Exact quadratic coefficients of the masked per-frame physical squared error."""
    i=data['index']; phi=clock((data['step']+1)*.1); target=np.einsum('nij,nj->ni',data['basis'][i],truth-data['base'])
    gram=np.add.reduceat(phi[:,:,None]*phi[:,None,:],data['starts'],axis=0)
    cross=np.add.reduceat(phi[:,:,None]*target[:,None,:],data['starts'],axis=0)
    return [torch.from_numpy(v.astype(np.float32)) for v in (gram,cross)]


def predict(data,model,mean,std,last):
    x=standardize(data['X'],mean,std,last)
    with torch.inference_mode():
        coeff,raw=model(x);states=torch.cat((5*raw[:,:1],2*raw[:,1:2],raw[:,2:].sigmoid()),dim=1).numpy()
    i=data['index'];corr=np.einsum('nj,njk->nk',clock((data['step']+1)*.1),coeff.numpy()[i])
    return data['base']+np.einsum('ni,nij->nj',corr,data['basis'][i]),states
