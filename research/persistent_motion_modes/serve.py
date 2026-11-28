"""Reconstruct the two-backbone persistent-mode estimator for one original NFL play."""
from pathlib import Path
import numpy as np
import torch

from research.objective_transport.gateway import EqualMeanPredictor, serving
from research.role_corridor_energy.release_data import integrated_batch


class PlayForecaster:
    def __init__(self,head_path,expected_digest):
        self.net=EqualMeanPredictor()
        self.weights={k:v.numpy().astype(np.float64) for k,v in serving.load_pinned(Path(head_path),expected_digest).items()}

    @torch.inference_mode()
    def members(self,requests,observations):
        play=serving.parse_play(requests,observations);n,h=play.targets,play.horizon;sg=-1 if play.left else 1
        net=self.net;role=net.integrated.corridor;r,=integrated_batch(role,[(None,None,play)],week=None)
        offsets,logits,_=net.integrated.energy(torch.from_numpy(r.features)[None],torch.full((1,n),h,dtype=torch.long));w=logits[0].double().softmax(-1).numpy()
        atoms=sg*offsets[0].double().numpy();center=np.tensordot(w,atoms,axes=(0,0));sd=np.sqrt(np.tensordot(w,(atoms-center[None])**2,axes=(0,0)));par=r.native+center
        delta=par-play.release[:n,None];steps=min(3,play.motion.shape[1]-1);v=(play.motion[:n,-1,:2].astype(float)-play.motion[:n,-1-steps,:2])/(steps*.1);receiver=play.roles[:n]=='Targeted Receiver';target,=np.flatnonzero(receiver);at=np.minimum([9,h-1],h-1);end=par[target,at,:]
        features=np.concatenate((r.features,(delta[:,np.minimum([4,9,14,24,h-1],h-1)]*sg/10).reshape(n,10),(sd[:,at]/2).reshape(n,4),receiver[:,None],v/5,(play.landing-play.release[:n])*sg/10,((end[None]-play.release[:n,None])*sg/10).reshape(n,4)),1).astype(np.float32)
        # Independently evaluate the fitted readout and integrate the stationary mean.
        s=self.weights;hidden=(features-s['center'])/s['scale'] @ s['embed.weight'].T+s['embed.bias'];hidden=hidden*np.exp(-np.logaddexp(0.,-hidden));raw=hidden@s['readout.weight'].T+s['readout.bias'];ll=raw[:,:4];weights=np.exp(ll-ll.max(1,keepdims=True));weights/=weights.sum(1,keepdims=True)
        u=np.arange(1,h+1)/h;basis=np.column_stack(((1-u)**2,2*u*(1-u),u*u));params=raw[:,4:].reshape(n,4,3,2);controls=np.einsum('hj,nkjd->nhkd',basis,params);clock=.1*np.minimum(.1*np.arange(1,h+1),1.);increments=clock[None,:,None,None]*(s['bases'][None,None]+4*np.tanh(controls));corr=np.cumsum(np.einsum('nk,nhkd->nhd',weights,increments),axis=1);integrated=par+sg*corr
        pred=net.gaussian(serving.encode(play,net.norm))['mean'][0,:n,:h].double().numpy();gaussian=play.release[:n,None]+sg*(pred*role.std+role.mean)
        select=lambda a:a.reshape(-1,2)[play.take]
        return dict(parent=select(par),gaussian=select(gaussian),persistent=select(integrated),pair_persistent=select((integrated+gaussian)*.5))

    def predict(self,requests,observations):
        import pandas as pd
        return pd.DataFrame(self.members(requests,observations)['pair_persistent'],columns=['x','y'])
