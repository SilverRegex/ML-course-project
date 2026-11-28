"""Role-specialized residual trajectory with a fixed unit-row-norm temporal basis."""
import torch
from torch import nn

from nfl_exploration_common import observation_inputs, request_mask
from nfl_role_decomposition import RoleDecompositionModel


def temporal_map(z, cumulative):
    if not cumulative:
        return z
    frames = torch.arange(1, z.shape[-2]+1, device=z.device, dtype=z.dtype)
    return z.cumsum(dim=-2) * frames.rsqrt()[:, None]


def chord_per_frame(xy, history_mask, active):
    """Use the last one to three observed tracking intervals, in yards per frame."""
    b, p = active.shape
    if xy.shape != (b,p,20,2) or history_mask.shape != (b,20) or history_mask.dtype != torch.bool:
        raise ValueError('Expected a shared 20-frame clock and two observed coordinates')
    n=history_mask.long().sum(dim=1)
    slots=torch.arange(20,device=xy.device)
    if (n<2).any() or not torch.equal(history_mask,slots[None,:]>=20-n[:,None]):
        raise ValueError('Need at least two consecutive observed frames ending at the forecast origin')
    width=(n-1).clamp_max(3)
    xy=xy.masked_fill(~(active[:,:,None]&history_mask[:,None,:])[...,None],0.)
    if not torch.isfinite(xy).all():raise ValueError('Nonfinite real history coordinate')
    first=xy.gather(2,(19-width)[:,None,None,None].expand(-1,p,1,2)).squeeze(2)
    return (xy[:,:,-1]-first)/width[:,None,None]


class TemporalSharingModel(RoleDecompositionModel):
    def __init__(self,hidden_dim=256,*,basis='cumulative',**options):
        if basis not in ('direct','cumulative') or 'mode' in options:
            raise ValueError('Expected direct or cumulative coefficients on the fixed role model')
        super().__init__(hidden_dim=hidden_dim,mode='role',**options)
        self.basis=basis
        nn.init.zeros_(self.backbone.head.head_mu[0].weight)
        nn.init.zeros_(self.backbone.head.head_mu[0].bias)

    def forward(self,batch):
        obs=observation_inputs(batch); requested=request_mask(obs,self.horizon)
        out=super().forward(obs);z=out['mean'].masked_fill(~requested[...,None],0.)
        drift=chord_per_frame(obs['positions'],obs['history_mask'],obs['player_mask'])
        mu,sd=obs['target_mean'],obs['target_std']
        if mu.shape!=(2,) or sd.shape!=(2,) or not torch.isfinite(mu).all() or not torch.isfinite(sd).all() or (sd<=0).any():
            raise ValueError('Expected finite training normalization with positive scales')
        frame=torch.arange(1,self.horizon+1,device=z.device,dtype=z.dtype)
        # Drift uses time from the last observed frame, including on a shifted play.
        norm=(drift[:,:,None]*frame[:,None]-mu)/sd
        out['mean']=(norm+temporal_map(z,self.basis=='cumulative')).masked_fill(~requested[...,None],0.)
        return out
