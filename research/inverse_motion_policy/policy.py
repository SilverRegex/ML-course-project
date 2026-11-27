"""Causal delayed emissions and a switching-policy forward filter."""
import math
import torch
from torch import nn

DT = .1


def pool_runners(defender, positions, velocities, valid):
    """[N,T,2] defenders, [R,T,2] runners, bool [R,T]. Preserves runner order symmetry."""
    p = positions.masked_fill(~valid[...,None], 0)
    v = velocities.masked_fill(~valid[...,None], 0)
    offset = p[None] - defender[:,None]
    logits = -torch.linalg.vector_norm(offset, dim=-1)/5
    logits = logits.masked_fill(~valid[None], -torch.inf)
    logits = torch.where(valid.any(0)[None,None], logits, 0.)
    w = logits.softmax(1).masked_fill(~valid[None], 0.)
    return (w[...,None]*offset).sum(1), (w[...,None]*v[None]).sum(1)


class Policies(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(6))

    def gains(self):
        scale=self.raw.new_tensor([.5,1.5,2.,1.5,2.,7.])
        return self.raw.sigmoid()*scale + self.raw.new_tensor([0,0,0,0,0,1.])

    def actions(self, v, chase, runner_v, area):
        damp, kp, kv, ka, kd, _ = self.gains().unbind()
        a=torch.stack((-damp*v, kp*chase+kv*(runner_v-v),ka*area-kd*v),dim=-2)
        return a/(1+torch.linalg.vector_norm(a,dim=-1,keepdim=True)/8)

    def filter(self, context, actions, valid):
        # context [N,T,4,2] = delayed own velocity, runner offset/velocity, area offset.
        safe=context.masked_fill(~valid[...,None,None],0.)
        obs=actions.masked_fill(~valid[...,None],0.)
        mu=self.actions(*safe.unbind(-2)); sigma=self.gains()[-1]
        emission=-.5*((obs[:,:,None]-mu)/sigma).square().sum(-1)-torch.log(2*math.pi*sigma.square())
        logp=context.new_full((len(valid),3),-math.log(3)); before=[]; nll=[]
        for evidence, seen in zip(emission.unbind(1),valid.unbind(1),strict=True):
            pred=torch.logaddexp(logp+math.log(.92),logp.new_tensor(math.log(.08/3)))
            joint=pred+evidence
            z=joint.logsumexp(1,keepdim=True)
            before.append(pred.exp());nll.append(torch.where(seen,-z.squeeze(-1),0.))
            logp=torch.where(seen[:,None],joint-z,logp)
        return dict(logp=logp, before=torch.stack(before,1), nll=torch.stack(nll,1), mu=mu, emission=emission)

    def rollout(self, release_pos, release_v, anchor, past_context, past_valid, receiver_xy, receiver_v,
                proposal):
        # receiver_* include t=0. Paths are in original field yards. Only the
        # frozen receiver forecast supplies runner context at/after release.
        pos=[release_pos[:,None].expand(-1,3,-1)]; vel=[release_v[:,None].expand(-1,3,-1)]
        for tick in range(proposal.shape[1]):
            delayed=tick-2
            if delayed<0:
                a=self.actions(*past_context[:,tick].unbind(-2)).masked_fill(~past_valid[:,tick,None,None],0.)
            else:
                p,v=pos[delayed],vel[delayed]
                all_actions=self.actions(v,receiver_xy[:,delayed,None]-p,receiver_v[:,delayed,None],anchor[:,None]-p)
                a=all_actions.diagonal(dim1=1,dim2=2).transpose(1,2)
            pos.append(pos[-1]+DT*vel[-1]+.5*(DT**2)*a)
            vel.append(vel[-1]+DT*a)
        offset=torch.stack(pos[1:],dim=2)-proposal[:,None]
        return .15*offset/(1+torch.linalg.vector_norm(offset,dim=-1,keepdim=True)/8)


class Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,3))
        nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x, log_evidence, paths):
        p=(self.layers(x)+log_evidence).softmax(-1)
        return (p[:,:,None,None]*paths).sum(1),p
