"""Exact one-step hypergradients for positive origin/role/frame gradient weights."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from prepare import GROUPS, HERE, PROTOCOL, RUNTIME, decode_postrelease, origins, packed_mean, require, setup, sha

RATE=1e-4
BETA1=.9
BETA2=.99


def group_weights(logits,p):
    a=logits.tanh()
    return 1+.45*(a-p@a)


def hypergradient(logits,p,alignment,factor):
    # d(sum_i p_i w_i g_i)/d(logit_j) = .45*p_j*(1-a_j²)*(g_j - sum_i p_i g_i).
    return -factor*.45*p*(1-logits.tanh().square())*(alignment-p@alignment)


def derivative_check():
    rng=np.random.default_rng(3127)
    def rand(shape):return torch.tensor(rng.normal(size=shape),dtype=torch.double)
    p=torch.arange(1,9,dtype=torch.double)/36
    logits,g,theta,previous=rand((8,)),rand((8,13)),rand((13,)),rand((13,))
    target,h=rand((13,)),rand((13,)).abs()+.3
    def lookahead(l):return theta-.04*(.7*previous+.3*((p*group_weights(l,p))@g))/h
    def loss(l):return .5*(lookahead(l)-target).square().sum()
    exact=hypergradient(logits,p,g@((lookahead(logits)-target)/h),.04*.3)
    unit=torch.eye(8,dtype=torch.double)*1e-5
    numeric=torch.stack([(loss(logits+d)-loss(logits-d))/(2e-5) for d in unit]);delta=float((exact-numeric).abs().max())
    require(delta<1e-8,'One-step optimizer derivative failed central differences')
    return delta


def flatgrad(loss,params,retain=False):
    return parameters_to_vector(torch.autograd.grad(loss,params,retain_graph=retain)).detach()


def tracks(which,offsets):
    return np.concatenate([np.arange(offsets[p],offsets[p+1]) for p in which])


def group_grads(model,b,ix,params):
    ex=ix[b.eligible[ix].numpy()]
    mean=packed_mean(model,torch.cat((b.states[ix],b.early_states[ex])),slice(None))
    values=[];group_ids=[]
    for origin,rows,pred,shift,anchor in [(0,ix,mean[:len(ix)],0,b.anchor),(1,ex,mean[len(ix):],4,b.early_anchor)]:
        xy=decode_postrelease(pred,shift,anchor[rows],b.sign[rows],b.target_mean,b.target_std)
        frame=torch.arange(xy.shape[1])[None,:]
        mask=frame<b.horizon[rows,None]
        group_ids.append((4*origin+2*b.receiver[rows,None].long()+frame.ge(10).long())[mask])
        values.append((xy[mask]-b.true_xy[rows,:xy.shape[1]][mask]).square().mean(-1))
    ids=torch.cat(group_ids); errors=torch.cat(values);counts=torch.bincount(ids,minlength=8)
    totals=torch.zeros(8,dtype=errors.dtype).scatter_add(0,ids,errors)
    losses=totals/counts.clamp_min(1)
    # One scalar loss per group, all from one matched forward and one shared decoder.
    grads=torch.stack([flatgrad(loss,params,i<7) for i,loss in enumerate(losses)])
    return grads,counts,losses.detach()


def outer_grad(model,b,ix,params):
    mean=packed_mean(model,b.states[ix],slice(None));xy=decode_postrelease(mean,0,b.anchor[ix],b.sign[ix],b.target_mean,b.target_std)
    mask=torch.arange(48)[None,:]<b.horizon[ix,None]
    loss=(xy[mask]-b.true_xy[ix][mask]).square().mean()
    return flatgrad(loss,params),float(loss.detach()),int(mask.sum())


def order_batches(rows,seed):
    order=np.random.default_rng(seed).permutation(rows)
    return [order[i:i+64] for i in range(0,len(order),64)]


def outer_batches(rows):
    cycle=0
    while True:
        yield from order_batches(rows,20262128+cycle)
        cycle+=1


def run(arm):
    setup();check=derivative_check();started=time.monotonic();cpu=time.process_time()
    prep=json.loads((RUNTIME/'preparation.json').read_bytes());require(sha(RUNTIME/'training.pt')==prep['training_state_sha256'],'Training states changed')
    b=SimpleNamespace(**torch.load(RUNTIME/'training.pt',map_location='cpu',weights_only=True)); ck=origins.load_checkpoint(origins.CHECKPOINT)
    model=origins.ChampionModel().eval().requires_grad_(False);model.load_state_dict(ck['state_dict'])
    for module in (model.pred_sequence_layer,model.head.model,model.head.head_mu):module.requires_grad_(True)
    named={name:p for name,p in model.named_parameters() if p.requires_grad};params=list(named.values())
    theta=parameters_to_vector(params).detach();dim=len(theta);require(dim==407362,'Unexpected decoder scope')
    v=torch.zeros_like(theta);m=torch.zeros_like(theta);ema=theta.clone();logits=torch.zeros(8,dtype=torch.double,requires_grad=True)
    opt=torch.optim.Adam([logits],lr=.025,betas=(.9,.999),eps=1e-8)
    offsets=np.r_[0,b.counts.numpy().cumsum()]; inner=np.flatnonzero(~b.outer.numpy());feedback=np.flatnonzero(b.outer.numpy())
    require(len(inner)+len(feedback)==12544 and not np.intersect1d(inner,feedback).size,'Training and feedback play overlap')
    feed=outer_batches(feedback);step=0;counts_all=torch.zeros(8,dtype=torch.long);weighted=torch.zeros(8,dtype=torch.double)
    history=[];epoch_reports=[]
    for ep in range(3):
        inner_hash=hashlib.sha256(); outer_hash=hashlib.sha256();ep_outer_rows=0;ep_outer_sse=0.;ep_inner_counts=torch.zeros(8,dtype=torch.long)
        for inner_ids in order_batches(inner,20261128+ep):
            outer_ids=next(feed);inner_hash.update(inner_ids.astype('<i8').tobytes());outer_hash.update(outer_ids.astype('<i8').tobytes())
            g,counts,losses=group_grads(model,b,tracks(inner_ids,offsets),params)
            step+=1;p=counts.double()/counts.sum();w=group_weights(logits.detach(),p)
            require(abs(float(p@w)-1)<1e-12 and .1-1e-12<=float(w.min())<=float(w.max())<=1.9+1e-12,'Invalid normalized weights')
            with torch.no_grad():
                v.lerp_(p.float()@g.square(),1-BETA2);denom=(v/(1-BETA2**step)).sqrt()+1e-8
                m.lerp_((p*w).float()@g,1-BETA1)
                theta.mul_(1-RATE*.0001).addcdiv_(m,denom,value=-RATE/(1-BETA1**step))
                for param,buf in zip(params,theta.split([z.numel() for z in params]),strict=True):param.copy_(buf.view_as(param))
                ema.lerp_(theta,.01)
            outer,fb_loss,nrow=outer_grad(model,b,tracks(outer_ids,offsets),params)
            hyper=hypergradient(logits.detach(),p,(g@(outer/denom)).double(),RATE*(1-BETA1)/(1-BETA1**step))
            require(torch.isfinite(hyper).all() and np.isfinite(fb_loss),'Nonfinite feedback gradient')
            ep_outer_rows+=nrow;ep_outer_sse+=nrow*fb_loss;counts_all+=counts;weighted+=counts*w;ep_inner_counts+=counts
            if arm=='learned':
                opt.zero_grad(set_to_none=True);logits.grad=hyper;opt.step()
                with torch.no_grad():logits.clamp_(-2,2)
            history.append(dict(step=step,rows=counts.tolist(),weights=w.tolist(),logits_after=logits.detach().tolist(),
                                feedback_mse=fb_loss,hypergradient=hyper.tolist(),group_mse=losses.tolist()))
            if step%50==0: print(arm,'step',step,'seconds',round(time.monotonic()-started,1),flush=True)
        epoch_reports.append(dict(epoch=ep+1,inner_order_sha256=inner_hash.hexdigest(),outer_order_sha256=outer_hash.hexdigest(),
                                  group_rows=ep_inner_counts.tolist(),feedback_rows=ep_outer_rows,feedback_prequential_mse=ep_outer_sse/ep_outer_rows))
    with torch.no_grad():
        for param,buf in zip(params,ema.split([z.numel() for z in params]),strict=True):param.copy_(buf.view_as(param))
    changed={k for k,v in model.state_dict().items() if not torch.equal(v,ck['state_dict'][k])}
    require(changed==set(named) and step==3*((len(inner)+63)//64),'Unexpected learned parameters or updates')
    output=RUNTIME/arm;output.mkdir(exist_ok=False)
    dest=output/'final_ema.pt';torch.save(dict(arm=arm,source_sha256=origins.CHECKPOINT_SHA,updates=step,
                 protocol_sha256=PROTOCOL,decoder_state={k:v.detach() for k,v in named.items()}),dest)
    trace=output/'weight_trace.json';trace.write_text(json.dumps(history,separators=(',',':'),allow_nan=False)+'\n')
    actual_p=counts_all.double()/counts_all.sum();final=group_weights(logits.detach(),actual_p)
    receipt=dict(arm=arm,updates=step,epochs=epoch_reports,trainable_parameters=dim,changed_tensors=sorted(changed),
                 groups=GROUPS,group_rows=counts_all.tolist(),exposure_weighted_mean_weights=(weighted/counts_all).tolist(),
                 final_weights_at_training_exposure=final.tolist(),final_logits=logits.detach().tolist(),
                 finite_difference_max_abs_error=check,protocol_sha256=PROTOCOL,training_state_sha256=prep['training_state_sha256'],
                 checkpoint_sha256=sha(dest),weight_trace_sha256=sha(trace),script_sha256=sha(Path(__file__)),
                 cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-started,threads=torch.get_num_threads())
    (output/'fit.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n');print(arm,'completed',step,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('arm',choices=['constant','learned']);run(parser.parse_args().arm)
