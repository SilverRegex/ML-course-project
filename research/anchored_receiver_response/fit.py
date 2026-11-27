"""Fit one preregistered head, with independent clipping for its two gradient paths."""
import argparse
import hashlib
import json
import resource
import time

from experiment import (ARMS, CK, HERE, PROTOCOL, RUN, ResponseHead, digest_parameters,
                        losses, np, os, sha, torch, write_json)


def packed_batch(data, ids, tracks):
    ix = torch.as_tensor(np.concatenate([tracks[i] for i in ids]))
    x = {k:data[k][ids] for k in ('rec_base','rec_velocity','ball_gap','length','rec_req','rec_target')}
    x.update({k:data[k][ix] for k in ('def_base','gap','relative_v','def_error')})
    x['di'] = torch.arange(len(ids)).repeat_interleave(torch.tensor([len(tracks[i]) for i in ids]))
    x['center'], x['std'] = data['center'], data['std']
    h = int(x['length'].max())
    for k in ('rec_base','def_base','rec_target','def_error'): x[k] = x[k][:,:h]
    return x


def fit(mode):
    if mode not in ARMS or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha(HERE/'protocol.md')!=PROTOCOL:
        raise ValueError('Invalid fit conditions')
    dest=RUN/(mode+'.pt')
    if dest.exists(): raise FileExistsError(dest)
    start=time.monotonic(); torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.random.default_generator.manual_seed(531)
    rec=json.loads((HERE/'training_data.json').read_text()); path=RUN/'training.npz'
    if sha(path)!=rec['training_sha256'] or rec['checkpoint_sha256']!=CK or rec['protocol_sha256']!=PROTOCOL:
        raise ValueError('Training inputs changed')
    with np.load(path) as a: data={k:torch.from_numpy(a[k]) for k in a.files}
    n=rec['plays']; ids=data['di'].numpy(); starts=np.searchsorted(ids,np.arange(n+1)); tracks=np.split(np.arange(len(ids)),starts[1:-1])
    if not np.all(np.diff(ids)>=0) or int(data['length'].sum())<=0: raise ValueError('Invalid data order')
    head=ResponseHead(mode);initial=digest_parameters(head); prior=[p for k,p in head.named_parameters() if not k.startswith('response.')]
    response=list(head.response.parameters()); opt=torch.optim.AdamW(prior+response,lr=.0015,weight_decay=.0001)
    history=[];updates=0;initmax=0.
    for e in range(20):
        order=np.random.default_rng(28110+e).permutation(n);dr=rr=0;sse=nllsum=0.
        for ids in order.reshape(98,128):
            x=packed_batch(data,ids,tracks); out=head(x)
            if updates==0 and (initmax:=float(out['delta'].detach().abs().max()))!=0: raise ValueError('Initial defender correction is nonzero')
            mse,nll=losses(x,out);loss=mse+.1*nll
            if not loss.isfinite(): raise FloatingPointError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(prior,5.,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(response,5.,error_if_nonfinite=True)
            opt.step(); updates+=1
            count_d=int(x['length'][x['di']].sum());count_r=int(x['length'][x['rec_req']].sum())
            sse+=float(mse.detach())*count_d;nllsum+=float(nll.detach())*count_r;dr+=count_d;rr+=count_r
        if (dr,rr)!=(rec['defender_rows'],rec['receiver_rows']):raise ValueError('Incomplete training exposure')
        history.append(dict(pass_number=e+1,play_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),defender_yards2=sse/dr,
                            receiver_nll_per_coordinate=nllsum/rr,defender_rows=dr,receiver_rows=rr))
        print(f'{mode} {e+1}/20, {updates} updates, {time.monotonic()-start:.1f}s',flush=True)
    for p in head.parameters():
        if not p.isfinite().all():raise FloatingPointError('Nonfinite final weight')
    if updates!=1960 or digest_parameters(head)==initial:raise ValueError('Incomplete training')
    torch.save(dict(mode=mode,state_dict=head.state_dict(),source_sha256=CK,protocol_sha256=PROTOCOL,feature_sha256=rec['training_sha256']),dest)
    write_json(HERE/(mode+'_fit.json'),dict(mode=mode,parameters=sum(p.numel() for p in head.parameters()),updates=updates,epochs=history,
        initial_sha256=initial,final_sha256=digest_parameters(head),prior_sha256=digest_parameters(head,prior_only=True),initial_max_correction_yards=initmax,
        features_sha256=rec['training_sha256'],protocol_sha256=PROTOCOL,weight_sha256=sha(dest),wall_seconds=time.monotonic()-start,
        cpu_seconds=time.process_time(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch_threads=4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=ARMS);fit(p.parse_args().mode)
