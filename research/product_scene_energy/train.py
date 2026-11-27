"""Build release features once in RAM and fit each of three full-budget energy objectives."""
import hashlib
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import torch
from study import (ARMS, CONTROL_SHA, HEAD_CODE, HERE, OUT, PROTOCOL, ROOT, UP, UP_FIT, SceneHead,
                   objective, read, require, serving, setup, sha, state_digest, write_json)
from research.role_corridor_energy.fit import training_data


def checked_product():
    tests=HERE/'test_product.py';impl=HERE/'product.py';start=time.monotonic()
    while not tests.is_file() or not impl.is_file():
        if time.monotonic()-start>1800:raise RuntimeError('Numerical acceptance files pending; controls already saved')
        print('Waiting for coordinator numerical checks before product fit',flush=True);time.sleep(15)
    pins={p.name:sha(p) for p in (impl,tests)};log=OUT/'numerical.log'
    args=[sys.executable,'-B','-m','pytest','-q','-o','addopts=','-p','no:cacheprovider','--basetemp='+str(OUT/'test_tmp'),str(tests)]
    with log.open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
    require(pins=={p.name:sha(p) for p in (impl,tests)},'Numerical files changed during acceptance')
    line=log.read_text().strip().splitlines()[-1];require('passed' in line and 'skipped' not in line,'Numerical tests incomplete')
    write_json(OUT/'numerical.json',dict(command=args,summary=line,sha256=pins,log_sha256=sha(log)))
    from product import product_energy
    print('Product numerical acceptance:',line,flush=True)
    return product_energy


def fit_arm(arm, x, y, length, count, loss_fn, parent):
    torch.random.default_generator.manual_seed(37);rng=np.random.default_rng(37);head=SceneHead();initial=state_digest(head.state_dict())
    require(initial==parent['initial_sha256'],'Head initialization differs')
    opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001);orders=hashlib.sha256(); epochs=[];ts=time.monotonic();cpu=time.process_time()
    for epoch in range(1,9):
        order=rng.permutation(len(count));orders.update(order.tobytes());rows=0;total=0.
        for ix in order.reshape(-1,64):
            p=int(count[ix].max());atoms,logits,mask=head(x[ix,:p],length[ix,:p]);target=y[ix,:p,:mask.shape[2]]
            loss=loss_fn(atoms,logits,target,mask);require(torch.isfinite(loss),'Nonfinite training energy')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step()
            n=int(mask.sum());rows+=n;total+=float(loss.detach())*n
        require(rows==498849,'Training exposure changed');epochs.append(dict(epoch=epoch,updates=196,rows=rows,objective=total/rows))
        print(f'{arm} {epoch}/8, {196*epoch} updates, objective={total/rows:.8f}, {time.monotonic()-ts:.1f}s',flush=True)
    dest=OUT/'fit'/f'{arm}.pt';state=head.state_dict();sd=state_digest(state)
    delta=None
    if arm=='player_energy':
        original=torch.load(UP/'player_energy.pt',map_location='cpu',weights_only=True)['state_dict'];require(state.keys()==original.keys(),'Marginal schema changed')
        delta=max(float((state[k]-original[k]).abs().max()) for k in state)
        require(delta==0.,f'Full-budget marginal differs from published head by {delta}');require(epochs==parent['epochs'],'Marginal per-pass objective differs')
    torch.save(dict(arm=arm,state_dict=state,protocol_sha256=PROTOCOL,role_sha256=serving.ROLE_SHA,corridor_sha256=serving.HEAD_SHA),dest)
    r=dict(epochs=epochs,updates=1568,parameters=sum(p.numel() for p in head.parameters()),initial_sha256=initial,shuffle_sha256=orders.hexdigest(),checkpoint_sha256=sha(dest),state_tensor_sha256=sd,
           max_abs_parameter_difference_to_published_marginal=delta,seconds=time.monotonic()-ts,cpu_seconds=time.process_time()-cpu)
    require(all(r[k]==parent[k] for k in ('initial_sha256','shuffle_sha256','parameters','updates')),'Changed training conditions')
    write_json(OUT/'fit'/f'{arm}.json',r);return r


def main():
    setup(); dest=OUT/'fit';dest.mkdir(parents=True,exist_ok=False)
    pt=ROOT/'runtime/role_corridor_energy/fit/fit.json';require(sha(pt)==UP_FIT and sha(UP/'player_energy.pt')==CONTROL_SHA,'Prior control receipt changed')
    prior=read(pt);require(all(sha(ROOT/k)==v for k,v in prior['code_sha256'].items()),'Release/training source changed')
    x,y,length,count,info=training_data();require(all(prior['training'][k]==v for k,v in info.items() if k!='seconds'),'Training rows, files or roster mismatch')
    data_hash={name:hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest() for name,a in [('features',x.numpy()),('residuals',y.numpy()),('length',length.numpy()),('player_counts',count)]}
    fits={}
    for arm in ARMS:
        loss_fn=checked_product() if arm=='product_energy' else lambda atoms,logits,target,mask: objective(arm,atoms,logits,target,mask)
        fits[arm]=fit_arm(arm,x,y,length,count,loss_fn,prior['fits']['player_energy'])
    sources=[HERE/'train.py',HERE/'product.py',HERE/'test_product.py',HERE/'study.py',UP/'release_data.py',UP/'fit.py',Path(serving.__file__),ROOT/'research/flight_corridor/features.py',ROOT/'research/joint_energy_decoder/scene.py',ROOT/'src/nfl_primary_path_scores.py']
    write_json(dest/'fit.json',dict(protocol_sha256=PROTOCOL,role_sha256=serving.ROLE_SHA,corridor_sha256=serving.HEAD_SHA,normalization_sha256=serving.NORM_SHA,
        published_control_sha256=CONTROL_SHA,training=info,training_tensor_sha256=data_hash,number_of_training_data_copies_on_disk=0,fits=fits,
        numerical_acceptance=read(OUT/'numerical.json'),code_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},core_affinity=sorted(os.sched_getaffinity(0)),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__': main()
