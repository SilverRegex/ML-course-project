"""Fit fixed-budget matched decoders, lock release forecasts, then verify raw scores."""
import argparse
import copy
import gc
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from solver import Decoder,OUT,HERE
from data import ROOT, build, inputs, training_target, origin, require, sha, EXTRACT, corridor
from analyze_leading import paired_game_bootstrap

PROTOCOL='5257cad60fa49ba116d076ef2b29f824213aec707edebeb701c484241d659b36'
KEY=['game_id','play_id','nfl_id','frame_id']


def digest_state(model):
    h=hashlib.sha256()
    for k,p in model.state_dict().items(): h.update(k.encode()); h.update(p.numpy().tobytes())
    return h.hexdigest()


def fit_arm(arm,data,targets):
    start=time.monotonic();torch.random.default_generator.manual_seed(731)
    model=Decoder(data.features.shape[1],arm); init=digest_state(model); ema=copy.deepcopy(model).requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(731); order_digest=hashlib.sha256(); updates=0; losses=[]
    for epoch in range(12):
        order=rng.permutation(len(targets)); order_digest.update(order.astype('<i8').tobytes()); sse=0.; count=0
        for ids in np.array_split(order,np.arange(256,len(order),256)):
            x,p,n,v,a=data.batch(ids); actual=model(x,p,n,v,a)
            mask=torch.arange(p.shape[1])[None]<n[:,None]; error=(actual-targets[ids])[mask]
            loss=error.square().mean();opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for q,b in zip(ema.parameters(),model.parameters(),strict=True): q.lerp_(b,.01)
            sse+=float(loss.detach())*error.numel(); count+=error.numel(); updates+=1
        require(count==2*498849,'Training exposure mismatch'); losses.append(sse/count)
        print(f'{arm}: {epoch+1}/12, {updates} steps, training MSE {sse/count:.6f}, {time.monotonic()-start:.1f}s',flush=True)
    path=OUT/f'{arm}.pt'; torch.save(dict(state_dict=ema.state_dict(),inputs=data.features.shape[1],arm=arm,protocol=PROTOCOL,champion_sha256=origin.CHECKPOINT_SHA),path)
    return dict(updates=updates,parameters=sum(p.numel() for p in model.parameters()),init_hash=init,order_hash=order_digest.hexdigest(),weight_sha256=sha(path),losses=losses,fit_seconds=time.monotonic()-start)


@torch.inference_mode()
def infer(data,s,arm,initial=False):
    model=Decoder(data.features.shape[1],arm).eval()
    if not initial:
        ck=torch.load(OUT/f'{arm}.pt',map_location='cpu',weights_only=True)
        require(ck['arm']==arm and ck['protocol']==PROTOCOL and ck['champion_sha256']==origin.CHECKPOINT_SHA,'Wrong checkpoint')
        model.load_state_dict(ck['state_dict'])
    pred=torch.cat([model(*data.batch(slice(i,i+256))) for i in range(0,len(data.features),256)]).numpy()
    return s.path[s.track,0]+s.axes[s.track,:1]*pred[s.track,s.step-1]


def main():
    import subprocess
    start=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTOCOL and sha(EXTRACT/'manifest.json')==corridor.MANIFEST,'Protocol, extraction or device mismatch')
    require(not list(OUT.glob('*.pt')),'Archive previous fit or use fresh copy before fitting')
    testlog=OUT/'solver_validation.log'
    with testlog.open('w') as stream:
        subprocess.run([sys.executable,'-m','pytest','-q','-p','no:cacheprovider',f'--basetemp={OUT}/tmp/suite',str(HERE/'test_solver.py')],stdout=stream,stderr=subprocess.STDOUT,check=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    manifest=json.loads((EXTRACT/'manifest.json').read_text()); champ,enc,obs,rosters=inputs()
    s,train,train_parity=build('train',champ,enc,obs,rosters['training'],manifest); target=training_target(s,manifest)
    print(f'Data ready: {len(target)} tracks, {train.features.shape[1]} channels, train parity {train_parity:.2g} yards.',flush=True)
    # The two independent fits share read-only tensors via Linux fork; each writes only its own state/log.
    import multiprocessing
    def worker(arm):
        with (OUT/f'{arm}.log').open('w',buffering=1) as f:
            sys.stdout=f; sys.stderr=f; torch.set_num_threads(1)
            rec=fit_arm(arm,train,target); (OUT/f'{arm}_fit.json').write_text(json.dumps(rec,indent=2)+'\n')
    jobs=[multiprocessing.get_context('fork').Process(target=worker,args=(arm,)) for arm in ('direct','solver')]
    for job in jobs: job.start()
    while any(job.is_alive() for job in jobs):
        if any(job.exitcode not in (None,0) for job in jobs):
            for job in jobs:
                if job.is_alive():job.terminate()
            raise RuntimeError('Fit failed; inspect arm logs')
        time.sleep(1)
    for j in jobs: j.join(); require(j.exitcode==0,'Failed training arm')
    fit={arm:json.loads((OUT/f'{arm}_fit.json').read_text()) for arm in ('direct','solver')}
    for name in ['parameters','init_hash','order_hash','updates']:require(fit['direct'][name]==fit['solver'][name],f'Unmatched {name}')
    require(fit['solver']['updates']==1932,'Incomplete fit'); del s,train,target;gc.collect()
    print('States locked. Preparing release-only development data.',flush=True)
    s,data,dev_parity=build('dev',champ,enc,obs,rosters['validation'],manifest); table=s.rows[KEY+['week','player_role']].copy()
    predictions={'champion':s.rows[['pred_x','pred_y']].to_numpy(),'initial_solver':infer(data,s,'solver',True)}
    inference={}
    for arm in ('direct','solver'):
        began=time.monotonic(); predictions[arm]=infer(data,s,arm);inference[arm]=time.monotonic()-began
        require(np.array_equal(infer(data,s,arm),predictions[arm]),'Checkpoint replay changed')
    for arm,p in predictions.items(): table[[arm+'_x',arm+'_y']]=p
    dest=OUT/'predictions.parquet';table.to_parquet(dest,index=False);require(pd.read_parquet(dest).equals(table),'Serialization mismatch')
    print('Full-key forecasts locked before development labels.',sha(dest),flush=True)
    y=corridor.labels(s,'dev',manifest); require(len(y)==62758 and s.rows.game_id.nunique()==32,'Development coverage')
    errors={k:((v-y)**2).sum(1) for k,v in predictions.items()}; scores={}
    pairs=[('solver','direct'),('solver','champion'),('direct','champion'),('solver','initial_solver'),('initial_solver','champion')]
    for label,mask in {'all':np.ones(len(y),bool),'week17':table.week==17,'week18':table.week==18,'receiver':table.player_role.eq('Targeted Receiver'),'defender':table.player_role.eq('Defensive Coverage'),'late':table.frame_id>10}.items():
        g=table.game_id[mask].to_numpy(); comp={}
        for a,b in pairs:
            v=paired_game_bootstrap(errors[a][mask],errors[b][mask],g,2000,0)
            v['wins']=int((pd.Series(errors[b][mask]-errors[a][mask]).groupby(g).sum()>0).sum());comp[a+'_vs_'+b]=v
        scores[label]=dict(rows=int(mask.sum()),games=len(np.unique(g)),rmse={k:float(np.sqrt(x[mask].mean()/2)) for k,x in errors.items()},paired=comp)
    games=pd.DataFrame(errors).assign(game_id=table.game_id,week=table.week,rows=1).groupby(['game_id','week']).sum();games.to_csv(HERE/'games.csv',float_format='%.17g')
    sources=[*HERE.glob('*.py'),HERE/'band.c',HERE/'protocol.md',ROOT/'research/origin_innovation/extract.py',ROOT/'research/phase_corridor/composition.py',ROOT/'research/phase_decoder/model.py',ROOT/'research/flight_corridor/features.py',ROOT/'research/flight_corridor/run.py']
    result=dict(protocol_sha256=PROTOCOL,checkpoint_sha256=origin.CHECKPOINT_SHA,manifest_sha256=corridor.MANIFEST,phase_feature_sha256='beed22c52fbb1d7240dfc89028db95c4b35c8323aae71f4dd09ccf25267a1f79',normalization_sha256=enc.reference and manifest['normalization_sha256'],scores=scores,fits=fit,
                train_proposal_max_abs_yards=train_parity,dev_proposal_max_abs_yards=dev_parity,predictions_sha256=sha(dest),games_sha256=sha(HERE/'games.csv'),cpu_head_inference_seconds=inference,
                wall_seconds=time.monotonic()-start,peak_parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                solver_validation_sha256=sha(testlog),band_binary_sha256=sha(OUT/'band.so'),source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources})
    (HERE/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(scores['all']),flush=True)

if __name__=='__main__': main()
