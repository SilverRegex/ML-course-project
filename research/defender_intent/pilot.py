"""Train matched defender experts on frozen proposals, seal release forecasts, then audit outcomes."""
import argparse
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from data import HERE, ROOT, OUT, EX, KEY, PLAY, TRACK, NAMES, PROTOCOL, MANIFEST, check, sha, save, sources, split, truth, hindsight, support
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors

ARMS=('mean_only','supervised')


class Experts(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(inputs,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.gate=nn.Linear(48,4)
        self.coefficients=nn.Linear(48,40)
        nn.init.zeros_(self.coefficients.weight); nn.init.zeros_(self.coefficients.bias)

    def forward(self,x,basis,available):
        state=self.trunk(x)
        logits=self.gate(state).masked_fill(~available,-torch.inf)
        p=logits.softmax(1)
        coeff=2*self.coefficients(state).reshape(-1,4,5,2).tanh()
        experts=torch.einsum('ntj,nkjc->nktc',basis,coeff)
        mean=torch.einsum('nk,nktc->ntc',p,experts)
        return mean, experts, p, logits


def tensor_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


def fit(s,q,target,arm):
    torch.random.default_generator.manual_seed(731)
    model=Experts(s.x.shape[1]); initial=tensor_hash(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    gen=np.random.default_rng(731); order_hash=hashlib.sha256()
    x,basis,available,mask,y=map(torch.from_numpy,(s.x,s.basis,s.available,s.mask,target))
    if arm=='supervised': responsibilities=torch.from_numpy(q.astype('float32'))
    updates=0; history=[]; start=time.monotonic()
    for epoch in range(20):
        order=gen.permutation(len(x)); order_hash.update(order.astype('<i8').tobytes());total=0.;coords=0
        for begin in range(0,len(x),256):
            ids=order[begin:begin+256]; valid=mask[ids]
            mean,paths,p,logits=model(x[ids],basis[ids],available[ids])
            n=2*valid.sum(); error=(mean-y[ids])[valid]; marginal=error.square().sum()/n
            loss=marginal
            if arm=='supervised':
                w=responsibilities[ids]
                error2=(paths-y[ids,None]).square().sum(-1)
                specialized=(w[:,:,None]*error2*valid[:,None]).sum()/n
                logp=logits.log_softmax(1).masked_fill(~available[ids],0.)
                gate_loss=-(w*logp).sum(1).mean()
                loss=marginal+.5*specialized+.2*gate_loss
            check(torch.isfinite(loss),'Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            updates+=1; total+=error.detach().square().sum().item();coords+=int(n)
        check(coords==2*s.horizon.sum(),'Incomplete training exposure')
        history.append(total/coords)
        if (epoch+1)%5==0: print(f'{arm} pass {epoch+1}/20 training marginal MSE {history[-1]:.6f}',flush=True)
    artifact=OUT/(arm+'.pt'); final=tensor_hash(model); check(initial!=final,'No optimizer change')
    with artifact.open('xb') as f: torch.save(dict(arm=arm,protocol=PROTOCOL,inputs=s.x.shape[1],state=model.state_dict()),f)
    return dict(parameters=sum(p.numel() for p in model.parameters()),initial_sha256=initial,final_sha256=final, checkpoint_sha256=sha(artifact),
                updates=updates,fit_seconds=time.monotonic()-start,permutation_sha256=order_hash.hexdigest(),training_marginal_mse=history)


@torch.inference_mode()
def inference(s,arm,info):
    path=OUT/(arm+'.pt');check(sha(path)==info['checkpoint_sha256'],'Changed model')
    state=torch.load(path,weights_only=True,map_location='cpu'); model=Experts(state['inputs']).eval();model.load_state_dict(state['state'])
    check(state['protocol']==PROTOCOL and state['arm']==arm and tensor_hash(model)==info['final_sha256'],'Model identity')
    mean,paths,p,_=model(*(torch.from_numpy(v) for v in (s.x,s.basis,s.available)))
    mean,paths,p=mean.numpy(),paths.numpy(),p.numpy()
    check(np.isfinite(mean).all() and np.isfinite(paths).all() and np.isfinite(p).all() and np.allclose(p.sum(1),1) and not p[~s.available].any(),'Nonfinite/invalid legal prediction')
    return mean,paths,p


def apply(s,correction):
    forecast=s.proposals.copy()
    forecast[s.eligible] += correction*s.signs[:,None,:]
    return forecast[s.row,s.step]


def class_prior(q,train_available,test_available):
    prior=np.zeros((len(test_available),4))
    for a in np.unique(test_available,axis=0):
        train=(train_available==a).all(1); idx=(test_available==a).all(1)
        mass=q[train].mean(0) if train.any() else q.mean(0)
        allowed=mass*a;prior[idx]=allowed/allowed.sum()
    return prior


def calibration(p,q):
    p=p.astype(float); p=p/p.sum(1,keepdims=True); hard=q.argmax(1); guess=p.argmax(1)
    top=p.max(1); hit=guess==hard; bins=[]
    for k in range(10):
        selected=np.minimum((10*top).astype(int),9)==k
        if selected.any():
            bins.append(dict(lower=k/10,upper=(k+1)/10,n=int(selected.sum()),confidence=float(top[selected].mean()),accuracy=float(hit[selected].mean())))
    targets=np.eye(4)[hard]
    return dict(soft_cross_entropy=float(-(q*np.log(p.clip(1e-15,1))).sum(1).mean()),soft_brier=float(np.square(p-q).sum(1).mean()),
                hard_brier=float(np.square(p-targets).sum(1).mean()),top1_accuracy=float(hit.mean()),
                confidence_ece=float(sum(b['n']*abs(b['accuracy']-b['confidence']) for b in bins)/len(p)),reliability=bins,
                hard_fraction=targets.mean(0).tolist(),soft_fraction=q.mean(0).tolist(),mean_predicted=p.mean(0).tolist(),
                confusion_true_by_predicted=np.bincount(4*hard+guess,minlength=16).reshape(4,4).tolist())


def score(s,forecasts,y):
    err={name:squared_errors(xy-y) for name,xy in forecasts.items()}
    f=s.rows; eligible=np.isin(s.row,s.eligible); second=eligible & (f.frame_id.to_numpy() >= ((f.horizon.to_numpy()+1)//2))
    masks=dict(all=np.ones(len(f),bool),long_defenders=eligible,long_defender_second_half=second,unchanged=~eligible,week17=f.week.eq(17),week18=f.week.eq(18))
    scores={k:{a:pooled_rmse(e[v]) for a,e in err.items()} for k,v in masks.items()}
    comparisons={}
    for group in ('all','long_defenders','long_defender_second_half'):
        keep=masks[group]; games=f.game_id.to_numpy()[keep]; comparisons[group]={}
        for a,b in [('supervised','mean_only'),('supervised','champion'),('mean_only','champion')]:
            contrast=paired_game_bootstrap(err[a][keep],err[b][keep],games,resamples=2000,seed=0)
            diff=pd.Series(err[b][keep]-err[a][keep]).groupby(games).sum().to_numpy()
            comparisons[group][a+'_vs_'+b]=dict(contrast,wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()))
    frame=pd.DataFrame({'game_id':f.game_id,'coordinates':2,**{k+'_sse':v for k,v in err.items()}})
    frame.groupby('game_id',sort=True).sum().to_csv(HERE/'games.csv',float_format='%.17g')
    return scores,comparisons,{k:int(v.sum()) for k,v in masks.items()}


def replay_metadata(s, receipt):
    # The original post-fit report failed after both states and legal predictions
    # were sealed. Recover verifiable facts from those artifacts without refitting.
    check(receipt['protocol_sha256'] == PROTOCOL, 'Incompatible sealed forecasts')
    order_hash=hashlib.sha256(); gen=np.random.default_rng(731)
    for _ in range(20): order_hash.update(gen.permutation(len(s.x)).astype('<i8').tobytes())
    result={}
    for arm in ARMS:
        path=OUT/(arm+'.pt'); check(sha(path)==receipt['states'][arm], 'Sealed state changed')
        state=torch.load(path, weights_only=True, map_location='cpu')
        torch.random.default_generator.manual_seed(731); model=Experts(s.x.shape[1]); initial=tensor_hash(model)
        model.load_state_dict(state['state']); final=tensor_hash(model)
        check(initial!=final and state['arm']==arm and state['protocol']==PROTOCOL,'Sealed fit identity')
        result[arm]=dict(parameters=sum(p.numel() for p in model.parameters()),initial_sha256=initial,final_sha256=final,
                         checkpoint_sha256=sha(path),updates=20*((len(s.x)+255)//256),permutation_sha256=order_hash.hexdigest(),
                         fit_seconds=None,update_count_source='20 logged complete epochs and fixed batch schedule')
    return result


def run(replay=False):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Empty CUDA_VISIBLE_DEVICES required')
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    start=time.monotonic(); m,obs=sources(); s=split('train',m,obs); y=truth(s,'train',m);q,target=hindsight(s,y)
    counted=support(s,q); support_file=HERE/'training_support.json'
    if not support_file.exists(): save(support_file,dict(protocol_sha256=PROTOCOL,**counted))
    check(json.loads(support_file.read_bytes())==dict(protocol_sha256=PROTOCOL,**counted),'Published tag support differs')
    if not counted['supported']:
        print('Stopping on prespecified support gate',flush=True);return
    if replay:
        saved_receipt=json.loads((OUT/'forecast_receipt.json').read_bytes())
        metadata=replay_metadata(s,saved_receipt)
    else:
        print('Accepted support. Beginning two fixed fits.',flush=True)
        metadata={a:fit(s,q if a=='supervised' else None,target,a) for a in ARMS}
    check(all(metadata['supervised'][k]==metadata['mean_only'][k] for k in ('parameters','initial_sha256','permutation_sha256','updates')),'Arms differ in capacity, initialization or exposure')
    train_games=set(s.rows.game_id); training_avail=s.available.copy();prior_q=q.copy()
    del s,y,q,target;gc.collect()
    s=split('dev',m,obs);check(not train_games.intersection(s.rows.game_id),'Training/development overlap')
    print('Both fitted checkpoints sealed. Locking marginal forecasts before development truth.',flush=True)
    pred=s.rows[KEY+['week','horizon','player_role']].copy(); pred[['champion_x','champion_y']]=s.rows[['pred_x','pred_y']].to_numpy()
    gates=s.tracks.iloc[s.eligible][TRACK+['horizon']].reset_index(drop=True);gates['runner_nfl_id']=s.runner_id
    expert_paths=None
    priors=class_prior(prior_q,training_avail,s.available)
    probabilities={'train_prior':priors}; timings={}; start_pred=time.monotonic()
    for arm in ARMS:
        t=time.monotonic(); mean,paths,p=inference(s,arm,metadata[arm]);timings[arm]=time.monotonic()-t
        repeat,_,pp=inference(s,arm,metadata[arm]);check(np.array_equal(mean,repeat) and np.array_equal(p,pp),'Reload determinism')
        pred[[arm+'_x',arm+'_y']]=apply(s,mean); probabilities[arm]=p
        if arm=='supervised': expert_paths=paths
    for arm,p in probabilities.items():
        for k,name in enumerate(NAMES):gates[arm+'_'+name]=p[:,k]
    dest=OUT/'predictions.parquet';gdest=OUT/'release_probabilities.parquet'
    if not replay:
        pred.to_parquet(dest,index=False);gates.to_parquet(gdest,index=False)
    snapshot=dict(protocol_sha256=PROTOCOL,prediction_sha256=sha(dest),probabilities_sha256=sha(gdest),states={a:metadata[a]['checkpoint_sha256'] for a in ARMS})
    if replay:
        check(snapshot == saved_receipt, 'Release-time forecast receipt changed')
    else:
        save(OUT/'forecast_receipt.json',snapshot)
    frozen=pd.read_parquet(dest);check(frozen.equals(pred) and pd.read_parquet(gdest).equals(gates),'Saved forecast/keys changed'); del pred
    forecasts={a:frozen[[a+'_x',a+'_y']].to_numpy() for a in ('champion',*ARMS)}
    y=truth(s,'dev',m); q,target=hindsight(s,y)
    archive=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
    check(sha(archive)==m['direct_replay']['archived_predictions_sha256'],'Wrong archived predictions'); original=pd.read_parquet(archive).sort_values(KEY,ignore_index=True)
    check(original[KEY].equals(frozen[KEY]) and np.array_equal(original[['x','y']],y),'Archive/truth mismatch')
    delta=float(np.abs(forecasts['champion']-original[['pred_x','pred_y']].to_numpy()).max());check(delta<=2e-4,'Champion proposal replay mismatch')
    score_table,paired,counts=score(s,forecasts,y);check(abs(score_table['all']['champion']-m['direct_replay']['rmse_yards'])<1e-12,'Champion RMSE mismatch')
    other=~np.isin(s.row,s.eligible);check(all(np.array_equal(forecasts[a][other],forecasts['champion'][other]) for a in ARMS),'Unchanged rows moved')
    cal={name:calibration(p,q) for name,p in probabilities.items()}
    # Diagnostic only. Min selects one *available* expert per defender across the entire path.
    errors=((expert_paths-target[:,None])**2).sum(-1); costs=(errors*s.mask[:,None]).sum(2)
    best=np.where(s.available,costs,np.inf).argmin(1);diagnostics={}
    for label,value in [('hindsight_responsibility',np.einsum('nk,nktc->ntc',q,expert_paths)),('best_available_trajectory',expert_paths[np.arange(len(best)),best])]:
        e=squared_errors(apply(s,value)-y);diagnostics[label]=dict(all=pooled_rmse(e),long_defenders=pooled_rmse(e[~other]))
    diagnostic_tags=gates[TRACK].copy()
    for i,name in enumerate(NAMES):diagnostic_tags['hindsight_'+name]=q[:,i]
    diagnostic_tags['oracle_expert']=best
    if replay:
        check(pd.read_parquet(OUT/'diagnostic_tags.parquet').equals(diagnostic_tags),'Diagnostic rows changed')
    else:
        diagnostic_tags.to_parquet(OUT/'diagnostic_tags.parquet',index=False)
    check(sha(dest)==snapshot['prediction_sha256'] and sha(gdest)==snapshot['probabilities_sha256'],'Legal output changed after diagnosis')
    result=dict(protocol_sha256=PROTOCOL,manifest_sha256=MANIFEST,champion_checkpoint_sha256=m['checkpoint_sha256'],archive_sha256=sha(archive),
                max_champion_abs_difference_yards=delta,class_order=NAMES,training_support_sha256=sha(support_file),development_support=support(s,q),
                fitted=metadata,marginal_scores=score_table,paired_game_intervals=paired,row_counts=counts,gate_calibration=cal,
                diagnostic_only=diagnostics,development_games=s.rows.game_id.nunique(),development_plays=len(s.rows[PLAY].drop_duplicates()),
                development_tracks=int(len(s.x)),release_feature_width=s.x.shape[1],score_seconds_since_locking_started=time.monotonic()-start_pred,
                inference_seconds_after_feature_construction=timings,prediction_receipt=snapshot,
                criterion_passed=bool(paired['all']['supervised_vs_mean_only']['ci95_low_yards']>0 and paired['all']['supervised_vs_champion']['improvement_yards']>=.005),
                meets_point45=score_table['all']['supervised']<=.45,elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cpu_threads=2,report_from_sealed_checkpoints=replay,
                dependencies={k:version(k) for k in ('torch','numpy','pandas','pyarrow')},source_sha256={p.name:sha(p) for p in [HERE/'data.py',HERE/'pilot.py']})
    save(HERE/'result.json',result)
    check(sum(p.stat().st_size for d in (HERE,OUT) for p in d.rglob('*') if p.is_file())<120_000_000,'Artifact budget exceeded')
    print(json.dumps(dict(scores=score_table['all'],paired=paired['all'],diagnostics=diagnostics)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Publish report from previously sealed fits and legal forecasts')
    run(parser.parse_args().replay)
