"""Fit action emissions, freeze candidate paths, fit matched gates and lock forecasts."""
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
from policy import Gate, Policies
from release_data import HERE, ROOT, OUT, history, previous as data
sys.path.insert(0, str(ROOT/'scripts'))
from analyze_leading import pooled_rmse, squared_errors, paired_game_bootstrap

PROTOCOL='d3c97cefb2aaaabff19563917d992b3b641adb874a8d9c6ccf0bb76c434182bd'
ARMS=('release_only','filtered')
check,sha,save=data.check,data.sha,data.save


def state_hash(model):
    h=hashlib.sha256()
    for k,t in model.state_dict().items():
        h.update(k.encode()); h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def batches(gen,n):
    ids=gen.permutation(n)
    return (ids[i:i+256] for i in range(0,n,256))


def fit_policy(v):
    t=time.monotonic();model=Policies();optimizer=torch.optim.Adam(model.parameters(),lr=.03)
    gen=np.random.default_rng(810);updates=0;per_pass=[]
    for epoch in range(10):
        total=0.;count=0
        for ix in batches(gen,len(v['valid'])):
            obs=v['valid'][ix]; n=int(obs.sum())
            if not n: continue
            out=model.filter(v['context'][ix],v['actions'][ix],obs)
            loss=out['nll'].sum()/n
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);optimizer.step()
            total+=loss.item()*n;count+=n;updates+=1
        per_pass.append(total/count)
        if epoch in (0,4,9): print('history pass',epoch+1,'predictive NLL',per_pass[-1],flush=True)
    model.eval().requires_grad_(False)
    path=OUT/'policies.pt'
    with path.open('xb') as f:torch.save(model.state_dict(),f)
    record=dict(seconds=time.monotonic()-t,updates=updates,predictive_nll_by_pass=per_pass,
                gains_and_noise=model.gains().tolist(),sha256=sha(path),parameters=model.raw.numel())
    save(OUT/'policy_fit.json',record)
    return model,record


@torch.inference_mode()
def candidates(model,v):
    out=model.filter(v['context'],v['actions'],v['valid'])
    paths=model.rollout(*v['rollout'])
    check(torch.isfinite(paths).all() and paths.norm(dim=-1).max()<=1.20001,'Invalid bounded candidate')
    return paths,out


def fit_gate(arm,s,v,paths,evidence,target):
    t=time.monotonic();torch.random.default_generator.manual_seed(811)
    model=Gate(v['features'].shape[1]);ini=state_hash(model);gen=np.random.default_rng(811)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    training=[];updates=0;order=hashlib.sha256();mask=torch.from_numpy(s.mask)
    evidence=evidence if arm=='filtered' else torch.zeros_like(evidence)
    for epoch in range(16):
        total=0.;count=0
        for ix in batches(gen,len(target)):
            order.update(ix.astype('<i8').tobytes()); z,_=model(v['features'][ix],evidence[ix],paths[ix]);
            residual=(z-target[ix])[mask[ix]];loss=residual.square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            total+=residual.detach().square().sum().item();count+=residual.numel();updates+=1
        check(count==2*s.horizon.sum(),'Training exposure mismatch');training.append(total/count)
    weights=OUT/(arm+'.pt');
    with weights.open('xb') as f: torch.save(model.state_dict(),f)
    rec=dict(sha256=sha(weights),parameters=sum(p.numel() for p in model.parameters()),initial_sha256=ini,
             order_sha256=order.hexdigest(),updates=updates,seconds=time.monotonic()-t,training_mse_by_pass=training)
    save(OUT/(arm+'_fit.json'),rec);print(arm,updates,'updates, final training MSE',training[-1],flush=True)
    return rec


def observable(s,v,out,split_name, replay=False):
    # Measure the last PRE-release observation using priors computed strictly before it.
    valid=v['valid']; use=valid.any(1);ix=torch.where(use)[0]; tick=valid.long().mul(torch.arange(1,valid.shape[1]+1)).amax(1)[ix]-1
    e=out['emission'][ix,tick];mu=out['mu'][ix,tick];w=out['before'][ix,tick];a=v['actions'][ix,tick]
    uniform=-torch.logsumexp(e,dim=1)+np.log(3.);filtered=out['nll'][ix,tick]
    last=pd.DataFrame(s.tracks.iloc[s.eligible[ix.numpy()]][data.TRACK].reset_index(drop=True));last['valid_actions']=valid.sum(1)[ix].numpy()
    for name,val in [('uniform_nll',uniform),('filtered_nll',filtered),('uniform_mse',(mu.mean(1)-a).square().mean(1)),
                     ('filtered_mse',((mu*w[:,:,None]).sum(1)-a).square().mean(1))]:last[name]=val.numpy()
    group=last.groupby('game_id',sort=True);summary=group[['uniform_nll','filtered_nll']].sum(); gamecount=group.size().to_numpy();draw=np.random.default_rng(0).integers(0,len(group),size=(2000,len(group)))
    gains=(summary.uniform_nll-summary.filtered_nll).to_numpy(); interval=np.quantile(gains[draw].sum(1)/gamecount[draw].sum(1),[.025,.975]); posterior=out['logp'].exp()
    mu=out['mu'][valid]; pairs={f'{i}_{j}':(mu[:,i]-mu[:,j]).norm(dim=-1) for i,j in [(0,1),(0,2),(1,2)]}
    if split_name=='dev':
        path=OUT/'last_observed_actions.parquet'
        if replay:
            check(pd.read_parquet(path).equals(last),'Last-action replay differs')
        else:
            last.to_parquet(path,index=False)
    return dict(tracks=len(valid),actions=int(valid.sum()),tracks_with_action=int(use.sum()),tracks_with_past_evidence=int((valid.sum(1)>=2).sum()),
                observed_action_count_quantiles=np.quantile(valid.sum(1).numpy(),[0,.25,.5,.75,1]).tolist(),
                held_last_mean={k:float(last[k].mean()) for k in ('uniform_nll','filtered_nll','uniform_mse','filtered_mse')},
                last_log_score_gain=float(gains.sum()/gamecount.sum()),last_log_score_gain_ci95=interval.tolist(),
                action_separation_mean_yards_per_second2={k:float(v.mean()) for k,v in pairs.items()},
                release_posterior_mean=posterior.mean(0).tolist(),release_maxprob_mean=posterior.max(1).values.mean().item(),
                release_winner_counts=torch.bincount(posterior.argmax(1),minlength=3).tolist())


def absolute(s,mean):
    pred=s.proposals.copy();pred[s.eligible]+=mean.numpy()
    return pred[s.row,s.step]


def score(s,frame,m):
    y=data.truth(s,'dev',m);e={};preds={};legal=('champion',*ARMS,'filtered_evidence_off')
    for label in legal:
        preds[label]=frame[[label+'_x',label+'_y']].to_numpy(); e[label]=squared_errors(preds[label]-y)
    archive=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
    check(sha(archive)==m['direct_replay']['archived_predictions_sha256'],'Archive hash mismatch')
    f=pd.read_parquet(archive).sort_values(data.KEY,ignore_index=True)
    check(f[data.KEY].equals(frame[data.KEY]) and np.array_equal(f[['x','y']],y) and np.max(np.abs(f[['pred_x','pred_y']].to_numpy()-preds['champion']))<=2e-4,'Archive/raw mismatch')
    elig=np.isin(s.row,s.eligible);late=elig & (s.rows.frame_id.to_numpy() >= ((s.rows.horizon.to_numpy()+1)//2))
    for label in legal[1:]:check(np.array_equal(preds[label][~elig],preds['champion'][~elig]),'Non-targeted forecasts changed')
    masks=dict(all=np.ones(len(y),bool),eligible=elig,late_eligible=late,unchanged=~elig)
    metrics={g:{a:pooled_rmse(err[keep]) for a,err in e.items()} for g,keep in masks.items()}
    check(len(y)==62758 and abs(metrics['all']['champion']-m['direct_replay']['rmse_yards'])<1e-12,'Wrong full evaluation universe')
    table=pd.DataFrame(dict(game_id=s.rows.game_id,coordinate_count=2,**{k+'_sse':v for k,v in e.items()})).groupby('game_id').sum()
    table.to_csv(HERE/'games.csv',float_format='%.17g');paired={}
    for name in ('all','eligible','late_eligible'):
        keep=masks[name]; games=s.rows.game_id.to_numpy()[keep];paired[name]={}
        for a,b in [('filtered','release_only'),('filtered','champion'),('release_only','champion'),('filtered','filtered_evidence_off')]:
            ci=paired_game_bootstrap(e[a][keep],e[b][keep],games,resamples=2000,seed=0)
            diff=pd.Series(e[b][keep]-e[a][keep]).groupby(games).sum().to_numpy();ci.update(wins=int((diff>0).sum()),ties=int((diff==0).sum()))
            paired[name][a+'_over_'+b]=ci
    gap=preds['filtered'][elig]-preds['release_only'][elig]
    return dict(raw_rows=len(y),plays=len(frame[data.PLAY].drop_duplicates()),games=len(table),slice_rows={k:int(v.sum()) for k,v in masks.items()},
                pooled_rmse=metrics,paired=paired,eligible_between_arm_coordinate_rms_yards=float(np.sqrt(np.square(gap).mean())),
                promotes=paired['all']['filtered_over_release_only']['ci95_low_yards']>0 and paired['all']['filtered_over_champion']['improvement_yards']>=.005,
                meets_point45=metrics['all']['filtered']<=.45)


def main(replay=False):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only environment required');check(sha(HERE/'protocol.md')==PROTOCOL,'Frozen protocol changed')
    OUT.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    start=time.monotonic();cpu=time.process_time();m,obs=data.sources()
    train=data.split('train',m,obs);v=history(train,obs);train_games=set(train.rows.game_id)
    print('Training causal action model:',len(train.eligible),'defenders;',v['valid'].sum().item(),'valid accelerations',flush=True)
    if replay:
        fit=json.loads((OUT/'policy_fit.json').read_bytes());gatefits={a:json.loads((OUT/(a+'_fit.json')).read_bytes()) for a in ARMS}
        check(sha(OUT/'policies.pt')==fit['sha256'],'Saved policy differs')
        model=Policies().requires_grad_(False).eval();model.load_state_dict(torch.load(OUT/'policies.pt',weights_only=True,map_location='cpu'))
    else:
        model,fit=fit_policy(v)
    paths,out=candidates(model,v);observed={'train':observable(train,v,out,'train')}
    if not replay:
        y=data.truth(train,'train',m); residual=np.zeros_like(train.proposals,dtype='float32');residual[train.row,train.step]=y-train.rows[['pred_x','pred_y']].to_numpy()
        target=torch.from_numpy(residual[train.eligible]); gatefits={a:fit_gate(a,train,v,paths,out['logp'],target) for a in ARMS}
        del target,residual,y
    check(all(gatefits['release_only'][k]==gatefits['filtered'][k] for k in ('initial_sha256','order_sha256','parameters','updates')),'Unmatched gates')
    del v,paths,out,train;gc.collect(); print('All checkpoints fixed; preparing release-only forecasts.',flush=True)
    dev=data.split('dev',m,obs);check(not train_games.intersection(dev.rows.game_id),'Train/development overlap')
    t=time.monotonic();v=history(dev,obs);features_sec=time.monotonic()-t
    restored=Policies().eval().requires_grad_(False);restored.load_state_dict(torch.load(OUT/'policies.pt',weights_only=True,map_location='cpu'))
    check(state_hash(restored)==state_hash(model),'Policy state failed exact replay')
    t=time.monotonic();paths,out=candidates(restored,v);roll_and_filter=time.monotonic()-t
    observed['dev']=observable(dev,v,out,'dev',replay);pred=dev.rows[data.KEY+['week','player_role','horizon']].copy();pred[['champion_x','champion_y']]=dev.rows[['pred_x','pred_y']].to_numpy()
    probs=dev.tracks.iloc[dev.eligible][data.TRACK].reset_index(drop=True);pstore={};logp=out['logp'];gate_sec={}
    with torch.inference_mode():
        for arm in ARMS:
            gate=Gate(v['features'].shape[1]).eval();gate.load_state_dict(torch.load(OUT/(arm+'.pt'),weights_only=True,map_location='cpu'))
            check(sha(OUT/(arm+'.pt'))==gatefits[arm]['sha256'],'Gate hash mismatch')
            t=time.monotonic(); mean,p=gate(v['features'],logp if arm=='filtered' else torch.zeros_like(logp),paths);gate_sec[arm]=time.monotonic()-t
            pred[[arm+'_x',arm+'_y']]=absolute(dev,mean);pstore[arm]=p
            if arm=='filtered':
                plain,removed=gate(v['features'],torch.zeros_like(logp),paths)
                pred[['filtered_evidence_off_x','filtered_evidence_off_y']]=absolute(dev,plain);pstore['filtered_evidence_off']=removed
        pstore['history_only']=logp.exp()
        for k,p in pstore.items():
            check(torch.isfinite(p).all() and torch.allclose(p.sum(1),torch.ones(len(p)),atol=1e-6),'Invalid probability vector')
            for i,n in enumerate(('inertia','pursuit','area')): probs[k+'_'+n]=p[:,i].numpy()
    pp=OUT/'predictions.parquet';gp=OUT/'release_policy_probabilities.parquet'
    if not replay:
        pred.to_parquet(pp,index=False);probs.to_parquet(gp,index=False)
    receipt=dict(protocol_sha256=PROTOCOL,prediction_sha256=sha(pp),probabilities_sha256=sha(gp),policy_sha256=fit['sha256'],gate_sha256={a:gatefits[a]['sha256'] for a in ARMS})
    if replay:
        check(json.loads((OUT/'forecast_receipt.json').read_bytes())==receipt,'Sealed receipt differs on replay')
    else:
        save(OUT/'forecast_receipt.json',receipt)
    saved=pd.read_parquet(pp);check(saved.equals(pred) and pd.read_parquet(gp).equals(probs),'Prediction or probability replay differs')
    print('Marginal forecasts sealed; reading original week 17/18 outcomes.',flush=True)
    result=score(dev,saved,m)
    result.update(frozen_receipt=receipt,manifest_sha256=data.MANIFEST,champion_sha256=m['checkpoint_sha256'],policy_fit=fit,gate_fits=gatefits,
                  observable=observed,dev_posterior_shift_mean_TV=float((pstore['filtered']-pstore['filtered_evidence_off']).abs().sum(1).mean()/2),
                  dev_matched_gate_mean_TV=float((pstore['filtered']-pstore['release_only']).abs().sum(1).mean()/2),
                  seconds=dict(total_wall=time.monotonic()-start,process_cpu=time.process_time()-cpu,dev_history_build=features_sec,
                               dev_filter_and_rollout=roll_and_filter,dev_gate=gate_sec),cpu_threads=2,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  replayed_from_sealed_fits=replay,versions={k:version(k) for k in ('torch','numpy','pandas','pyarrow')},
                  source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [HERE/'policy.py',HERE/'release_data.py',HERE/'run.py',Path(data.__file__),ROOT/'scripts/analyze_leading.py']})
    save(HERE/'result.json',result)
    print(json.dumps({'scores':result['pooled_rmse'],'paired':result['paired']['all'],'last_action':observed['dev']['last_log_score_gain_ci95']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true',help='Write a missing report from existing sealed forecasts and fits')
    main(parser.parse_args().replay)
