"""Replay supervised memory directly from one unified training bank and check original labels."""
import hashlib, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from prepare import ROOT, HERE, RUN, PHASE, KEY, FRAME, PROTOCOL, sha, PhaseDecoder


@torch.inference_mode()
def main():
    torch.set_num_threads(2); report=json.loads((HERE/'result.json').read_text()); assert report['protocol_sha256']==PROTOCOL
    key=pd.read_parquet(RUN/'train_keys.parquet');dev=pd.read_parquet(RUN/'dev_keys.parquet');assert set(key.game_id).isdisjoint(dev.game_id)
    saved=torch.load(RUN/'full/weights.pt',map_location='cpu',weights_only=True);head=PhaseDecoder('arrival').eval();head.load_state_dict(saved['head'])
    with np.load(PHASE/'training.npz') as a,np.load(RUN/'dev_observations.npz') as b:
        donor=F.normalize(torch.from_numpy(a['features'][:,:256]),dim=1);qf=torch.from_numpy(b['features']);q=F.normalize(qf[:,:256],dim=1)
        canonical=a['error'];scaled=b['normalized_mean'];center=b['mean'];std=b['std']
    n=len(key);dh=key.h.to_numpy();qh=dev.h.to_numpy();dt=torch.from_numpy(np.log(dh).astype('float32'));qt=torch.from_numpy(np.log(qh).astype('float32'))
    W=saved['memory']['embedding.weight'];gate_w=saved['memory']['gate.weight'];gate_b=saved['memory']['gate.bias'];all_d=F.linear(donor*16,W)
    pred=np.zeros((len(dev),48,2));max_gate=0.;start=time.monotonic();search=0.;combine=0.
    # Independent full search across all training folds. Gather raw donor residuals before doing a separate axis rotation.
    for role in key.role.unique():
        d=np.flatnonzero(key.role.eq(role));probes=np.flatnonzero(dev.role.eq(role));ref=donor[d].T.contiguous();log_lengths=dt[d]
        for ids in np.array_split(probes,math_ceil(len(probes),128)):
            t=time.monotonic();dist=1-q[ids]@ref+.25*(qt[ids,None]-log_lengths)**2;v,i=torch.topk(dist,24,largest=False);neighbors=d[i.numpy()];search+=time.monotonic()-t;t=time.monotonic()
            assert (key.game_id.to_numpy()[neighbors]!=dev.game_id.to_numpy()[ids,None]).all()
            coeff=(-8*v-(F.linear(q[ids]*16,W)[:,None]-all_d[neighbors]).square().sum(2)).softmax(1).numpy()
            role_col=torch.full((len(ids),1),float(role=='Targeted Receiver'))
            gate=(.75*torch.sigmoid(F.linear(torch.cat((q[ids]*16,torch.from_numpy(qh[ids,None]/48).float(),role_col),1),gate_w,gate_b))).numpy()
            control=head(qf[ids],torch.from_numpy(qh[ids]))[0].numpy()
            # np.interp on 1-based donor times plus a zero origin, returning each donor's exact endpoint.
            for row,j in enumerate(ids):
                h=qh[j];phase=np.arange(1,h+1)/h;analog=np.zeros((h,2));qu,qv=dev_axes[j]
                for w,k in zip(coeff[row],neighbors[row],strict=True):
                    du,dv=train_axes[k];length=dh[k];raw=canonical[k,:length].astype(float);axis=np.array([[du,-dv],[dv,du]])
                    local=raw@axis; positions=phase*length
                    a=np.column_stack([np.interp(positions,np.arange(length+1),np.r_[0.,local[:,axis_j]]) for axis_j in range(2)])
                    analog+=w*a@np.array([[qu,qv],[-qv,qu]])
                pred[j,:h]=control[row,:h]+gate[row]*(analog-control[row,:h])
            combine+=time.monotonic()-t
    ix=np.repeat(np.arange(len(dev)),qh);fr=np.arange(len(ix))-np.repeat(np.cumsum(qh)-qh,qh)
    xy=dev[['release_x','release_y']].to_numpy()[ix]+dev.sign.to_numpy()[ix,None]*(scaled[ix,fr].astype(float)*std+center+pred[ix,fr]);test=dev.iloc[ix][KEY].reset_index(drop=True);test['frame_id']=fr+1;test[['px','py']]=xy
    measured=pd.read_parquet(RUN/'predictions.parquet').set_index(FRAME,verify_integrity=True).sort_index();test=test.set_index(FRAME,verify_integrity=True).sort_index();pd.testing.assert_index_equal(test.index,measured.index)
    delta=abs(measured[['enabled_x','enabled_y']].to_numpy()-test[['px','py']].to_numpy());max_xy=float(delta.max());assert max_xy<1e-4, max_xy
    raw=pd.concat([pd.read_csv(ROOT/f'data/raw/train/output_2023_w{w}.csv',usecols=FRAME+['x','y'],float_precision='round_trip') for w in (17,18)]).set_index(FRAME,verify_integrity=True).sort_index();pd.testing.assert_index_equal(measured.index,raw.index)
    for name,mask in [('all',np.ones(len(raw),bool)),('endpoint',measured.index.get_level_values('frame_id')==measured.h),('defender_endpoint',(measured.index.get_level_values('frame_id')==measured.h)&measured.role.eq('Defensive Coverage')),('defenders_after_one_second',(measured.index.get_level_values('frame_id')>10)&measured.role.eq('Defensive Coverage'))]:
        comp=report['development'][name];g=raw[mask].index.get_level_values('game_id');weights=g.value_counts().sort_index().to_numpy();draw=np.random.default_rng(0).integers(0,len(weights),(2000,len(weights)));boot={}
        for arm in ('enabled','disabled','parent'):
            sq=(measured.loc[mask,[arm+'_x',arm+'_y']].to_numpy()-raw[mask][['x','y']].to_numpy())**2;actual=float(np.sqrt(sq.mean()));np.testing.assert_allclose(actual,comp['rmse'][arm],atol=1e-14,rtol=0)
            by=pd.Series(sq.sum(1)).groupby(g.to_numpy()).sum().to_numpy();boot[arm]=np.sqrt(by[draw].sum(1)/(2*weights[draw].sum(1)))
        for ref in ('disabled','parent'):
            interval=np.quantile(boot[ref]-boot['enabled'],[.025,.975]);r=comp['paired_enabled_vs_'+ref];np.testing.assert_allclose(interval,[r['ci95_low_yards'],r['ci95_high_yards']],rtol=0,atol=1e-14)
    manifest=dict(rows=len(measured),exact_raw_keys=True,all_score_and_interval_tolerance=1e-14,independent_unified_retrieval_max_difference_yards=max_xy,
                  independent_search_seconds=search,independent_slow_numpy_interpolation_seconds=combine,verifier_seconds=time.monotonic()-start,
                  verification_sha256=sha(Path(__file__)),result_sha256=sha(HERE/'result.json'))
    (HERE/'verification.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest))


def math_ceil(n,b): return (n+b-1)//b


if __name__=='__main__':
    train_axes=pd.read_parquet(RUN/'train_keys.parquet',columns=['u','v']).to_numpy();dev_axes=pd.read_parquet(RUN/'dev_keys.parquet',columns=['u','v']).to_numpy();main()
