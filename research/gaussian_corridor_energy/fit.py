"""Fit the original corridor and probabilistic readouts on a frozen Gaussian champion."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from research.context_suffix.run import GAUSSIAN_SHA, gaussian, stacked
from research.role_corridor_energy import release_data as rd
from research.joint_energy_decoder.scene import SceneHead, objective, expectation
from research.flight_corridor import features as fc
sys.path.insert(0,str(ROOT/'research/flight_corridor'))
from research.flight_corridor import run as corridor

PROTO='43e1a386b1d76640322136d63be5fee1936c56bf54a1cef61d07f1d1c5bdbafe'
PREVIOUS='a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'
ARMS=('mean_mse','player_energy');KEY=rd.KEYS
check,sha,dump=rd.require,rd.sha,rd.write_json
read=lambda p:json.loads(p.read_bytes())


def sources():
    pins={'research/flight_corridor/features.py':'274eeb13c8e563d7ac8d26fdfcfe0c75866395b1c932839067dc114afc03fe0c',
          'research/flight_corridor/run.py':'739c801ae93ef9a922f1aaf163f08672e81332474a08021742db619f29a7d4ac',
          'research/role_corridor_energy/release_data.py':'ab759d1aed4ee4533a2af983032c34e7fb84346fc043fa65e79152a8945ff8d1',
          'research/joint_energy_decoder/scene.py':rd.HEAD_CODE,'src/nfl_primary_path_scores.py':rd.PRIMITIVE,
          'research/role_corridor/result.json':'82e43868d034d6a61986c94523ef88dff2ed59af3c811ecb20b6c0204059b88d',
          'research/role_corridor_energy/result.json':'2a4b35ff038abde23633c7f9c8201d28b6bd7e1d831e1547b29d60d24d922d48',
          'research/member_reliability/fixed_final/result.json':'62fa009a3bee3e17c0f2dced89b4f2194cf4a44e9532bdf6e047bb231336b3b9'}
    check(sha(HERE/'protocol.md')==PROTO and all(sha(ROOT/k)==v for k,v in pins.items()),'Changed protocol or calculation');return pins


def corridor_fit(out):
    path=fc.EXTRACT/'manifest.json';check(sha(path)==corridor.MANIFEST,'Changed metadata');manifest=read(path)
    s=fc.load_split('train',manifest);labels=corridor.labels(s,'train',manifest);parts=[]
    identity=read(ROOT/'research/member_reliability/fixed_final/result.json')['fit']['training_shards']
    for k in range(4):
        d=ROOT/f'runtime/member_reliability/shard_{k}';r=read(d/'receipt.json');check(sha(d/'receipt.json')==identity[str(k)] and r['weight_sha256']==GAUSSIAN_SHA and sha(d/'gaussian.parquet')==r['table_sha256'],'Changed Gaussian training member')
        parts.append(pd.read_parquet(d/'gaussian.parquet',columns=KEY+['gx','gy']))
    g=pd.concat(parts,ignore_index=True).sort_values(KEY,ignore_index=True);check(g[KEY].equals(s.rows[KEY]) and len(g)==498849,'Gaussian proposal roster')
    xy=g[['gx','gy']].to_numpy();rows=s.rows.copy();rows[['pred_x','pred_y']]=xy;paths=s.path.copy();paths[s.track,s.step]=xy;s=replace(s,rows=rows,path=paths)
    # Reuse the trained recipe verbatim; its output binding is process local.
    orig_out,orig_protocol=corridor.OUT,corridor.PROTOCOL
    try:
        corridor.OUT=out;corridor.PROTOCOL=PROTO;receipt=corridor.fit(s,labels,'moving')
    finally:corridor.OUT=orig_out;corridor.PROTOCOL=orig_protocol
    ref=read(ROOT/'research/role_corridor/result.json')['fit']['moving'];check(all(receipt[k]==ref[k] for k in ('inputs','updates','parameters','permutation_sha256')),'Different corridor fitting budget/order')
    return receipt


@torch.inference_mode()
def contexts(model,norm,weights,batch):
    plays=[p for _,_,p in batch];inputs=stacked(plays,norm,[0]*len(plays));cap=[];hook=model.encoder.register_forward_hook(lambda _,a,o:cap.append(o.numpy()))
    try:mean=model(inputs)['mean'].numpy()
    finally:hook.remove()
    check(len(cap)==1,'Expected exactly one Gaussian player encoder evaluation');mu=np.array([norm['target_mean'][c] for c in ('dx','dy')]);std=np.array([norm['target_std'][c] for c in ('dx','dy')])
    for j,(game,play,p) in enumerate(batch):
        n,h=p.targets,p.horizon;sign=-1 if p.left else 1;anchor=p.release[:n,None];base=anchor+sign*(mean[j,:n,:h].astype(float)*std+mu);corrected=rd.serving.correct(p,base,weights)
        dis=((corrected-anchor)*sign-mu)/std;times=np.minimum([0,7,15,31,47,h-1],h-1)
        feat=np.column_stack((cap[0][j,:n],dis[:,times,:].reshape(n,12),np.full(n,h/48))).astype('float32')
        check(feat.shape==(n,269) and np.isfinite(feat).all(),'Invalid Gaussian representation');yield game,play,p,base,corrected,feat


def releases(model,norm,weights,week,group,files):
    b=[];raw=rd.raw_table('input',week,group,files)
    for item in rd.observed_plays(raw,group):
        b.append(item)
        if len(b)==64:yield from contexts(model,norm,weights,b);b=[]
    if b:yield from contexts(model,norm,weights,b)


def training_data(model,norm,weights):
    roster,files=rd.roster('training');scenes={}
    for w,grp in roster.groupby('week'):
        ys=rd.raw_table('output',w,grp,files).sort_values(KEY,ignore_index=True);keys=ys.groupby(KEY[:2],sort=False).indices;ids=ys.nfl_id.to_numpy();clock=ys.frame_id.to_numpy();xy=ys[['x','y']].to_numpy();seen=0
        for g,k,p,_,native,x in releases(model,norm,weights,w,grp,files):
            ix=keys[g,k];n,h=p.targets,p.horizon;check(np.array_equal(ids[ix],np.repeat(p.ids[:n],h)) and np.array_equal(clock[ix],np.tile(np.arange(1,h+1),n)),'Wrong physical training labels')
            scenes[g,k]=(x,((xy[ix].reshape(n,h,2)-native)*(-1 if p.left else 1)).astype('float32'));seen+=n*h
        check(seen==len(ys),'Dropped targets');print('Gaussian contexts week',w,'of 16,',seen,'rows',flush=True)
    ordered=[scenes[k] for k in roster[KEY[:2]].itertuples(index=False,name=None)];count=np.array([len(f) for f,_ in ordered]);shape=(len(count),int(count.max()));x=torch.zeros(*shape,269);y=torch.zeros(*shape,48,2);h=torch.zeros(shape,dtype=torch.long)
    for j,(f,e) in enumerate(ordered):
        n,t,_=e.shape;x[j,:n]=torch.from_numpy(f);y[j,:n,:t]=torch.from_numpy(e);h[j,:n]=t
    check(len(scenes)==12544 and int(h.sum())==498849 and count.sum()==40981,'Wrong training population');return x,y,h,count


def fit(out):
    pins=sources();out.mkdir(parents=True,exist_ok=False);c=corridor_fit(out);base,norm=gaussian();weights=torch.load(out/'moving.pt',map_location='cpu',weights_only=True)['state_dict'];x,y,h,count=training_data(base,norm,weights)
    prior=read(ROOT/'research/role_corridor_energy/result.json')['training']['fits'];fits={}
    for a in ARMS:
        torch.manual_seed(37);rng=np.random.default_rng(37);head=SceneHead();initial=hashlib.sha256(b''.join(v.numpy().tobytes() for v in head.state_dict().values())).hexdigest();orders=hashlib.sha256();opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.0001);history=[]
        for epoch in range(8):
            perm=rng.permutation(len(count));orders.update(perm.tobytes());rows=0;total=0.
            for ix in perm.reshape(-1,64):
                width=int(count[ix].max());atoms,logits,mask=head(x[ix,:width],h[ix,:width]);loss=objective(a,atoms,logits,y[ix,:width,:mask.shape[2]],mask);check(loss.isfinite(),'Nonfinite head objective');opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step();n=int(mask.sum());rows+=n;total+=n*loss.item()
            check(rows==498849,'Incomplete exposure');history.append(total/rows);print(a,epoch+1,'/8',total/rows,flush=True)
        f=out/(a+'.pt');torch.save(dict(state_dict=head.state_dict(),arm=a,protocol=PROTO,backbone=GAUSSIAN_SHA,corridor=c['state_sha256']),f)
        fits[a]=dict(checkpoint_sha256=sha(f),initial_sha256=initial,shuffle_sha256=orders.hexdigest(),parameters=sum(v.numel() for v in head.parameters()),updates=1568,objectives=history)
        check(all(fits[a][k]==prior[a][k] for k in ('initial_sha256','shuffle_sha256','parameters','updates')),'Different head initialization/order/budget')
    dump(out/'fit.json',dict(protocol=PROTO,backbone=GAUSSIAN_SHA,code=pins,script_sha256=sha(Path(__file__)),corridor=c,heads=fits,training=dict(weeks=list(range(1,17)),games=240,plays=12544,tracks=40981,rows=498849)))


@torch.inference_mode()
def predict(out):
    rec=read(out/'fit.json');check(rec['protocol']==PROTO and rec['code']==sources() and rec['script_sha256']==sha(Path(__file__)) and rec['backbone']==GAUSSIAN_SHA and rec['corridor']['state_sha256']==sha(out/'moving.pt'),'Bad training artifacts')
    weights=torch.load(out/'moving.pt',map_location='cpu',weights_only=True)['state_dict'];model,norm=gaussian();heads={}
    for a in ARMS:
        p=out/(a+'.pt');check(sha(p)==rec['heads'][a]['checkpoint_sha256'],'Wrong head');r=torch.load(p,map_location='cpu',weights_only=True);check((r['arm'],r['backbone'],r['corridor'],r['protocol'])==(a,GAUSSIAN_SHA,rec['corridor']['state_sha256'],PROTO),'Mismatched Gaussian readout');heads[a]=SceneHead().eval();heads[a].load_state_dict(r['state_dict'])
    roster,files=rd.roster('validation');frames=[];buffer=[]
    def emit():
        width=max(p.targets for _,_,p,_,_,_ in buffer);x=torch.zeros(len(buffer),width,269);h=torch.zeros(len(buffer),width,dtype=torch.long)
        for j,(_,_,p,_,_,f) in enumerate(buffer):x[j,:p.targets]=torch.from_numpy(f);h[j,:p.targets]=p.horizon
        delta={a:expectation(*head(x,h)[:2]).numpy() for a,head in heads.items()}
        for j,(g,k,p,base,moving,_) in enumerate(buffer):
            n,t=p.targets,p.horizon;row=dict(game_id=g,play_id=k,nfl_id=np.repeat(p.ids[:n],t),frame_id=np.tile(np.arange(1,t+1),n))
            for name,xy in {'original':base,'moving':moving,**{a:moving+(-1 if p.left else 1)*d[j,:n,:t] for a,d in delta.items()}}.items():row[name+'_x'],row[name+'_y']=xy.reshape(-1,2).T
            frames.append(pd.DataFrame(row))
        buffer.clear()
    for w,group in roster.groupby('week'):
        for r in releases(model,norm,weights,w,group,files):
            buffer.append(r)
            if len(buffer)==64:emit()
    if buffer:emit()
    f=pd.concat(frames,ignore_index=True).sort_values(KEY,ignore_index=True);check(len(f)==62758 and not f.duplicated(KEY).any() and np.isfinite(f.to_numpy()).all(),'Invalid sealed table');p=out/'members.parquet';check(not p.exists(),'Existing forecast');f.to_parquet(p,index=False);dump(out/'seal.json',dict(protocol=PROTO,forecast_sha256=sha(p),fit_sha256=sha(out/'fit.json'),rows=len(f)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('action',choices=['fit','predict']);cli.add_argument('out',type=Path);args=cli.parse_args();check(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'Expected local CPU-only run');torch.set_num_threads(len(os.sched_getaffinity(0)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    (fit if args.action=='fit' else predict)(args.out)
