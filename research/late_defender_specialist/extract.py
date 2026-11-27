"""Rebuild frozen role/corridor/energy proposals and release features. Verify baseline before fitting."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runtime/late_defender_specialist'
sys.path.insert(0,str(ROOT/'research/role_corridor_energy'))
import release_data as parent

PROTOCOL='fc7a4d89a612f73376346f2f292f3dab01242f9f62d0f3544eff26566fb40dc7'
ENERGY='6a7ec161ab2b55374875ebe44707b0c444b5bcd50324da29b3f5e4c9be79527d'
ARCHIVE=parent.RUNTIME/'release/means.parquet'
ARCHIVE_SHA='30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b'
KEY=parent.KEYS; TRACK=KEY[:3]; PLAY=KEY[:2]
sha,check=parent.sha,parent.require


def put(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def setup():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'CPU only, at most four cores')
    check(sha(HERE/'protocol.md')==PROTOCOL,'Protocol changed');parent.configure()


@torch.inference_mode()
def decode(chunk,model):
    x=torch.zeros(len(chunk),max(r.inputs.targets for r in chunk),269); lengths=torch.zeros(x.shape[:2],dtype=torch.long)
    for i,r in enumerate(chunk):
        n=r.inputs.targets;x[i,:n]=torch.from_numpy(r.features);lengths[i,:n]=r.inputs.horizon
    atoms,logits,_=model(x,lengths); atoms=atoms.numpy();w=logits.double().softmax(-1).numpy()
    for i,r in enumerate(chunk):
        p=r.inputs;n,h=p.targets,p.horizon;sign=-1 if p.left else 1
        ds=(sign*atoms[i,:,:n,:h]).reshape(4,-1,2).transpose(1,0,2)
        correction=np.einsum('k,rkd->rd',w[i],ds)
        point=(r.native.reshape(-1,2)+correction).reshape(n,h,2)
        std=np.sqrt(np.einsum('k,rkd->rd',w[i],np.square(ds-correction[:,None]))).reshape(n,h,2)
        idx=np.minimum([4,9,14,24,h-1],h-1)
        receiver=p.roles[:n]=='Targeted Receiver';check(receiver.sum()==1,'Missing requested receiver')
        release=p.release[:n];steps=min(3,p.motion.shape[1]-1)
        v=(p.motion[:n,-1,:2].astype(float)-p.motion[:n,-1-steps,:2].astype(float))/(steps*.1)
        rx=point[receiver][:,np.minimum([9,h-1],h-1)]
        features=np.column_stack((r.features,((point[:,idx]-release[:,None])*sign/10).reshape(n,10),
                                  (std[:,np.minimum([9,h-1],h-1)]/2).reshape(n,4),receiver,v/5,
                                  (p.landing-release)*sign/10,((rx-release[:,None])*sign/10).reshape(n,4))).astype('float32')
        check(np.isfinite(features).all() and np.isfinite(point).all(),'Nonfinite estimated trajectory')
        yield r,features,point


def extract(split,cb,model):
    training=split=='training'; roster,hashes=parent.roster(split); start=time.monotonic()
    tracks=[];features=[];targets=[]; frames=[];buffer=[]
    def collect():
        for r,x,point in decode(buffer,model):
            p=r.inputs;n,h=p.targets,p.horizon;role=p.roles[:n];ids=p.ids[:n]
            tracks.append(pd.DataFrame(dict(game_id=r.game,play_id=r.play,nfl_id=ids,week=r.week,horizon=h,
                                            defender=role=='Defensive Coverage',sign=-1 if p.left else 1)))
            features.append(x)
            if training:
                targets.append(((labels_by_key.pop((r.game,r.play))-point)*(-1 if p.left else 1)).astype('float32').reshape(-1,2))
            else:
                f=pd.DataFrame(dict(game_id=r.game,play_id=r.play,nfl_id=np.repeat(ids,h),frame_id=np.tile(np.arange(1,h+1),n),
                                    week=r.week,horizon=h,player_role=np.repeat(role,h),play_direction='left' if p.left else 'right'))
                f[['native_x','native_y']]=point.reshape(-1,2);frames.append(f)
        buffer.clear()
    labels_by_key={}
    for week,group in roster.groupby('week'):
        raw=parent.raw_table('input',week,group,hashes)
        if training:
            labels=parent.raw_table('output',week,group,hashes).sort_values(KEY,ignore_index=True)
            ix=labels.groupby(PLAY,sort=False).indices; label_ids=labels.nfl_id.to_numpy();clock=labels.frame_id.to_numpy();y=labels[['x','y']].to_numpy()
        for r in parent.release_week(cb,raw,group,week):
            if training:
                p=r.inputs;j=ix[(r.game,r.play)];n,h=p.targets,p.horizon
                check(np.array_equal(label_ids[j],np.repeat(p.ids[:n],h)) and np.array_equal(clock[j],np.tile(np.arange(1,h+1),n)),'Misaligned training truth')
                labels_by_key[r.game,r.play]=y[j].reshape(n,h,2)
            buffer.append(r)
            if len(buffer)==64:collect()
        print(split,'week',week,len(group),'plays',round(time.monotonic()-start,1),'s',flush=True)
    if buffer:collect()
    check(not labels_by_key,'Unconsumed training truth')
    tr=pd.concat(tracks,ignore_index=True); x=np.concatenate(features);check(not tr.duplicated(TRACK).any() and len(x)==len(tr),'Track identities differ')
    dst=OUT/(split+'.npz');h=tr.horizon.to_numpy(np.int64); check(h.sum()==(498849 if training else 62758) and len(tr[PLAY].drop_duplicates())==len(roster),'Wrong cohort')
    pi=tr.groupby(PLAY,sort=False).ngroup().to_numpy();check(np.all(np.diff(pi)>=0),'Disjoint scene order')
    data=dict(x=x,h=h,defender=tr.defender.to_numpy(),sign=tr.sign.to_numpy(),pi=pi,keys=tr[TRACK].to_numpy(np.int64))
    if training:data['target']=np.concatenate(targets)
    else:
        f=pd.concat(frames,ignore_index=True);check(not f.duplicated(KEY).any(),'Duplicate native forecasts')
        old=pd.read_parquet(ARCHIVE).sort_values(KEY,ignore_index=True); new=f.sort_values(KEY,ignore_index=True)
        check(new[KEY+['week','horizon','player_role','play_direction']].equals(old[KEY+['week','horizon','player_role','play_direction']]),'Native metadata mismatch')
        now=new[['native_x','native_y']].to_numpy(); archived=old[['player_energy_x','player_energy_y']].to_numpy();delta=float(np.abs(now-archived).max())
        ys=pd.concat([parent.raw_table('output',w,g,hashes) for w,g in roster.groupby('week')]).sort_values(KEY,ignore_index=True)
        check(new[KEY].equals(ys[KEY]),'Native raw keys differ');y=ys[['x','y']].to_numpy();rmse=float(np.sqrt(np.square(now-y).mean())); ref=float(np.sqrt(np.square(archived-y).mean()))
        check(abs(ref-.4729602025336786)<2e-12 and abs(rmse-ref)<2e-6 and delta<=2e-4,'Native energy replay failed')
        put(HERE/'native_parity.json',dict(frames=len(f),games=ys.game_id.nunique(),max_coordinate_delta_yards=delta,coordinate_bitwise_equal=np.array_equal(np.ascontiguousarray(now).view('uint64'),np.ascontiguousarray(archived).view('uint64')),rmse=rmse,archive_rmse=ref,archive_sha256=ARCHIVE_SHA))
        print('Native baseline verified before training:',rmse,'max delta',delta,flush=True)
        data['xy']=f[['native_x','native_y']].to_numpy()
    check(not dst.exists(),'Existing cache');np.savez_compressed(dst,**data)
    return dict(path=str(dst.relative_to(ROOT)),sha256=sha(dst),bytes=dst.stat().st_size,rows=int(h.sum()),tracks=len(h),plays=len(roster),games=roster.game_id.nunique(),
                width=x.shape[1],seconds=time.monotonic()-start,late_defender_rows=int(np.maximum(h-10,0)[tr.defender].sum()))


def main():
    setup();check(sha(ARCHIVE)==ARCHIVE_SHA,'Wrong verified parent archive')
    cb=parent.serving.RoleCorridorPredictor(); path=parent.RUNTIME/'fit/player_energy.pt';state=parent.serving.load_pinned(path,ENERGY)
    check((state['arm'],state['role_sha256'],state['corridor_sha256'],state['protocol_sha256'])==('player_energy',parent.serving.ROLE_SHA,parent.serving.HEAD_SHA,parent.PROTOCOL),'Wrong energy head identity')
    model=parent.SceneHead().eval().requires_grad_(False);model.load_state_dict(state['state_dict'])
    dev=extract('validation',cb,model);training=extract('training',cb,model)
    put(HERE/'inputs.json',dict(protocol_sha256=PROTOCOL,source=sha(Path(__file__)),role_sha256=parent.serving.ROLE_SHA,corridor_sha256=parent.serving.HEAD_SHA,energy_sha256=ENERGY,training=training,validation=dev))

if __name__=='__main__':main()
