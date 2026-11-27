"""Replay the actual frozen parent in the exact original training batch layout, without outcomes."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; OUT=ROOT/'runtime/route_timing'
sys.path.insert(0,str(ROOT/'research/late_defender_specialist'))
import extract as prior

PROTOCOL='d9fb851ead28cc20968443aafe2d30045e55e11229ed148ef9809daf30ea231c'
TRAIN_HASH='8d6a79c7efdb6d46d01f19b04c458ff9eff6ef13b1cb07d36941fc70f0d56048'
TRAIN=ROOT/'runtime/late_defender_specialist/training.npz'
KEY=prior.KEY; TRACK=KEY[:3]; PLAY=KEY[:2]
check,sha,put=prior.check,prior.sha,prior.put


def configure():
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'CPU-only, four cores maximum')
    check(sha(HERE/'protocol.md')==PROTOCOL and sha(TRAIN)==TRAIN_HASH,'Protocol/training cache mismatch')
    for path,digest in [('research/late_defender_specialist/inputs.json','65a4b933a2412bc1036cc0e97e2642284c2faf9963004e0a7b49c507c37334ad'),('research/late_defender_specialist/extract.py','5a66b4625a6905b3c93a67a8a13f63424d79a1a93b1cd278e0f6330585975c75'),('research/role_corridor_energy/release_data.py','ab759d1aed4ee4533a2af983032c34e7fb84346fc043fa65e79152a8945ff8d1')]:
        check(sha(ROOT/path)==digest, 'Upstream source mismatch: '+path)
    prior.parent.configure()


def main():
    start=time.monotonic();configure(); parent=prior.parent;cb=parent.serving.RoleCorridorPredictor()
    path=parent.RUNTIME/'fit/player_energy.pt';ck=parent.serving.load_pinned(path,prior.ENERGY)
    check((ck['arm'],ck['role_sha256'],ck['corridor_sha256'],ck['protocol_sha256'])==('player_energy',parent.serving.ROLE_SHA,parent.serving.HEAD_SHA,parent.PROTOCOL),'Parent identity')
    model=parent.SceneHead().eval().requires_grad_(False); model.load_state_dict(ck['state_dict'],strict=True)
    roster,files=parent.roster('training'); group=roster.groupby('week'); buf=[];xy=[];headers=[];maxdiff=0.;i=0
    with np.load(TRAIN) as c: features=c['x'];keys=c['keys'];h=c['h'];roles=c['defender'];signs=c['sign']
    def flush():
        nonlocal i,maxdiff
        for rec,x,point in prior.decode(buf,model):
            p=rec.inputs; n=p.targets; sl=slice(i,i+n); order=np.column_stack((np.full(n,rec.game),np.full(n,rec.play),p.ids[:n]))
            check(np.array_equal(order,keys[sl]) and np.all(h[sl]==p.horizon) and np.array_equal(roles[sl],p.roles[:n]=='Defensive Coverage') and np.all(signs[sl]==(-1 if p.left else 1)),'Parent keys/layout')
            maxdiff=max(maxdiff,float(np.abs(x-features[sl]).max()));check(maxdiff<=2e-5,'Release features disagree')
            xy.append(point.reshape(-1,2));i+=n
        buf.clear()
    for w,g in group:
        raw=parent.raw_table('input',w,g,files)
        for rec in parent.release_week(cb,raw,g,w):
            buf.append(rec)
            if len(buf)==64: flush()
        print('Original training week',w,'/16',round(time.monotonic()-start,1),'s',flush=True)
    if buf:flush()
    xy=np.concatenate(xy);check(i==40981 and xy.shape==(498849,2) and np.isfinite(xy).all(),'Incomplete training proposal')
    dest=OUT/'training_parent.npy'
    with dest.open('xb') as f:np.save(f,xy,allow_pickle=False)
    put(HERE/'extraction.json',dict(protocol_sha256=PROTOCOL,parent_sha256=prior.ENERGY,role_sha256=parent.serving.ROLE_SHA,corridor_sha256=parent.serving.HEAD_SHA,feature_cache_sha256=TRAIN_HASH,proposal_sha256=sha(dest),rows=len(xy),tracks=i,feature_max_difference=maxdiff,elapsed_seconds=time.monotonic()-start))

if __name__=='__main__':main()
