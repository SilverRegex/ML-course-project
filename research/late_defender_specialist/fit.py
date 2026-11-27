"""Fit the three preregistered heads, then seal release forecasts before raw scoring."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from extract import HERE,OUT,KEY,TRACK,PROTOCOL,check,put,setup,sha
from head import Head,basis_at,basis_table,selection

ARMS=('shared','specialist','matched')


def state_hash(m):
    digest=hashlib.sha256()
    for k,v in m.state_dict().items():digest.update(k.encode());digest.update(v.detach().numpy().tobytes())
    return digest.hexdigest()


def load(split,receipt):
    path=OUT/(split+'.npz');check(sha(path)==receipt[split]['sha256'],'Changed release cache');
    with np.load(path) as f:return {k:f[k] for k in f.files}


def sanity():
    t=torch.tensor([.9,1.,1.0000001,1.1],dtype=torch.float64,requires_grad=True);basis=basis_at(t,torch.tensor(3.),torch.tensor(1.));basis.sum().backward()
    check(not basis[:2].any() and not t.grad[:2].any() and 0<t.grad[2]<1e-6 and basis[3].sum()>0,'Onset continuity or derivative fails')
    h=np.array([16,16,16,8,8,13,13]);d=np.array([1,0,1,1,0,1,0],bool);p=np.array([0,0,0,1,1,2,2]);starts=np.array([0,3,5,7]);g=np.random.default_rng(454)
    a,o,c=selection('matched',h,d,p,starts,g); clock=np.arange(1,49)[None];mask=(clock>o[:,None]) & (clock<=(o+c)[:,None]) & a[:,None]
    check(mask.sum()==15 and (mask.sum(1)==a*c).all() and not (mask & (clock>h[:,None])).any(),'Exposure fixture')
    return dict(onset_yards=basis[:2].detach().numpy().tolist(),onset_derivative=t.grad[:2].tolist(),right_derivative_at_1_plus_1e_7=float(t.grad[2]),exposure_fixture_rows=int(mask.sum()))


def train(arm,d,table):
    x=torch.from_numpy(d['x']);h,defender,pi=(d[k] for k in ('h','defender','pi'));starts=np.searchsorted(pi,np.arange(12545));clock=torch.arange(1,49)[None,:]
    y=torch.zeros(len(h),48,2);valid=clock<=torch.from_numpy(h[:,None]);y[valid]=torch.from_numpy(d['target']);allrows=int(h.sum());rows=allrows if arm=='shared' else int((np.maximum(h-10,0)*defender).sum())
    torch.random.default_generator.manual_seed(453);m=Head(x.shape[1]);initial=state_hash(m);ema={k:v.detach().clone() for k,v in m.named_parameters()}
    opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.0001);updates=0;gen=np.random.default_rng(454);t=time.monotonic();history=[];orders=hashlib.sha256()
    for epoch in range(1,11):
        active,onset,count=selection(arm,h,defender,pi,starts,gen)
        order=np.random.default_rng(453+epoch).permutation(12544);orders.update(order.astype('<i8').tobytes());n=overlap=0;loss_sum=0.
        for batch in order.reshape(-1,64):
            ix=np.concatenate([np.arange(starts[i],starts[i+1]) for i in batch]);ix=ix[active[ix]]
            mask=(clock>torch.from_numpy(onset[ix,None])) & (clock<=torch.from_numpy((onset[ix]+count[ix])[:,None]))
            correction=m(x[ix],table[h[ix]-1,onset[ix]]);e=(correction-y[ix])[mask];loss=e.square().sum()/(2*rows/196)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for k,v in m.named_parameters():ema[k].lerp_(v,.01)
            n+=int(mask.sum());overlap+=int((mask&(clock>10)&torch.from_numpy(defender[ix,None])).sum());loss_sum+=loss.item();updates+=1
        check(n==rows,'Lost selected frames');history.append(dict(epoch=epoch,frames=n,selected_tracks=int(active.sum()),overlap_late_defender_frames=overlap,training_mse=loss_sum/196))
        if epoch in (1,5,10):print(arm,epoch,'/10',n,'frames, mse',round(loss_sum/196,6),flush=True)
    m.load_state_dict(ema);path=OUT/(arm+'.pt')
    with path.open('xb') as f:torch.save(dict(state=ema,arm=arm,protocol=PROTOCOL,width=x.shape[1]),f)
    check(updates==1960 and state_hash(m)!=initial,'Incomplete fit')
    return dict(parameters=sum(p.numel() for p in m.parameters()),initial_sha256=initial,order_sha256=orders.hexdigest(),updates=updates,epochs=history,seconds=time.monotonic()-t,ema_sha256=sha(path))


@torch.inference_mode()
def infer(arm,d,fits,table):
    parent=d['xy'];trained='shared' if arm=='shared_graft' else arm;path=OUT/(trained+'.pt');state=torch.load(path,map_location='cpu',weights_only=True)
    check(sha(path)==fits[trained]['ema_sha256'] and state['protocol']==PROTOCOL and state['arm']==trained,'Wrong final head')
    m=Head(state['width']).eval().requires_grad_(False);m.load_state_dict(state['state']);h=d['h'];idx=np.repeat(np.arange(len(h)),h);tick=np.arange(len(idx))-np.repeat(np.cumsum(h)-h,h)
    late=d['defender'][idx] & (tick>=10);active=np.ones_like(late) if arm=='shared' else late;onset=0 if arm=='shared' else 10
    corr=m(torch.from_numpy(d['x']),table[h-1,onset]).numpy();xy=parent.copy();xy[active]+=corr[idx[active],tick[active]].astype(float)*d['sign'][idx[active],None]
    if arm!='shared':check(np.array_equal(xy[~late].view(np.uint64),parent[~late].view(np.uint64)),'Fallback changed')
    return xy


def main():
    setup();record=json.loads((HERE/'inputs.json').read_bytes());check(record['protocol_sha256']==PROTOCOL,'Input receipt differs');
    native=json.loads((HERE/'native_parity.json').read_bytes());check(native['coordinate_bitwise_equal'],'Baseline parity missing')
    check_result=sanity();table=basis_table();d=load('training',record)
    fits={a:train(a,d,table) for a in ARMS};del d
    for field in ('parameters','initial_sha256','order_sha256','updates'):check(len({r[field] for r in fits.values()})==1,'Arms differ: '+field)
    check(all((a['frames'],a['selected_tracks'])==(b['frames'],b['selected_tracks']) for a,b in zip(fits['matched']['epochs'],fits['specialist']['epochs'],strict=True)),'Mismatched exposure')
    put(HERE/'fit.json',dict(protocol_sha256=PROTOCOL,cache_receipt_sha256=sha(HERE/'inputs.json'),source_sha256={p.name:sha(p) for p in [Path(__file__),HERE/'head.py']},sanity=check_result,fits=fits))
    dev=load('validation',record);idx=np.repeat(np.arange(len(dev['h'])),dev['h']);t=np.arange(len(idx))-np.repeat(np.cumsum(dev['h'])-dev['h'],dev['h'])+1
    frame=pd.DataFrame(dev['keys'][idx],columns=TRACK);frame['frame_id']=t;frame['horizon']=dev['h'][idx];frame['defender']=dev['defender'][idx];frame[['energy_x','energy_y']]=dev['xy']
    for arm in (*ARMS,'shared_graft'):
        one=infer(arm,dev,fits,table);check(np.array_equal(infer(arm,dev,fits,table),one),'Reload replay mismatch');frame[[arm+'_x',arm+'_y']]=one
    path=OUT/'predictions.parquet';check(not path.exists(),'Existing predictions');frame.sort_values(KEY,ignore_index=True).to_parquet(path,index=False)
    put(OUT/'sealed.json',dict(predictions_sha256=sha(path),fit_sha256=sha(HERE/'fit.json'),validation_cache_sha256=record['validation']['sha256'],rows=len(frame)))
    print('Final release forecasts sealed',sha(path),flush=True)

if __name__=='__main__':main()
