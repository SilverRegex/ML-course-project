"""Train a supervised whole-path donor reranker and release-conditioned shrinkage gate."""
import argparse, copy, json, math, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import normalize
from prepare import HERE, ROOT, RUN, PHASE, FEATURES, PROTOCOL, sha, PhaseDecoder
from fit import objective


def to_pass(path, axes):
    u,v=axes.unbind(-1);x,y=path.unbind(-1)
    return torch.stack((u[:,None]*x+v[:,None]*y,-v[:,None]*x+u[:,None]*y),-1)


def to_field(path, axes):
    return to_pass(path,axes*axes.new_tensor([1.,-1.]))


def interpolate(bank, donor, h, donor_h):
    # Integer numerator gives exact endpoint indexing. Frame 0 is a zero residual.
    t=torch.arange(1,49).minimum(h[:,None]); numerator=t[:,None,:]*donor_h[:,:,None];den=h[:,None,None]
    lo=numerator//den;hi=(lo+1).minimum(donor_h[:,:,None]);fraction=((numerator%den)/den)[...,None]
    a=bank[donor[:,:,None],lo]; b=bank[donor[:,:,None],hi]
    return a+(b-a)*fraction


class Memory(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Linear(256,16,bias=False);self.gate=nn.Linear(258,1)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-2.)

    def forward(self,x,x_d,dist,role,h,paths,axis,control):
        q=self.embedding(16*x);d=self.embedding(16*x_d)
        weight=(-8*dist-(q[:,None]-d).square().sum(-1)).softmax(-1)
        gate=.75*self.gate(torch.cat((x*16,(h/48)[:,None],role[:,None].float()),1)).sigmoid()
        analog=to_field(torch.einsum('bk,bktc->btc',weight,paths),axis)
        return control+gate[:,:,None]*(analog-control),gate[:,0],weight


def shortlist(rows, held, bank_indices, bank_dist, meta, train_n):
    d=np.array(bank_dist[rows],copy=True)
    if held>=0:d[:,held]=np.inf
    d=d.reshape(len(rows),-1); all_indices=bank_indices[rows].reshape(d.shape)
    rank=np.argsort(d,axis=1,kind='stable')[:,:24];ds=np.take_along_axis(d,rank,axis=1);ix=np.take_along_axis(all_indices,rank,axis=1)
    assert np.isfinite(ds).all() and (ix>=0).all() and (ix<train_n).all()
    folds=meta.fold.to_numpy();games=meta.game_id.to_numpy();roles=meta.role.to_numpy()
    assert (folds[rows,None]!=folds[ix]).all() and (games[rows,None]!=games[ix]).all() and (roles[rows,None]==roles[ix]).all()
    if held>=0:assert (folds[ix]!=held).all()
    return torch.from_numpy(ix.astype('int64')),torch.from_numpy(ds)


def head_fit(fold,train,meta,f,h,err):
    torch.random.default_generator.manual_seed(531);head=PhaseDecoder('arrival')
    if fold==-1:
        path=PHASE/'arrival.pt';assert sha(path)=='625b81eb63c862f82a160435bce6924d46a2c7a4eec0ca67879bf0b9774a8309'
        head.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict']);return head.eval().requires_grad_(False)
    ema=copy.deepcopy(head).requires_grad_(False);opt=torch.optim.AdamW(head.parameters(),lr=.0003,weight_decay=.0001)
    plays=meta.iloc[train]['index'].to_numpy();playgroups=np.split(train,np.flatnonzero(np.diff(plays))+1)
    for ep in range(12):
        order=np.random.default_rng(20261128+ep).permutation(len(playgroups))
        for start in range(0,len(order),64):
            batch=order[start:start+64];q=np.concatenate([playgroups[k] for k in batch]);pred,c=head(f[q],h[q]);fraction=len(batch)/len(playgroups)
            loss,_=objective(pred,err[q],c,h[q],frame_count=train_frames*fraction,trajectory_count=len(train)*fraction)
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for a,b in zip(ema.parameters(),head.parameters(),strict=True):a.lerp_(b,.01)
    return ema.eval()


def run(fold):
    global train_frames
    start=time.monotonic();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    tr=pd.read_parquet(RUN/'train_keys.parquet');de=pd.read_parquet(RUN/'dev_keys.parquet');de['fold']=-1;meta=pd.concat([tr,de],ignore_index=True);n=len(tr)
    with np.load(PHASE/'training.npz') as a,np.load(RUN/'dev_observations.npz') as b:
        f=torch.from_numpy(np.concatenate([a['features'],b['features']]));err=torch.from_numpy(a['error'])
    h=torch.tensor(meta.h.to_numpy());x=normalize(f[:,:256],dim=1);role=torch.tensor(meta.role.eq('Targeted Receiver').to_numpy());ax=torch.tensor(meta[['u','v']].to_numpy(),dtype=torch.float32)
    bank=nn.functional.pad(to_pass(err,ax[:n]),(0,0,1,0));folds=meta.fold.to_numpy();training=np.flatnonzero((folds>=0)&(folds!=fold));queries=np.flatnonzero(folds==fold);train_frames=int(h[training].sum())
    i_all=np.load(RUN/'indices.npy',mmap_mode='r');d_all=np.load(RUN/'distances.npy',mmap_mode='r');selected=np.concatenate([training,queries]);donor,dist=shortlist(selected,fold,i_all,d_all,meta,n)
    head=head_fit(fold,training,meta,f,h,err)
    with torch.no_grad():control=torch.cat([head(f[q],h[q])[0] for q in np.array_split(np.arange(len(f)),32)])
    head_seconds=time.monotonic()-start
    torch.random.default_generator.manual_seed(729);memory=Memory();opt=torch.optim.AdamW(memory.parameters(),lr=.001,weight_decay=.001);steps=0
    def predict(batch):
        q=selected[batch];i=donor[batch];paths=interpolate(bank,i,h[q],h[i]);return memory(x[q],x[i],dist[batch],role[q],h[q],paths,ax[q],control[q])
    for ep in range(6):
        perm=np.random.default_rng(729+ep).permutation(len(training))
        for pos in range(0,len(perm),256):
            batch=perm[pos:pos+256];q=selected[batch];correction,g,_=predict(batch);keep=torch.arange(48)<h[q,None]
            loss=(correction[keep]-err[q][keep]).square().mean()+.01*g.square().mean();opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(memory.parameters(),5.,error_if_nonfinite=True);opt.step();steps+=1
        print(f'Fold {fold}: finished memory epoch {ep+1}/6 ({steps} updates)',flush=True)
    dest=RUN/('full' if fold<0 else f'fold{fold}');dest.mkdir(exist_ok=True)
    torch.save(dict(memory=memory.state_dict(),head=head.state_dict(),protocol=PROTOCOL),dest/'weights.pt')
    with torch.no_grad():
        # Replay the saved memory and parametric head. Predictions are generated before the development label join.
        ck=torch.load(dest/'weights.pt',map_location='cpu',weights_only=True);memory.load_state_dict(ck['memory']);head.load_state_dict(ck['head']);head.eval();memory.eval()
        c=[];gates=[];ess=[]; t=time.monotonic()
        for pos in range(0,len(queries),256):
            batch=np.arange(pos,min(pos+256,len(queries)))+len(training);q=selected[batch];disabled=head(f[q],h[q])[0];torch.testing.assert_close(disabled,control[q],rtol=1e-5,atol=1e-5)
            est,g,w=predict(batch);c.append(est.numpy());gates.append(g.numpy());ess.append((1/w.square().sum(1)).numpy())
        predict_seconds=time.monotonic()-t
    np.savez_compressed(dest/'output.npz',q=queries,disabled=control[queries].numpy(),enabled=np.concatenate(c),gate=np.concatenate(gates),effective_donors=np.concatenate(ess))
    return dict(fold=fold,train_games=tr.iloc[training].game_id.nunique(),train_tracks=len(training),test_tracks=len(queries),training_frames=train_frames,steps=steps,
                head_and_setup_seconds=head_seconds,all_seconds=time.monotonic()-start,prediction_seconds=predict_seconds,gate_mean=float(np.concatenate(gates).mean()),effective_donors_mean=float(np.concatenate(ess).mean()),
                saved_weights_sha256=sha(dest/'weights.pt'),saved_forecasts_sha256=sha(dest/'output.npz'))


if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sha(HERE/'protocol.md')==PROTOCOL and sha(PHASE/'training.npz')==FEATURES
    b=json.loads((HERE/'bank.json').read_text());assert sha(RUN/'indices.npy')==b['indices_sha256'] and sha(RUN/'distances.npy')==b['distances_sha256']
    p=json.loads((HERE/'preparation.json').read_text());assert all(sha(RUN/k)==v for k,v in p['output_sha256'].items())
    start=time.monotonic();reports=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks=[pool.submit(run,k) for k in [-1,0,1,2,3,4]]
        for task in as_completed(tasks):
            reports.append(task.result()); print('Completed fold',reports[-1]['fold'],flush=True)
    (HERE/'fits.json').write_text(json.dumps(dict(runs=sorted(reports,key=lambda x:x['fold']),wall_seconds=time.monotonic()-start,workers=6,threads=2,protocol_sha256=PROTOCOL),indent=2)+'\n')
