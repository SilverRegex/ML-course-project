"""Exact release-only nearest-neighbor search, retaining 24 candidates in each train-game fold."""
import json,time
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import normalize
from prepare import RUN,HERE,PHASE,PROTOCOL,sha


def main():
    assert sha(HERE/'protocol.md')==PROTOCOL
    start=time.monotonic();torch.set_num_threads(6)
    preparation=json.loads((HERE/'preparation.json').read_text())
    for f,h in preparation['output_sha256'].items():assert sha(RUN/f)==h
    with np.load(PHASE/'training.npz') as tr, np.load(RUN/'dev_observations.npz') as de:
        x=normalize(torch.from_numpy(np.concatenate((tr['features'][:,:256],de['features'][:,:256]))),dim=1)
    tr=pd.read_parquet(RUN/'train_keys.parquet');de=pd.read_parquet(RUN/'dev_keys.parquet');de['fold']=-1
    m=pd.concat((tr,de),ignore_index=True);role=m.role.to_numpy();fold=m.fold.to_numpy();games=m.game_id.to_numpy();lh=torch.tensor(np.log(m.h.to_numpy()),dtype=x.dtype)
    assert set(games[fold<0]).isdisjoint(set(games[fold>=0]))
    shape=(len(m),5,24);ind=np.full(shape,-1,'int32');dist=np.full(shape,np.inf,'float32'); audits=[]
    for donor_fold in range(5):
        for name in sorted(set(role)):
            q=np.flatnonzero((role==name)&(fold!=donor_fold));d=np.flatnonzero((role==name)&(fold==donor_fold));dz=x[d];dl=lh[d]
            for qi in np.array_split(q,(len(q)+255)//256):
                scores=1-x[qi]@dz.T+.25*(lh[qi,None]-dl)**2
                ds,ix=torch.topk(scores,24,dim=1,largest=False,sorted=True)
                rows=d[ix.numpy()];assert np.all(games[qi,None]!=games[rows]) and (rows<len(tr)).all()
                ind[qi,donor_fold]=rows;dist[qi,donor_fold]=ds.numpy()
            audits.append(dict(fold=donor_fold,role=name,queries=len(q),donor_tracks=len(d)))
        print(f'Searched donor fold {donor_fold+1}/5 in {time.monotonic()-start:.1f}s',flush=True)
    np.save(RUN/'indices.npy',ind);np.save(RUN/'distances.npy',dist)
    (HERE/'bank.json').write_text(json.dumps(dict(k=24,train_tracks=len(tr),dev_tracks=len(de),folds=audits,seconds=time.monotonic()-start,
        same_game_donors=0,development_donors=0,protocol_sha256=PROTOCOL,indices_sha256=sha(RUN/'indices.npy'),distances_sha256=sha(RUN/'distances.npy')),indent=2)+'\n')

if __name__=='__main__':main()
