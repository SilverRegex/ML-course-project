"""Pair native training tracks at release and train two budget-matched champion decoders."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
available=sorted(os.sched_getaffinity(0));cpus=available[-8:-4] if len(available)>=8 else available[:4]
os.sched_setaffinity(0,cpus)
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/vicinal_trajectories'
PROTOCOL='fb8df795709fb2cdf39f022b44c329417e9c985d763c28a3ea2b62642195241b'
CONTEXTS=ROOT/'runtime/transfer_weighting/training.pt'
CONTEXT_HASH='ebbd55d8d23faed36218175a34af96b0a3d434fbf08a7b2695ac4a65ae4b0381'
sys.path.insert(0,str(HERE.parent/'origin_distillation'))
from paired import KEYS, manifest, origins, packed_mean, plays_for, require


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(p, obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def setup():
    torch.set_num_threads(min(4,len(cpus)));torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    require(sha(HERE/'protocol.md')==PROTOCOL and sha(CONTEXTS)==CONTEXT_HASH,'Wrong study protocol or release-state cache')
    import pyarrow as pa
    pa.set_cpu_count(1);pa.set_io_thread_count(1)


def training_data(ck):
    raw=torch.load(CONTEXTS,map_location='cpu',weights_only=True)
    b={k:raw[k] for k in ['states','true_xy','horizon','sign','receiver','anchor','counts','target_mean','target_std']};del raw
    rec=manifest();cache,_=origins.load_inputs(origins.CACHE,ck['conditions'],origins.norm);roster=cache['training']
    require(len(roster)==12544 and roster.game_id.nunique()==240 and set(roster.week)==set(range(1,17)), 'Wrong fitting roster')
    # Pairing data are built from observations and request metadata only. Index using the frozen cached slot order.
    pieces=[]
    for j,row in enumerate(roster.itertuples(index=False)):
        item=origins.observation_fields(cache['data'][row.game_play_id]);info=item['i_info_df'];n=int(b['counts'][j]);q=np.flatnonzero(info.player_role.eq('Passer'))
        require(len(q)==1 and np.array_equal(info.player_to_predict.to_numpy(),np.arange(len(info))<n),'Unknown source layout')
        hist=item['i_data'];k=min(3,hist.shape[1]-1);require(k>0,'Missing release velocity interval')
        v=(hist[:n,-1,:2].astype(float)-hist[:n,-1-k,:2].astype(float))/(.1*k)
        land=np.asarray(item['ball_land_xy'],dtype=float);qb=hist[q[0],-1,:2].astype(float);p=hist[:n,-1,:2].astype(float)
        pieces.append(pd.DataFrame(dict(game_id=int(row.game_id),play_id=int(row.play_id),week=int(row.week),
            nfl_id=info.nfl_id.iloc[:n].astype(int).to_numpy(),player_role=info.player_role.iloc[:n].to_numpy(),
            vx=v[:,0],vy=v[:,1],flight_x=land[0]-qb[0],flight_y=land[1]-qb[1],gap_x=land[0]-p[:,0],gap_y=land[1]-p[:,1],
            obs_x=p[:,0],obs_y=p[:,1])))
    del cache
    table=pd.concat(pieces,ignore_index=True);n=len(table);h=b['horizon'].numpy();table['horizon']=h
    require(n==40981 and b['states'].shape==(n,256) and np.array_equal(table.player_role.eq('Targeted Receiver'),b['receiver']) and
            not table.duplicated(KEYS[:3]).any() and int(h.sum())==498849,'Requested slots/rows differ')
    feat=origins.OUTPUT/'train_features.parquet';labels=origins.OUTPUT/'train_labels.parquet'
    require(sha(feat)==rec['artifacts'][feat.name] and sha(labels)==rec['artifacts'][labels.name],'Extraction identity differs')
    m=np.arange(48)[None]<h[:,None];i,t=np.nonzero(m);keys=pd.MultiIndex.from_arrays([table[c].to_numpy()[i] for c in KEYS[:3]]+[t+1],names=KEYS)
    f=pd.read_parquet(feat,columns=KEYS+['horizon','player_role','play_direction','release_x','release_y','pred_x','pred_y']).set_index(KEYS,verify_integrity=True)
    truth=pd.read_parquet(labels).set_index(KEYS,verify_integrity=True)
    require(len(f)==len(truth)==len(keys) and keys.is_unique and f.index.equals(truth.index) and f.index.get_indexer(keys).min()>=0,'Incomplete training key grid')
    f=f.loc[keys];sign=b['sign'].numpy();anchor=b['anchor'].numpy()
    require(np.array_equal(f[['release_x','release_y']],anchor[i]) and np.array_equal(f.horizon,h[i]) and
            np.array_equal(f.player_role,table.player_role.to_numpy()[i]) and np.array_equal(np.where(f.play_direction.eq('right'),1.,-1.),sign[i]) and
            np.array_equal(truth.loc[keys][['x','y']],b['true_xy'].numpy()[m]),'Original labels or release keys differ')
    np.testing.assert_allclose(table[['obs_x','obs_y']],np.where(sign[:,None]>0,anchor,np.array([120.,53.3])-anchor),atol=1e-5,rtol=0)
    table['side']=np.where(table.flight_y>1,1,np.where(table.flight_y< -1,-1,0))
    return b,table,f[['pred_x','pred_y']].to_numpy(),m


def pair_tracks(table,states):
    metadata=['vx','vy','flight_x','flight_y','gap_x','gap_y'];raw=table[metadata].to_numpy(float)
    scale=np.array([2.5,2.5,8,8,6,6]);z=states.numpy().astype(float);norms=np.linalg.norm(z,axis=1)
    require(np.isfinite(raw).all() and np.isfinite(z).all() and (norms>0).all(),'Invalid release descriptor')
    z/=norms[:,None];edges=[];game=table.game_id.to_numpy();n=len(table)
    for group in table.groupby(['player_role','horizon','side'],sort=True).indices.values():
        if len(group)<2:continue
        geom=raw[group]/scale;k=min(33,len(group));tree=cKDTree(geom)
        _,near=tree.query(geom,k=k,workers=1)
        # Explicitly remove self before truncation (including identical descriptors).
        own=np.repeat(group,k);other=group[near.reshape(-1)];keep=own!=other
        own,other=own[keep],other[keep]
        row_start=np.searchsorted(own,own,side='left');top=np.arange(len(own))-row_start<32
        a,b=own[top],other[top];different=game[a]!=game[b];a,b=a[different],b[different]
        if not len(a):continue
        a,b=np.unique(np.sort(np.column_stack((a,b)),axis=1),axis=0).T
        diff=raw[a]-raw[b];deltas=np.linalg.norm(diff.reshape(-1,3,2),axis=-1)
        keep=(deltas<=[2.5,8.,6.]).all(1);a,b=a[keep],b[keep];diff=diff[keep];deltas=deltas[keep]
        # Keep the cosine calculation bounded for the most frequent horizon and role.
        cos=np.concatenate([np.einsum('ij,ij->i',z[a[j:j+4096]],z[b[j:j+4096]]) for j in range(0,len(a),4096)]) if len(a) else np.empty(0)
        keep=cos>=.75;a,b=a[keep],b[keep];cos=cos[keep];deltas=deltas[keep]
        if len(a):
            cost=((diff[keep]/scale)**2).sum(1)+(1-cos)/.25
            edges.append(np.column_stack((a,b,cost,cos,deltas)))
    donor=np.arange(n);chosen=[]
    if edges:
        all_edges=np.concatenate(edges);order=np.lexsort((all_edges[:,1],all_edges[:,0],all_edges[:,2]))
        for edge in all_edges[order]:
            a,b=int(edge[0]),int(edge[1])
            if donor[a]==a and donor[b]==b:
                donor[a],donor[b]=b,a;chosen.append(edge)
    pairs=pd.DataFrame(chosen,columns=['anchor','donor','cost','cosine','velocity_gap','flight_gap','landing_gap']).astype({'anchor':int,'donor':int})
    matched=donor!=np.arange(n)
    require(np.array_equal(donor[donor],np.arange(n)) and np.all(game[matched]!=game[donor[matched]]) and
            all(np.array_equal(table[c],table[c].to_numpy()[donor]) for c in ('player_role','horizon','side')),'Invalid donor map')
    for col in KEYS[:3]+['week','player_role','horizon','side']:
        for label in ['anchor','donor']:pairs[f'{label}_{col}']=table[col].to_numpy()[pairs[label]]
    return donor,pairs


def batches(donor,epoch):
    blocks=[[i] if j==i else [i,j] for i,j in enumerate(donor) if i<=j]
    order=np.random.default_rng(20261128+epoch).permutation(len(blocks));batch=[]
    for k in order:
        if len(batch)+len(blocks[k])>256:yield np.array(batch);batch=[]
        batch+=blocks[k]
    if batch:yield np.array(batch)


def fit(name,source,b,donor,output):
    start=time.monotonic();cpu=time.process_time();model=copy.deepcopy(source)
    for mod in (model.pred_sequence_layer,model.head.model,model.head.head_mu):mod.requires_grad_(True)
    params={k:v for k,v in model.named_parameters() if v.requires_grad};require(sum(v.numel() for v in params.values())==407362,'Decoder scope changed')
    ema={k:v.detach().clone() for k,v in params.items()};opt=torch.optim.AdamW(params.values(),lr=.0001,weight_decay=.0001)
    z=b['states'];h=b['horizon'];target=(b['true_xy']-b['anchor'][:,None])*b['sign'][:,None,None];alpha=.25 if name=='interpolated' else 0.
    clock=torch.arange(48)[None];updates=0;history=[];digest=hashlib.sha256()
    for ep in range(3):
        sse=0.;rows=0;seen=np.zeros(len(z),int);batches_this=0
        for ix in batches(donor,ep):
            j=donor[ix];require(np.array_equal(np.sort(ix),np.sort(j)), 'Pair split across updates')
            seen[ix]+=1;digest.update(np.asarray([len(ix),*ix],dtype='<i8').tobytes());batches_this+=1
            pred=packed_mean(model,torch.cat((z[ix],torch.lerp(z[ix],z[j],alpha))),slice(None)).double()
            pred=pred*b['target_std']+b['target_mean'];y=target[ix];goals=torch.cat((y,torch.lerp(y,target[j],alpha)))
            mask=(clock<h[ix,None]).repeat(2,1);err=(pred-goals)[mask];loss=err.square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for k,v in params.items():ema[k].lerp_(v,.01)
            rows+=int(mask.sum());sse+=float(loss.detach())*err.numel();updates+=1
        require(np.array_equal(seen,np.ones_like(seen)) and rows==2*498849,'Unmatched original exposure')
        history.append(dict(pass_number=ep+1,updates=batches_this,both_view_rows=rows,mse=sse/(2*rows)))
        print(name,'pass',ep+1,'updates',updates,'seconds',round(time.monotonic()-start,1),flush=True)
    path=output/(name+'.pt');torch.save(dict(state=ema,arm=name,source_sha256=origins.CHECKPOINT_SHA,protocol_sha256=PROTOCOL,updates=updates),path)
    return dict(updates=updates,per_pass=history,order_sha256=digest.hexdigest(),trainable_parameters=407362,state_sha256=sha(path),
                wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu)


def run():
    setup();start=time.monotonic();cpu=time.process_time();output=OUT/'fit';output.mkdir(exist_ok=False)
    ck=origins.load_checkpoint(origins.CHECKPOINT);source=origins.ChampionModel().eval().requires_grad_(False);source.load_state_dict(ck['state_dict'])
    b,table,frozen,valid=training_data(ck);replayed=[]
    with torch.inference_mode():
        for i in range(0,len(table),256):
            sl=slice(i,i+256);norm=packed_mean(source,b['states'][sl],slice(None)).double()
            xy=b['anchor'][sl,None]+b['sign'][sl,None,None]*(norm*b['target_std']+b['target_mean']);replayed.append(xy.numpy()[valid[sl]])
    delta=float(np.max(np.abs(np.concatenate(replayed)-frozen)));require(delta<=2e-4,'Native packing or source-head replay failed');del replayed
    donor,pairs=pair_tracks(table,b['states']);pairs.to_parquet(output/'pairs.parquet',index=False)
    matched=donor!=np.arange(len(donor));summary={}
    for role,g in table.groupby('player_role'):
        ix=g.index.to_numpy();summary[role]=dict(tracks=len(ix),matched=int(matched[ix].sum()),rows=int(g.horizon.sum()),
                                                 matched_rows=int(g.horizon.to_numpy()[matched[ix]].sum()))
    preparation=time.monotonic()-start
    print('Training views locked;',len(pairs),'disjoint pairs,',int((~matched).sum()),'native fallback tracks;',round(preparation,1),'s',flush=True)
    fits={a:fit(a,source,b,donor,output) for a in ['native','interpolated']}
    require(fits['native']['updates']==fits['interpolated']['updates'] and fits['native']['order_sha256']==fits['interpolated']['order_sha256'],
            'Unmatched update count or training order')
    distance={k:{s:float(v) for s,v in zip(['min','median','max'],np.quantile(pairs[k],[0,.5,1]),strict=True)}
              for k in ['cosine','velocity_gap','flight_gap','landing_gap'] if len(pairs)}
    dump(output/'fit.json',dict(protocol_sha256=PROTOCOL,source_sha256=origins.CHECKPOINT_SHA,cache_sha256=CONTEXT_HASH,
        pair_sha256=sha(output/'pairs.parquet'),pair_count=len(pairs),fallback_tracks=int((~matched).sum()),coverage=summary,
        pair_distances=distance,train_games=240,train_plays=12544,train_rows=498849,training_replay_delta_yards=delta,
        donor_target_weight=.25,second_view_fraction=.5,preparation_seconds=preparation,fits=fits,script_sha256=sha(Path(__file__)),
        cpu_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu))


if __name__=='__main__':run()
