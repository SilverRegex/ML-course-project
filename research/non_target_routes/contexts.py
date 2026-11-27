"""Release-time defender features, shared assignment and complete role-base row map."""
from collections import Counter
import json
import numpy as np
from data import ARM, BASE, HERE, KEY, OUT, PLAY, PROTOCOL, dump, labels, sha, source
from routes import assign, chord, continue_routes


def load_prior():
    path=OUT/'runner_ridges.npz';record=json.loads((HERE/'prior_receipt.json').read_bytes())
    if record['weights_sha256']!=sha(path) or record['protocol_sha256']!=PROTOCOL:raise ValueError('Prior binding differs')
    with np.load(path) as z: return z['models'],dict(zip(z['games'].tolist(),z['fold'].tolist(),strict=True))


def scene_context(scene, original_proposals, weights):
    """Build flat defender-frame features in canonical axes, preserving each release anchor."""
    runner_ids,runners,defender_ids,defenders,sign,h=scene
    d=len(defenders);n=len(runners);t=np.arange(1,h+1)*.1
    if original_proposals.shape!=(d,h,2):raise ValueError('Missing defender proposal')
    origin=defenders[:,-1]; selected,ties=assign(origin,runners[:,-1],runner_ids)
    if not d or not n:
        zero=np.zeros((d*h,FEATURE_DIM),np.float32)
        return dict(constant=zero,learned=zero.copy()),selected,ties,0.
    # Subtract original observed release in original axes, then convert the displacement.
    original_anchor=origin if sign==1 else np.array([120.,53.3])-origin
    def_path=(original_proposals-original_anchor[:,None])*sign
    def_v=np.diff(def_path,axis=1,prepend=np.zeros((d,1,2)))/.1
    r0=runners[selected,-1]; gap0=r0-origin
    constant,learned=continue_routes(runners,weights,h)
    def expand(a):return np.broadcast_to(a[:,None],(d,h,a.shape[-1]))
    clock=np.broadcast_to(np.stack([t/3,np.full(h,h*.1/3),t/(h*.1)],axis=-1),(d,h,3))
    common=[expand(origin/np.array([120.,53.3])),expand(chord(defenders)/10),expand(gap0/12),
            expand(chord(runners)[selected]/10),def_path/12,def_v/10]
    out={}
    for name,all_paths in [('constant',constant),('learned',learned)]:
        path=all_paths[selected]; vel=np.diff(path,axis=1,prepend=np.zeros((d,1,2)))/.1
        gap=gap0[:,None]+path-def_path
        out[name]=np.concatenate([*common,path/12,vel/10,gap/12,np.linalg.norm(gap,axis=-1,keepdims=True)/12,clock],axis=-1).reshape(d*h,-1).astype('float32')
    return out,selected,ties,float(np.square((learned-constant)[selected]).sum())


FEATURE_DIM=22  # Six shared vectors, three trajectory vectors, distance and three clock scalars.


def build(split, prior, folds):
    rows,scenes,meta=source(split);counts=Counter();parts={k:[] for k in ARM};segments=[];base_index=[];available=[];assigned=[];signs=[];runner_difference=0.
    proposal_xy = rows[['pred_x','pred_y']].to_numpy()
    for play_index,(key,idx) in enumerate(rows.groupby(PLAY,sort=True).indices.items()):
        scene=scenes[key]; rid,rxy,did,dxy,sign,h=scene
        ids=rows.nfl_id.to_numpy()[idx].reshape(-1,h); frames=rows.frame_id.to_numpy()[idx].reshape(-1,h)
        if (not np.all(ids==ids[:,:1]) or not np.all(frames==np.arange(1,h+1))):raise ValueError('Incomplete proposal or unsorted frames')
        dslot=np.isin(ids[:,0],did)
        if not np.array_equal(ids[dslot,0],did):raise ValueError('Defender identity mismatch')
        di=idx.reshape(-1,h)[dslot].ravel(); proposal=proposal_xy[di].reshape(len(did),h,2)
        if split=='dev' and key[0] in folds: raise ValueError('Fold game overlap')
        weights=prior[folds[key[0]]] if split=='train' else prior[4]
        x,sel,ties,disp_sse=scene_context(scene,proposal,weights);runner_difference+=disp_sse
        counts.update(plays=1,runner_tracks=len(rid),requested_defender_tracks=len(did),requested_defender_rows=len(di),
                      release_ties=ties,assigned_distinct_runner_tracks=len(np.unique(sel[sel>=0])),assigned_defender_tracks=int((sel>=0).sum()),
                      plays_without_other_runners=int(len(rid)==0),fallback_defender_rows=int((sel<0).sum())*h,
                      plays_without_requested_defenders=int(len(did)==0))
        for name in ARM:
            if len(x[name]) and x[name].shape!=(len(di),FEATURE_DIM):raise ValueError('Unexpected feature width')
            # A scene without an assignment returns exact role-base identity.
            parts[name].append(x[name])
        base_index.append(di);segments.append(len(di)); signs.append(np.full(len(di),sign,np.int8)); available.append(np.repeat(sel>=0,h))
        assigned.append(np.repeat(rid[sel] if len(rid) else np.full(len(sel),-1,np.int64),h))
    arrays={k:np.concatenate(v) for k,v in parts.items()}; arrays.update(indices=np.concatenate(base_index),segments=np.array(segments),
        available=np.concatenate(available),assigned_id=np.concatenate(assigned),sign=np.concatenate(signs))
    ix=arrays['indices']; arrays['time']=rows.frame_id.to_numpy(dtype='float32')[ix]*.1
    if (not np.array_equal(ix,np.flatnonzero(rows.player_role.eq('Defensive Coverage'))) or len(segments)!=meta['plays'] or
            not all(np.isfinite(arrays[k]).all() for k in ARM)):raise ValueError('Dropped defender or invalid features')
    counts['assigned_defender_rows']=int(arrays['available'].sum())
    meta.update(coverage=dict(counts),selected_runner_path_difference_rms_yards=float(np.sqrt(runner_difference/(2*counts['assigned_defender_rows']))))
    return rows,arrays,meta,scenes


def train_features():
    import time
    start=time.monotonic();prior,folds=load_prior();rows,a,meta,_=build('train',prior,folds)
    truth,hashes=labels(rows,'train');idx=a['indices']; a['target']=((truth[idx]-rows[['pred_x','pred_y']].to_numpy()[idx])*a['sign'][:,None]).astype('float32')
    dest=OUT/'train.npz';np.savez(dest,**a)
    dump(HERE/'train_features.json',dict(protocol_sha256=PROTOCOL,prior_sha256=sha(OUT/'runner_ridges.npz'),features_sha256=sha(dest),
        source_sha256=sha(HERE/'contexts.py'),training=meta,raw_training_target_sha256=hashes,seconds=time.monotonic()-start))
    print(meta['coverage'],flush=True)

if __name__=='__main__':train_features()
