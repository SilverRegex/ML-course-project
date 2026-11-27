"""Evaluate saved predictions with the fixed game-clustered metric; no fitting here."""
import json,sys,time
import numpy as np
import pandas as pd
from prepare import HERE,ROOT,RUN,PHASE,PROTOCOL,FEATURES,KEY,FRAME,sha
sys.path.insert(0,str(ROOT/'research/role_priority'))
from diagnostics_routing import read_truth,SNAPSHOT,SNAPSHOT_HASH,checked_bytes
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors


def paired(frame,c,r):
    stats=paired_game_bootstrap(frame[c],frame[r],frame.game_id,resamples=2000,seed=0)
    dif=(frame[r]-frame[c]).groupby(frame.game_id).sum();return dict(**stats,wins=int((dif>0).sum()),ties=int((dif==0).sum()),losses=int((dif<0).sum()))


def evaluate(frame):
    mask={'all':np.ones(len(frame),bool),'defenders_after_one_second':frame.role.eq('Defensive Coverage')&frame.frame_id.gt(10),
          'endpoint':frame.frame_id.eq(frame.h),'defender_endpoint':frame.frame_id.eq(frame.h)&frame.role.eq('Defensive Coverage')}
    return {s:dict(rows=len(f),games=f.game_id.nunique(),rmse={k:pooled_rmse(f[k]) for k in ('parent','disabled','enabled')},
        paired_enabled_vs_disabled=paired(f,'enabled','disabled'),paired_enabled_vs_parent=paired(f,'enabled','parent')) for s,select in mask.items() if len(f:=frame[select])}


def rows(meta):
    h=meta.h.to_numpy();ix=np.repeat(np.arange(len(h)),h);t=np.arange(len(ix))-np.repeat(np.cumsum(h)-h,h)
    f=meta.iloc[ix][KEY+['role','h','fold']].reset_index(drop=True);f['frame_id']=t+1;return ix,t,f


def main():
    start=time.monotonic();assert sha(HERE/'protocol.md')==PROTOCOL
    train=pd.read_parquet(RUN/'train_keys.parquet');dev=pd.read_parquet(RUN/'dev_keys.parquet');dev['fold']=-1;n=len(train)
    with np.load(PHASE/'training.npz') as a:truth=a['error']
    trpred={k:np.full_like(truth,np.nan) for k in ['disabled','enabled']}; seen=np.zeros(n,int);records=json.loads((HERE/'fits.json').read_text()); tracks=[]
    for rec in records['runs']:
        fold=rec['fold'];dest=RUN/('full' if fold<0 else f'fold{fold}');assert sha(dest/'output.npz')==rec['saved_forecasts_sha256'] and sha(dest/'weights.pt')==rec['saved_weights_sha256']
        with np.load(dest/'output.npz') as a:
            q=a['q']; trainfold=q<n;assert trainfold.all() if fold>=0 else not trainfold.any()
            if fold>=0:
                assert np.all(train.fold.to_numpy()[q]==fold);seen[q]+=1
                for k in trpred:trpred[k][q]=a[k]
            else:
                assert np.array_equal(q,np.arange(len(dev))+n);devpred={k:a[k] for k in trpred};gates=a['gate'];effective=a['effective_donors']
        tracks.append(dict(fold=fold,gate=rec['gate_mean'],effective_neighbors=rec['effective_donors_mean']))
    assert np.all(seen==1);ix,t,trframe=rows(train); trframe['parent']=squared_errors(truth[ix,t].astype(float));
    for k in trpred:trframe[k]=squared_errors(trpred[k][ix,t].astype(float)-truth[ix,t])
    training=evaluate(trframe);byfold={str(f):evaluate(z)['all'] for f,z in trframe.groupby('fold')};
    ix,t,observed=rows(dev);sgn=dev.sign.to_numpy()[ix,None];release=dev[['release_x','release_y']].to_numpy()[ix]
    with np.load(RUN/'dev_observations.npz') as a:
        parent=release+sgn*(a['normalized_mean'][ix,t].astype(float)*a['std']+a['mean'])
    observed[['parent_x','parent_y']]=parent
    for k in devpred:observed[[k+'_x',k+'_y']]=parent+sgn*devpred[k][ix,t]
    observed['gate']=gates[ix];observed['effective_donors']=effective[ix]
    observed=observed.sort_values(FRAME,ignore_index=True); assert not observed.duplicated(FRAME).any() and len(observed)==62758
    path=RUN/'predictions.parquet';observed.to_parquet(path,index=False)
    snapshot=json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH));raw,raw_hashes=read_truth(snapshot);assert observed[FRAME].equals(raw[FRAME]) and np.array_equal(observed.role,raw.player_role)
    archive=PHASE/'predictions.parquet';phase_report=json.loads((ROOT/'research/phase_decoder/result.json').read_bytes());assert sha(archive)==phase_report['predictions_sha256'];old=pd.read_parquet(archive).sort_values(FRAME,ignore_index=True);assert observed[FRAME].equals(old[FRAME]);parity={}
    for k,ref in [('parent','champion'),('disabled','arrival')]:
        parity[k]=float(abs(observed[[k+'_x',k+'_y']].to_numpy()-old[[ref+'_x',ref+'_y']].to_numpy()).max());assert parity[k]<2e-4
    for k in ['parent','disabled','enabled']:observed[k]=squared_errors(observed[[k+'_x',k+'_y']].to_numpy()-raw[['x','y']].to_numpy())
    scores=evaluate(observed);games=observed[['game_id','parent','disabled','enabled']].assign(rows=1).groupby('game_id').sum();games.to_csv(HERE/'games.csv',float_format='%.17g')
    duplicate={}; idx=np.load(RUN/'indices.npy',mmap_mode='r')[n:]; dis=np.load(RUN/'distances.npy',mmap_mode='r')[n:];sel=np.argsort(dis.reshape(-1,120),axis=1,kind='stable')[:,:24];s=np.take_along_axis(idx.reshape(-1,120),sel,axis=1);assert not set(train.game_id.to_numpy()[s].ravel()) & set(dev.game_id)
    for key,col in [('games','game_id'),('plays','index')]:
        g=train[col].to_numpy()[s];duplicate[key]=float((1+np.count_nonzero(np.diff(np.sort(g,axis=1),axis=1),axis=1)).mean())
    report=dict(conditions='Seed-0 pass-120 Huber champion, true release. Weeks 1–16 donor/residual training; 17–18 chronological development.',
       protocol_sha256=PROTOCOL,train_base_residuals='in-sample champion residuals; outer folds hold out only parametric/metric/gate fitting and donors',development_rows=len(observed),development_plays=len(dev[KEY[:2]].drop_duplicates()),
       development=scores,training_group_heldout=training,train_fold_metrics=byfold,gate_tracks=tracks,dev_gate_quantiles=np.quantile(gates,[0,.25,.5,.75,1]).tolist(),dev_effective_donors_quantiles=np.quantile(effective,[0,.25,.5,.75,1]).tolist(),
       dev_mean_distinct_shortlist=duplicate,mean_gate_by_role=dev.assign(gate=gates).groupby('role').gate.mean().to_dict(),primary_gain=scores['all']['paired_enabled_vs_disabled']['improvement_yards'],
       distance_to_045=scores['all']['rmse']['enabled']-.45,dev_replay_max_error_yards=parity,
       costs=dict(parameter_count_memory=16*256+258+1,parameter_count_head=36882,bank_tracks=n,shortlist=24,
                  train_bank_key_bytes=n*256*4,full_padded_residual_bytes=n*48*2*4,shortlist_wall_seconds=json.loads((HERE/'bank.json').read_text())['seconds'],
                  six_fit_wall_seconds=records['wall_seconds'],score_wall_seconds=time.monotonic()-start),
       source_sha256={p.name:sha(p) for p in [HERE/'prepare.py',HERE/'bank.py',HERE/'learn.py',HERE/'score.py',HERE/'protocol.md',HERE/'fits.json',HERE/'bank.json',HERE/'preparation.json']},
       forecasts_sha256=sha(path),shared_input_sha256=FEATURES,raw_verification=raw_hashes)
    (HERE/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:dict(rows=v['rows'],scores=v['rmse'],paired=v['paired_enabled_vs_disabled']) for k,v in scores.items()},indent=2),flush=True)

if __name__=='__main__':main()
