"""Bind the frozen champion features to release-only identities, pass frames and raw training labels."""
import hashlib, io, json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]; RUN=ROOT/'runtime/supervised_analogs'; PHASE=ROOT/'runtime/phase_decoder'
sys.path[:0]=[str(ROOT/'research/phase_decoder'),str(ROOT/'research/origin_innovation')]
from data import sha, CK, CHECKPOINT
from model import champion_features, PhaseDecoder
from extract import SourceEncoder, make_plays, observation_fields, load_checkpoint
from evaluate_discovery_final import load_inputs
import fit_leading_normalization as norm

KEY=['game_id','play_id','nfl_id']; FRAME=KEY+['frame_id']
PROTOCOL='0e67136c427417e0a16f36e31d5aa364921e6361f35431c4433bb66320e3646b'
FEATURES='beed22c52fbb1d7240dfc89028db95c4b35c8323aae71f4dd09ccf25267a1f79'
FOLDS='98241cec96b2682331b1e08642dd6774e43dc30ef57987145dd2dc1afa6d4eb0'


def axes(item):
    passer=item['i_info_df'].player_role.eq('Passer').to_numpy()
    if passer.sum()!=1:raise ValueError('Expected unique passer')
    axis=item['ball_land_xy'].astype(float)-item['i_data'][passer,-1,:2].reshape(2)
    length=np.linalg.norm(axis)
    return axis/length if length>=.1 else np.array([1.,0.])


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sha(HERE/'protocol.md')!=PROTOCOL:raise ValueError('Protocol or CPU constraint')
    start=time.monotonic();torch.set_num_threads(8)
    ck=load_checkpoint(CHECKPOINT);cache,contract=load_inputs(ROOT/'data/cache/leading_reference',ck['conditions'],norm)
    if sha(PHASE/'training.npz')!=FEATURES:raise ValueError('Training features changed')
    with np.load(PHASE/'training.npz') as a: length,plays,error=a['length'],a['plays'],a['error']
    foldfile=ROOT/'research/proxy_targets/training_game_screen.json';assert sha(foldfile)==FOLDS
    foldmap={g:k for k,fold in enumerate(json.loads(foldfile.read_bytes())['folds']) for g in fold};assert len(foldmap)==240
    hashed={row['path']:row['sha256'] for row in ck['conditions']['cache_manifest']['dataset_files']};tr=cache['training'];meta=[]
    # Use observed input rows, original player slot order and known length from training cache features.
    for i,play in enumerate(tr.itertuples(index=False)):
        item=cache['data'][play.game_play_id];who=item['i_info_df'];req=who.loc[who.player_to_predict];x,y=axes(item)
        if not np.array_equal(who.player_to_predict,np.arange(len(who))<len(req)):raise ValueError('Requested slot order mismatch')
        for r in req.itertuples(index=False):meta.append((int(play.game_id),int(play.play_id),int(r.nfl_id),r.player_role,i,x,y))
    cols=KEY+['role','index','u','v'];m=pd.DataFrame(meta,columns=cols); assert np.array_equal(m['index'],plays); m['fold']=m.game_id.map(foldmap);m['h']=length
    origin=ROOT/'runtime/origin_innovation/extraction';f=origin/'train_features.parquet';assert sha(f)=='684ed0522b8ab53b1ecf12d08bdefa9c26fda470aaf145cb2f75cb54d9914640'
    f=pd.read_parquet(f,columns=FRAME+['play_direction','pred_x','pred_y','player_role','horizon']); ids=np.repeat(np.arange(len(m)),length)
    want=m.iloc[ids][KEY].reset_index(drop=True); ends=np.cumsum(length); want['frame_id']=np.arange(len(ids))-np.repeat(ends-length,length)+1
    raw=[]
    for w,p in tr.groupby('week'):
        path=f'data/raw/train/output_2023_w{w:02d}.csv';assert sha(ROOT/path)==hashed[path]; raw.append(pd.read_csv(ROOT/path,float_precision='round_trip').merge(p[KEY[:2]].astype('int64'),on=KEY[:2],validate='many_to_one'))
    matched=want.merge(f,on=FRAME,how='left',validate='one_to_one').merge(pd.concat(raw),on=FRAME,how='left',validate='one_to_one');assert len(matched)==498849 and np.array_equal(matched.player_role,m.role.to_numpy()[ids]) and np.array_equal(matched.horizon,length[ids])
    actual=(matched[['x','y']].to_numpy()-matched[['pred_x','pred_y']].to_numpy())*np.where(matched.play_direction.eq('right'),1.,-1.)[:,None]
    diff=float(abs(actual-error[ids,matched.frame_id-1]).max());assert diff<2e-4
    m.to_parquet(RUN/'train_keys.parquet',index=False); print(f'Aligned {len(m)} tracks / {len(ids)} raw train labels; max error delta {diff:.8g} yd',flush=True)
    from nfl_champion import ChampionModel
    model=ChampionModel().eval().requires_grad_(False);model.load_state_dict(ck['state_dict']); encoder=SourceEncoder(contract)
    dev=cache['validation']; frames=[];features=[];means=[]
    assert set(dev.game_id.astype(int)).isdisjoint(foldmap)
    for w,group in dev.groupby('week'):
        path=f'data/raw/train/input_2023_w{w:02d}.csv';assert sha(ROOT/path)==hashed[path]; inp=pd.read_csv(ROOT/path,usecols=FRAME+['x','y','player_to_predict','player_role','play_direction','num_frames_output']);obs={k:observation_fields(cache['data'][k]) for k in group.game_play_id}; scenes=make_plays(inp,group,obs,w)
        for st in range(0,len(scenes),64):
            chunk=scenes[st:st+64]; b=encoder.inputs(chunk); n=torch.tensor([len(z.ids) for z in chunk]);b['requested_player_mask']=torch.arange(22)<n[:,None];b['forecast_horizon']=torch.tensor([z.horizon for z in chunk]);ftr,mean,h=champion_features(model,b);features.append(ftr.numpy());means.append(mean.numpy())
            for z in chunk:
                u,v=axes(obs[f'{z.game}_{z.play}']);sign=1 if z.direction=='right' else -1
                for ident,role,anchor in zip(z.ids,z.roles,z.prefix_xy[:,-1],strict=True):frames.append((z.game,z.play,int(ident),role,z.horizon,u,v,sign,*anchor))
    dm=pd.DataFrame(frames,columns=KEY+['role','h','u','v','sign','release_x','release_y']);dm.to_parquet(RUN/'dev_keys.parquet',index=False)
    assert not dm.duplicated(KEY).any() and dm.h.sum()==62758 and len(dm)==5038
    np.savez(RUN/'dev_observations.npz',features=np.concatenate(features),normalized_mean=np.concatenate(means),mean=encoder.mean,std=encoder.std)
    manifest=dict(protocol_sha256=PROTOCOL,features_sha256=FEATURES,folds_sha256=FOLDS,champion=CK,train_residual_key_parity_max_yards=diff,train_games=240,train_tracks=len(m),dev_tracks=len(dm),wall_seconds=time.monotonic()-start,output_sha256={p:sha(RUN/p) for p in ['train_keys.parquet','dev_keys.parquet','dev_observations.npz']});(HERE/'preparation.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Development observations ready; no development outputs read.',flush=True)

if __name__=='__main__':main()
