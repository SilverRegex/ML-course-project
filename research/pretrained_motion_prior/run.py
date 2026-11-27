"""Offline paired Chronos-Bolt-Tiny frozen motion-prior test."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'runtime/pretrained_motion_prior'
MODEL=OUT/'model'
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
    raise ValueError('Set empty CUDA_VISIBLE_DEVICES for CPU-only execution')
os.environ.update(HF_HOME=str(OUT/'tmp/hf'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
sys.path[:0]=[str(OUT/'packages'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
import torch
from chronos.chronos_bolt import ChronosBoltModelForForecasting as Bolt
from safetensors.torch import load_file
from transformers import T5Config
from analyze_leading import paired_game_bootstrap,pooled_rmse,squared_errors

EX=ROOT/'runtime/origin_innovation/extraction'
KEY=['game_id','play_id','nfl_id','frame_id']; TRACK=KEY[:3];PLAY=KEY[:2]
ROLES=('Defensive Coverage','Targeted Receiver');ARMS=('pretrained','random')
PROTOCOL='d5c8e946dcf7d41036a19bf55fc34f18bcb2a4a597b1f67774ed30d457993710'
WEIGHT='75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32'
REV='a0e552de83495b5c28c14c71c374f3e33280b340'
MODEL_CODE='7b01a98ae3431b9f83a754e4b4b6f4ceb6fc225fa1bab8b42f404f008c707200'
MANIFEST='827e5006dcfe18f3bbcf87be9d5400348dc351722a22762c1d5dee22f40364ef'


def check(ok,msg):
    if not ok:raise ValueError(msg)


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def store(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


def state_digest(model):
    digest=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        digest.update(name.encode());digest.update(t.detach().numpy().tobytes())
    return digest.hexdigest()


def frozen_model(arm):
    torch.random.default_generator.manual_seed(932)
    config=T5Config.from_json_file(str(MODEL/'config.json'))
    model=Bolt(config).cpu().eval().requires_grad_(False)
    if arm=='pretrained':
        check(sha(MODEL/'model.safetensors')==WEIGHT,'Changed weights')
        state=load_file(str(MODEL/'model.safetensors'),device='cpu')
        aliases={'encoder.embed_tokens.weight','decoder.embed_tokens.weight'}
        check(set(model.state_dict())-state.keys()==aliases and not state.keys()-model.state_dict().keys(),'Weight schema')
        for name in aliases:state[name]=state['shared.weight']
        model.load_state_dict(state,strict=True)
        check(model.encoder.embed_tokens.weight is model.shared.weight and model.decoder.embed_tokens.weight is model.shared.weight,'Invalid weight tying')
    check(model.chronos_config.prediction_length==64 and sum(p.numel() for p in model.parameters())==8652672,'Model size/layout')
    return model


@dataclass
class Split:
    rows: pd.DataFrame
    tracks: pd.DataFrame
    series: torch.Tensor
    row: np.ndarray
    step: np.ndarray
    sign: np.ndarray
    release: np.ndarray
    vel: np.ndarray
    base: np.ndarray
    lengths: np.ndarray


def inputs(split,manifest,observations):
    path=EX/(split+'_features.parquet');check(sha(path)==manifest['artifacts'][path.name],'Wrong feature file')
    f=pd.read_parquet(path,columns=KEY+['week','player_role','play_direction','horizon','release_x','release_y','pred_x','pred_y']).sort_values(KEY,ignore_index=True)
    tr=f.loc[f.frame_id==1].reset_index(drop=True);row=np.repeat(np.arange(len(tr)),tr.horizon.to_numpy(int));step=f.frame_id.to_numpy(int)-1
    check(len(f)==manifest['coverage'][split]['rows']==len(row) and np.array_equal(f[TRACK],tr[TRACK].to_numpy()[row]),'Track layout')
    check(np.array_equal(step,np.arange(len(f))-np.repeat(tr.horizon.cumsum()-tr.horizon,tr.horizon)) and tr.horizon.between(1,48).all(),'Gaps in forecast clock')
    check(not f.duplicated(KEY).any() and set(tr.player_role)==set(ROLES),'Request keys/roles')
    raw=tr[['release_x','release_y']].to_numpy(); signs=np.where(tr.play_direction.eq('right'),1.,-1.)
    buf=np.full((len(tr),4,32),np.nan,dtype=np.float32);lengths=np.empty(len(tr),int)
    for (g,p),ix in tr.groupby(PLAY,sort=False).indices.items():
        item=observations[f'{g}_{p}']; info=item['i_info_df']; storage=info.nfl_id.to_numpy(np.int64)
        slots=pd.Index(storage).get_indexer(tr.nfl_id.iloc[ix]);check((slots>=0).all() and info.player_to_predict.to_numpy()[slots].all(),'Unrequested tracking slot')
        h=item['i_data'][slots,-32:];xy=h[:,:,:2];n=h.shape[1]
        expected=np.where(signs[ix,None]>0,raw[ix],np.array([120.,53.3])-raw[ix]).astype('float32')
        check(np.array_equal(expected,xy[:,-1]) and np.isfinite(h).all(),'Release position/series mismatch')
        angle=np.deg2rad(h[:,:,4]);v=h[:,:,2:3]*np.stack((np.cos(angle),np.sin(angle)),-1)
        buf[ix,:,-n:]=np.concatenate((xy-xy[:,-1:],v),-1).transpose(0,2,1);lengths[ix]=n
    return Split(f,tr,torch.from_numpy(buf),row,step,signs,raw,buf[:,2:,-1].astype(float),f[['pred_x','pred_y']].to_numpy(),lengths)


def truth(split,s,manifest):
    weeks=range(1,17) if split=='train' else (17,18)
    check(set(s.rows.week)==set(weeks),'Wrong split weeks');parts=[]
    for w in weeks:
        p=ROOT/f'data/raw/train/output_2023_w{w:02d}.csv';check(sha(p)==manifest['raw_sha256'][p.name],'Raw hash')
        frame=pd.read_csv(p,usecols=KEY+['x','y']);plays=s.rows.loc[s.rows.week==w,PLAY].drop_duplicates()
        if split=='train':frame=frame.merge(plays,on=PLAY,how='inner',validate='many_to_one')
        parts.append(frame)
    f=pd.concat(parts).sort_values(KEY,ignore_index=True);check(f[KEY].equals(s.rows[KEY]) and not f.duplicated(KEY).any(),'Raw keys differ')
    y=f[['x','y']].to_numpy();check(np.isfinite(y).all(),'Raw nonfinite coordinate');return y


@torch.inference_mode()
def extract(model,s,arm,split):
    start=time.monotonic(); slots=s.series.reshape(-1,32); values=[]
    # Each block is compressed to four 2-D release-time features before retention.
    for begin in range(0,len(slots),512):
        context=slots[begin:begin+512]; q=model(context=context).quantile_preds
        check(q.shape==(len(context),9,64) and torch.isfinite(q).all(),'Invalid frozen forecast')
        z=q[:,:,[*range(48)]].reshape(-1,4,9,48)
        med=z[:,:,4]; asym=.5*(z[:,:,0]+z[:,:,8])-med
        value=torch.stack((med[:,:2],med[:,2:].cumsum(-1)*.1,asym[:,:2],asym[:,2:].cumsum(-1)*.1),dim=1)
        values.append(value.permute(0,3,1,2).contiguous().numpy())
        if begin==0 or (begin//512+1)%100==0:print(arm,split,begin+len(context),'/',len(slots),'series',round(time.monotonic()-start,1),'s',flush=True)
    out=np.concatenate(values)[s.row,s.step];return out.astype(float),time.monotonic()-start


def design(s,priors):
    ix=s.row; t=(s.step+1)*.1; duration=s.tracks.horizon.to_numpy()[ix]*.1
    disp=(s.base-s.release[ix])*s.sign[ix,None];tv=t[:,None]*s.vel[ix]
    common=np.broadcast_to(np.column_stack([t,t*t/duration,t*duration])[:,:,None],(len(t),3,2))
    return np.concatenate((common,np.stack((disp,tv-disp,priors[:,0]-disp,priors[:,1]-disp,priors[:,2],priors[:,3]),axis=1)),axis=1)


def fit(s,priors,y):
    x=design(s,priors);target=(y-s.base)*s.sign[s.row,None];result={}
    for role in ROLES:
        sel=s.rows.player_role.eq(role).to_numpy(); groups=[]
        for axis in range(2):
            a=x[sel,:,axis]; scale=np.sqrt(np.square(a).mean(0)).clip(1e-6); z=a/scale
            gram=z.T@z+.01*len(z)*np.eye(9);b=np.linalg.solve(gram,z.T@target[sel,axis]);check(np.isfinite(b).all(),'Invalid fit')
            groups.append(dict(scale=scale.tolist(),coeff=b.tolist(),rows=len(z),condition=float(np.linalg.cond(gram))))
        result[role]=groups
    return result


def predict(s,prior,reg):
    x=design(s,prior); corr=np.empty_like(s.base)
    for role in ROLES:
        sel=s.rows.player_role.eq(role).to_numpy()
        for ax,group in enumerate(reg[role]):corr[sel,ax]=(x[sel,:,ax]/group['scale'])@group['coeff']
    return s.base+corr*s.sign[s.row,None]


def compare(s,pred,y):
    masks={'all':np.ones(len(y),bool),'defender':s.rows.player_role.eq(ROLES[0]),'receiver':s.rows.player_role.eq(ROLES[1]),'after_one_second':s.step>=10}
    errors={k:squared_errors(v-y) for k,v in pred.items()}; scores={k:{n:pooled_rmse(e[v]) for n,e in errors.items()} for k,v in masks.items()}
    games=pd.DataFrame({'game_id':s.rows.game_id,'coordinates':2,**{a+'_sse':e for a,e in errors.items()}}).groupby('game_id').sum()
    games.to_csv(HERE/'games.csv',float_format='%.17g');paired={}
    for mask,sel in masks.items():
        paired[mask]={}
        for a,b in [('pretrained','random'),('pretrained','champion'),('random','champion')]:
            g=s.rows.game_id[sel].to_numpy(); ci=paired_game_bootstrap(errors[a][sel],errors[b][sel],g,resamples=2000,seed=0)
            dif=pd.Series(errors[b][sel]-errors[a][sel]).groupby(g).sum();ci.update(wins=int((dif>0).sum()),ties=int((dif==0).sum()),losses=int((dif<0).sum()))
            paired[mask][a+'_vs_'+b]=ci
    return scores,paired,{k:int(np.sum(v)) for k,v in masks.items()}


def run():
    check(sha(HERE/'protocol.md')==PROTOCOL and sha(EX/'manifest.json')==MANIFEST,'Protocol/extractor mismatch')
    check(sha(OUT/'packages/chronos/chronos_bolt.py')==MODEL_CODE and sha(MODEL/'config.json')=='278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0','Changed upstream model code/config')
    reg=json.loads((MODEL/'registry.json').read_bytes()); check(reg['sha']==REV and reg['cardData']['license']=='apache-2.0','License/revision')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    m=json.loads((EX/'manifest.json').read_bytes()); cache_path=ROOT/'data/cache/leading_reference/data.pkl'
    check(sha(cache_path)==m['cache_sha256'] and sha(ROOT/'runtime/role_priority/champion_huber_final.pt')==m['checkpoint_sha256'],'Wrong cache/champion')
    with cache_path.open('rb') as f:cache=pickle.load(f)
    obs={p:{k:it[k] for k in ('i_data','i_info_df')} for p,it in cache['data'].items()};del cache
    start=time.monotonic();cpu=time.process_time();train=inputs('train',m,obs);dev=inputs('dev',m,obs);del obs
    check(not set(train.rows.game_id)&set(dev.rows.game_id),'Game overlap');y=truth('train',train,m)
    models={k:frozen_model(k) for k in ARMS}; states={k:state_digest(v) for k,v in models.items()}
    check(states['pretrained']!=states['random'] and models['pretrained'].state_dict().keys()==models['random'].state_dict().keys(),'Unmatched architectures or identical controls')
    print('Validated train/development tracks',len(train.tracks),len(dev.tracks),'parameters',8652672,flush=True)
    def arm(name):
        model=models[name]; timing={};prior,timing['train_inference']=extract(model,train,name,'train');t=time.monotonic()
        fitted=fit(train,prior,y);fp=OUT/(name+'_ridge.json');store(fp,fitted);del fitted,prior;timing['readout_fit']=time.monotonic()-t
        prior,timing['dev_inference']=extract(model,dev,name,'dev');xy=predict(dev,prior,json.loads(fp.read_text()));check(np.isfinite(xy).all() and state_digest(model)==states[name],'Nonfinite forecast or mutated frozen weights')
        pos,vel=(dev.release[dev.row]+prior[:,i]*dev.sign[dev.row,None] for i in (0,1))
        return name,({name:xy,name+'_position_only':pos,name+'_velocity_only':vel},timing)
    with ThreadPoolExecutor(max_workers=2,initializer=torch.set_num_threads,initargs=(4,)) as workers:
        arms=dict(workers.map(arm,ARMS))
    pred={'champion':dev.base};times={}
    for name,(forecasts,timing) in arms.items():pred.update(forecasts);times[name]=timing
    frame=dev.rows[KEY+['week','horizon','player_role']].copy()
    for name,xy in pred.items():frame[[name+'_x',name+'_y']]=xy
    path=OUT/'release_predictions.parquet';check(not path.exists(),'Existing predictions');frame.to_parquet(path,index=False)
    receipt=dict(protocol_sha256=PROTOCOL,sha256=sha(path),weights_sha256=states,readout_sha256={k:sha(OUT/(k+'_ridge.json')) for k in ARMS})
    store(OUT/'forecast_receipt.json',receipt);print('Forecasts sealed; loading raw development keys and labels.',flush=True)
    saved=pd.read_parquet(path);check(saved.equals(frame),'Prediction roundtrip');pred={k:saved[[k+'_x',k+'_y']].to_numpy() for k in pred}
    actual=truth('dev',dev,m); scores,pairs,counts=compare(dev,pred,actual)
    archive=ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet';check(sha(archive)==m['direct_replay']['archived_predictions_sha256'],'Archive hash')
    old=pd.read_parquet(archive).sort_values(KEY,ignore_index=True);check(old[KEY].equals(dev.rows[KEY]) and np.array_equal(old[['x','y']],actual) and np.max(np.abs(old[['pred_x','pred_y']].to_numpy()-dev.base))<2e-4,'Champion archive mismatch')
    check(len(actual)==62758 and len(y)==498849 and abs(scores['all']['champion']-m['direct_replay']['rmse_yards'])<=1e-12,'Wrong full universe/score')
    info=dict(model_revision=REV,model_safetensors_sha256=WEIGHT,license='Apache-2.0',upstream_code_sha256=MODEL_CODE,protocol_sha256=PROTOCOL,
              extractor_manifest_sha256=MANIFEST,cache_sha256=m['cache_sha256'],champion_sha256=m['checkpoint_sha256'],raw_dev_sha256={f'week_{w}':m['raw_sha256'][f'output_2023_w{w:02d}.csv'] for w in (17,18)},
              train_rows=len(y),development_rows=len(actual),training_games=train.rows.game_id.nunique(),development_games=dev.rows.game_id.nunique(),development_plays=len(dev.rows[PLAY].drop_duplicates()),
              training_tracks=len(train.tracks),development_tracks=len(dev.tracks),history_lengths={k:dict(min=int(s.lengths.min()),median=float(np.median(s.lengths)),max=int(s.lengths.max()),shorter_than_32=int((s.lengths<32).sum())) for k,s in [('train',train),('dev',dev)]},
              frozen_parameters=8652672,readout_coefficients=36,random_seed=932,fp32_cpu_threads_per_arm=4,scores=scores,paired=pairs,slice_rows=counts,
              pretrained_transfer=pairs['all']['pretrained_vs_random']['ci95_low_yards']>0,practical_promotion=pairs['all']['pretrained_vs_random']['ci95_low_yards']>0 and pairs['all']['pretrained_vs_champion']['improvement_yards']>=.005,
              reaches_point45=scores['all']['pretrained']<=.45,feature_and_fit_seconds=times,total_wall_seconds=time.monotonic()-start,process_cpu_seconds=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              end_to_end_cost_excludes='champion proposal extraction (existing frozen evidence)',forecast_receipt=receipt,script_sha256=sha(Path(__file__)),game_sums_sha256=sha(HERE/'games.csv'))
    store(HERE/'result.json',info);print(json.dumps({'all':scores['all'],'paired':pairs['all']}),flush=True)


if __name__=='__main__':run()
