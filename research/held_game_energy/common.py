"""Fold ownership, frozen producer identity and raw game-bounded tables."""
from datetime import datetime,timezone
import io
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];RUN=ROOT/'runtime/held_game_energy'
PRODUCER='fb16361988e0af7ea97ee9762605780b62ce3df5';BASE=ROOT/'runtime/crossfit_full_cpu'/PRODUCER
CROSS=ROOT/'research/crossfit_champion';FROZEN='29d5c9e9dad1a0f1379353f1573f0dd7374d49c90bea428f39c9438a0a19fa12'
sys.path[:0]=[str(CROSS),str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT)]
import folds
from research.joint_energy_decoder.scene import SceneHead,objective,sha,require
from research.phase_decoder.model import champion_features
from research.origin_innovation.extract import SourceEncoder,Play
from nfl_champion import ChampionModel
from nfl_training_state import load_training_state
from nfl_reference_predict import SOURCE,HISTORY_COLUMNS
import fit_leading_normalization as norm

KEY=folds.KEYS;ARMS=('mean_mse','player_energy');NAMES=('native',*ARMS)
ASSIGN='f6aa0af6f61392ab54947e4b3f1f1dc22cafd9afdbae821743553fece7caf42d'
NORMAL={1:'2675eaed90fe254adab2af84ab5a2a7493a4fdcb556b69223d318860f25c713d',2:'c1504c2d0880f95aadf3c9137f406f3f5e816fac1a6693efeb2259cdedcc1fb1',3:'e46efe7fa8acdc34c92e05d8b9e8027cfe085c9df3830586bd44ddc791368afe'}
PINS={'research/crossfit_champion/folds.py':'b9a5496aea36943e16371d5a812671968e69ad1dbb52dbe464a4db5e8109e4fa',
      'research/phase_decoder/model.py':'17f6ecfda7677a2f979d23a07dbe7471665629702eaea005ccd80e3575be9354',
      'research/joint_energy_decoder/scene.py':'b63bd965f8decb47d51ca36cf11a30b32dfccbf05152d00964c9dac8b2b83626',
      'src/nfl_primary_path_scores.py':'6f6ab46094c9b805d71ac1cc51234bd336224ccca5abd46bc909f485ac92cea4',
      'research/origin_innovation/extract.py':'0e7640bdcfcd5df5d8d9b446db8ed85db044a3ee93b7668b58beae74ae2c5f6f',
      'research/episodic_release_adapter/predict.py':'b7b0a5c7d6509f59ee640a353a7dcfaae6890c15f2ee0727ebac2b3e040840d5',
      'scripts/fit_leading_normalization.py':'228f3bb50940bb0a6f74829922a5ef7e6e8e5098451558ee0ab05b608f1f2cf9'}


def read(p):return json.loads(p.read_bytes())


def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False,mode='w') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno());tmp=f.name
    os.replace(tmp,p)


def utc():return datetime.now(timezone.utc).isoformat()


def configure():
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='' and len(os.sched_getaffinity(0))<=4,'Require local CPU and four-core affinity')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    require(sha(HERE/'protocol.md')==FROZEN and all(sha(ROOT/k)==v for k,v in PINS.items()),'Frozen protocol or algorithm changed')


def memberships(num,smoke=False):
    plan=read(CROSS/'game_folds.json');require(folds.hash_json(plan)==ASSIGN,'Wrong fold assignment');manifest,train=folds.inputs();f=plan['folds'][num-1]
    fit=train[train.game_id.astype(int).isin(f['training_games'])].reset_index(drop=True)
    held=train[train.game_id.astype(int).isin(f['held_out_games'])].reset_index(drop=True)
    require(fit.game_id.nunique()==160 and held.game_id.nunique()==80 and len(fit)+len(held)==12544 and set(fit.game_id).isdisjoint(held.game_id),'Invalid fold membership')
    directory=BASE/f'fold_{num}'
    if smoke:
        require(num==1,'Smoke uses fold 1');directory=CROSS/'runs/smoke';held=held[held.game_id.astype(int).eq(f['held_out_games'][0])].reset_index(drop=True)
        fit=fit.iloc[sorted(range(len(fit)),key=lambda i:folds.hash_json([0,fit.game_play_id.iat[i]]))[:128]].reset_index(drop=True)
    id_=read(directory/'identity.json');contract=norm.load_contract(directory/'normalization.json',folds.CACHE_HASH);expected='bfd99a29fd68d68ea987113673408bea0cc23450073b809f05b3a52ebb433619' if smoke else NORMAL[num]
    require(contract['contract_sha256']==expected==id_['normalization_sha256'] and contract['assignment_sha256']==ASSIGN,'Normalization provenance mismatch')
    require(id_['assignment_sha256']==ASSIGN and id_['cache_sha256']==folds.CACHE_HASH and id_['fold']==num and id_['device']=='cpu' and id_['recipe']['smoke'] is smoke and id_['recipe']['model']=='champion' and id_['recipe']['loss']=='temporal_huber' and id_['recipe']['selection']=='fixed_final_ema','Wrong teacher identity')
    for label,roster,contractlabel in [('training',fit,'training'),('held_out',held,'validation')]:
        ph=folds.hash_json(folds.play_keys(roster));require(id_[label+'_keys_sha256']==contract['split'][contractlabel+'_keys_sha256']==ph and id_[label+'_games']==sorted(set(map(int,roster.game_id))) and id_[label+'_plays']==len(roster),'Teacher or normalization membership mismatch')
    if not smoke:
        require(contract==read(CROSS/'normalization'/f'fold_{num}.json'),'Wrong complement-only sidecar')
        for name,h in id_['source_sha256'].items():require(sha(BASE/'source'/name)==h,'Pinned producer checkout differs: '+name)
    return manifest,plan,fit,held,directory,id_,contract


def verified_merge():
    status=read(BASE/'status.json');p=BASE/'merged';require(status['stage']=='complete' and Path(status['receipt']).resolve()==(p/'receipt.json').resolve(),'Verified full merge has not been published')
    merge=read(p/'receipt.json');require(merge['teacher_sha256']==status['teacher_sha256']==sha(p/'teacher.parquet') and (merge['games'],merge['rows'],merge['assignment_sha256'])==(240,498849,ASSIGN),'Unverified merge payload')
    return merge


def teacher(num,smoke):
    info=memberships(num,smoke);manifest,plan,fit,held,directory,id_,contract=info;rec=read(directory/'receipt.json');pointer=directory/'training_state/latest.json';ptr=read(pointer);epoch=2 if smoke else 120;steps=len(fit)//64
    if not smoke:require(rec==next(x for x in verified_merge()['fold_receipts'] if x['fold']==num),'Producer fold receipt mismatch')
    require(rec['smoke'] is smoke and rec['fold']==num and rec['identity_sha256']==folds.hash_json(id_) and rec['assignment_sha256']==ASSIGN and rec['normalization_sha256']==contract['contract_sha256'] and rec['model_kind']=='ema' and rec['raw_verified'] is True and rec['held_out_plays']==len(held) and rec['training_plays']==len(fit),'Unexpected teacher receipt')
    for k in ('src/nfl_champion.py','src/nfl_reference_predict.py','src/nfl_training_state.py','scripts/fit_leading_normalization.py'):require(sha(ROOT/k)==id_['source_sha256'][k],'Current teacher inference dependency differs: '+k)
    require(ptr['completed_pass']==rec['final_pass']==epoch and ptr['file']==f'pass_{epoch:06d}.pt' and ptr['sha256']==rec['state_sha256'] and rec['optimizer_updates']==epoch*steps and sha(directory/'predictions.parquet')==rec['predictions_sha256'],'Wrong final checkpoint or forecast')
    state=load_training_state(pointer,id_);ema=state['ema'];require(ema['updates']==rec['ema_updates']==(epoch-id_['recipe']['ema_start'])*steps and ema['decay']==.9995 and state['selection'] is None,'Wrong EMA update count')
    model=ChampionModel().cpu().eval().requires_grad_(False);model.load_state_dict(ema['state'],strict=True);del state,ema
    return info,model,rec


def weekly(kind,w,group,manifest):
    require(1<=w<=16 and set(group.week)=={w},'Only retained training weeks are supported')
    path=folds.RAW/f'{kind}_2023_w{w:02d}.csv';entry=next(r for r in manifest['dataset_files'] if r['path']==str(path.relative_to(ROOT)))
    # Select by the two leading ASCII key fields before parsing any remaining column.
    allowed={f'{int(g)},{int(p)}'.encode() for g,p in group[KEY[:2]].itertuples(index=False,name=None)}
    import hashlib
    h=hashlib.sha256();buf=io.BytesIO()
    with path.open('rb') as f:
        header=f.readline();require(header.startswith(b'game_id,play_id,'),'Unexpected raw key layout');h.update(header);buf.write(header)
        for line in f:
            h.update(line);end=line.find(b',',line.find(b',')+1)
            if line[:end] in allowed:buf.write(line)
    require(h.hexdigest()==entry['sha256'],'Raw weekly checksum mismatch');buf.seek(0)
    cols=HISTORY_COLUMNS if kind=='input' else KEY+['x','y'];frame=pd.read_csv(buf,usecols=cols)
    require(not frame.duplicated(KEY).any() and len(frame[KEY[:2]].drop_duplicates())==len(allowed),'Raw play/row coverage mismatch')
    return frame


def labels(roster,manifest):
    return pd.concat([weekly('output',w,r,manifest).assign(week=w) for w,r in roster.groupby('week')],ignore_index=True).sort_values(KEY,ignore_index=True)


def raw_plays(roster,manifest):
    for w,group in roster.groupby('week'):
        raw=weekly('input',w,group,manifest);raw['_id']=raw.nfl_id.astype(str)
        raw=raw.sort_values(KEY[:2]+['player_to_predict','_id','frame_id'],ascending=[True,True,False,True,True]);groups=raw.groupby(KEY[:2],sort=False).indices
        for row in group.itertuples(index=False):
            g,p=int(row.game_id),int(row.play_id);a=raw.iloc[groups[g,p]];info=a.drop_duplicates('nfl_id');n=len(info);h=int(info.num_frames_output.iat[0]);who=info.nfl_id.to_numpy();req=info.player_to_predict.to_numpy();count=int(req.sum());role=info.player_role.to_numpy();direction=info.play_direction.iat[0]
            clock=a.frame_id.to_numpy().reshape(n,-1);t=clock.shape[1]
            require(n<=22 and t>=2 and count>0 and np.all(clock==clock[0]) and np.all(np.diff(clock[0])==1) and np.array_equal(a.nfl_id,np.repeat(who,t)) and np.array_equal(req,np.arange(n)<count),'Invalid tracking clock or slot order')
            require(direction in ('left','right') and a.play_direction.eq(direction).all() and a.num_frames_output.eq(h).all() and 1<=h<=48 and np.array_equal(a.player_role,np.repeat(role,t)) and np.array_equal(a.player_to_predict,np.repeat(req,t)) and sum(role=='Passer')==sum(role=='Targeted Receiver')==1,'Invalid role/horizon metadata')
            m=a[['x','y','s','a','dir','o']].to_numpy(dtype=float).reshape(n,t,6);prefix=m[:count,-1:,:2].copy();ball=a[['ball_land_x','ball_land_y']].to_numpy(float)
            require(np.isfinite(m).all() and np.isfinite(ball).all() and np.all(ball==ball[0]),'Invalid observed tracking values')
            landing=ball[0];m[...,4:]=(90.-m[...,4:])%360.
            if direction=='left':m[...,:2]=np.array([120.,53.3])-m[...,:2];m[...,4:]=(m[...,4:]+180.)%360.;landing=np.array([120.,53.3])-landing
            yield Play(g,p,int(w),h,direction,m.astype('float32'),landing.astype('float32'),info[['nfl_id','player_role','player_to_predict']].reset_index(drop=True),who[:count],role[:count],prefix)


@torch.inference_mode()
def chunks(roster,manifest,model,contract):
    encoder=SourceEncoder(contract);queue=[]
    def extract(ps):
        n=torch.tensor([len(p.ids) for p in ps]);h=torch.tensor([p.horizon for p in ps]);batch=encoder.inputs(ps);batch['requested_player_mask']=torch.arange(22)<n[:,None];batch['forecast_horizon']=h
        feats,mean,length=champion_features(model,batch);require(torch.equal(length,torch.repeat_interleave(h,n)),'Feature/clock alignment differs');pos=0;out=[]
        for p in ps:
            end=pos+len(p.ids);disp=mean[pos:end,:p.horizon].numpy().astype(float)*encoder.std+encoder.mean;sign=1 if p.direction=='right' else -1
            native=p.prefix_xy[:,-1:]+sign*disp;out.append((p,feats[pos:end].numpy(),native,sign));pos=end
        return out
    for p in raw_plays(roster,manifest):
        queue.append(p)
        if len(queue)==64:yield from extract(queue);queue=[]
    if queue:yield from extract(queue)
