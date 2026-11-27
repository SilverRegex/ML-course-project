"""Release-only inference with a filesystem allowlist; save scene atoms before scoring."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from scene import ARMS,HERE,PARENT,PROTOCOL,ROOT,RUNTIME,SceneHead,configure,require,sha,write_json
sys.path[:0]=[str(ROOT/'research'/k) for k in ('phase_decoder','episodic_release_adapter','origin_innovation')]
from model import champion_features
from predict import seal
import extract as origins
from nfl_reference_predict import HISTORY_COLUMNS,ReferencePredictor


@torch.inference_mode()
def forecast(fit,output):
    configure();output.mkdir(parents=True,exist_ok=False)
    dev=ROOT/'data/cache/leading_reference/split.json';inputs=[origins.RAW/f'input_2023_w{w}.csv' for w in (17,18)]
    paths=[origins.CHECKPOINT,origins.norm.SOURCE,dev,fit/'fit.json',HERE/'protocol.md',HERE/'scene.py',HERE/'fit.py',Path(__file__),
           *inputs,*[fit/(a+'.pt') for a in ARMS]]
    libs=[Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]
    abi=seal([*paths,output,*libs]);blocked=[]
    for p in [origins.RAW/'output_2023_w17.csv',origins.RAW/'output_2023_w18.csv',origins.CACHE/'data.pkl',origins.REPLAY,origins.OUTPUT/'dev_labels.parquet']:
        try:
            if p.suffix=='.parquet':pq.ParquetFile(p)
            else:
                with p.open('rb') as stream:stream.read(1)
        except PermissionError:blocked.append(str(p.relative_to(ROOT)))
        else:raise ValueError('Unexpected access to scoring data: '+str(p))
    started=time.monotonic();record=json.loads((fit/'fit.json').read_bytes());require(record['protocol_sha256']==PROTOCOL and all(sha(HERE/n)==v for n,v in record['code_sha256'].items()),'Fit identity changed')
    ck=origins.load_checkpoint(origins.CHECKPOINT);require(origins.CHECKPOINT_SHA==PARENT,'Wrong champion')
    encoder=origins.SourceEncoder(ck['conditions']['normalization']);base=origins.ChampionModel().eval().requires_grad_(False);base.load_state_dict(ck['state_dict'],strict=True)
    heads={}
    for arm in ARMS:
        path=fit/(arm+'.pt');require(sha(path)==record['fits'][arm]['checkpoint_sha256'],'Wrong head state')
        payload=torch.load(path,map_location='cpu',weights_only=True);require(payload['arm']==arm and payload['protocol_sha256']==PROTOCOL,'Wrong arm')
        heads[arm]=SceneHead().eval().requires_grad_(False);heads[arm].load_state_dict(payload['state_dict'],strict=True)
    roster=pd.DataFrame(json.loads(dev.read_bytes())['validation']);require(len(roster)==1559 and roster.game_id.nunique()==32 and set(roster.week)=={17,18},'Wrong release roster')
    frames=[];probs=[];atoms={arm:[] for arm in ARMS};times={arm:0. for arm in ARMS};checksum={}
    files={r['path']:r['sha256'] for r in ck['conditions']['cache_manifest']['dataset_files']}
    for week,group in roster.groupby('week'):
        path=origins.RAW/f'input_2023_w{week:02d}.csv';checksum[path.name]=sha(path);require(checksum[path.name]==files[str(path.relative_to(ROOT))],'Wrong raw input')
        raw=pd.read_csv(path,usecols=HISTORY_COLUMNS).merge(group[origins.KEYS[:2]].astype('int64'),on=origins.KEYS[:2],validate='many_to_one')
        _,built=ReferencePredictor._build_data(SimpleNamespace(reference=encoder.reference),raw)
        plays=origins.make_plays(raw,group,{k:origins.observation_fields(v) for k,v in built.items()},week)
        for i in range(0,len(plays),64):
            chunk=plays[i:i+64];b=encoder.inputs(chunk);n=torch.tensor([len(p.ids) for p in chunk]);h=torch.tensor([p.horizon for p in chunk]);b['requested_player_mask']=torch.arange(22)<n[:,None];b['forecast_horizon']=h
            features,mean,length=champion_features(base,b);nmax=int(n.max());sel=torch.arange(nmax)<n[:,None];x=torch.zeros(len(chunk),nmax,269);x[sel]=features
            lengths=torch.zeros(len(chunk),nmax,dtype=torch.long);lengths[sel]=length;direct=torch.zeros(len(chunk),nmax,48,2);direct[sel]=mean
            offsets={};probabilities={}
            for arm,head in heads.items():
                tick=time.monotonic();out,logits,_=head(x,lengths);offsets[arm]=out.numpy();probabilities[arm]=logits.double().softmax(-1).numpy();times[arm]+=time.monotonic()-tick
            for j,p in enumerate(chunk):
                n_p,h_p=len(p.ids),p.horizon;sign=-1 if p.direction=='left' else 1
                native=p.prefix_xy[:,-1:, :]+sign*(direct[j,:n_p,:h_p].numpy().astype(float)*encoder.std+encoder.mean)
                xy=native.reshape(-1,2);row=dict(game_id=p.game,play_id=p.play,nfl_id=np.repeat(p.ids,h_p),frame_id=np.tile(np.arange(1,h_p+1),n_p),
                      player_role=np.repeat(p.roles,h_p),play_direction=p.direction,week=p.week,native_x=xy[:,0],native_y=xy[:,1]);pr=dict(game_id=p.game,play_id=p.play)
                for arm in ARMS:
                    pts=sign*offsets[arm][j,:,:n_p,:h_p].reshape(4,-1,2).transpose(1,0,2);weights=probabilities[arm][j];atoms[arm].append(pts)
                    point=xy+np.einsum('k,rkd->rd',weights,pts);row[arm+'_x'],row[arm+'_y']=point.T
                    for k in range(4):pr[f'{arm}_{k}']=weights[k]
                frames.append(pd.DataFrame(row));probs.append(pr)
        print(f'Week {week}: {len(plays)} release-only scenes',flush=True)
    unsorted=pd.concat(frames,ignore_index=True);f=unsorted.sort_values(origins.KEYS);order=f.index.to_numpy();f=f.reset_index(drop=True)
    require(len(f)==62758 and not f.duplicated(origins.KEYS).any(),'Incomplete release request keys')
    f.to_parquet(output/'forecasts.parquet',index=False);pd.DataFrame(probs).sort_values(origins.KEYS[:2]).to_parquet(output/'probabilities.parquet',index=False)
    np.savez(output/'offsets.npz',**{arm:np.concatenate(parts)[order] for arm,parts in atoms.items()})
    hashes={}
    for name in ('forecasts.parquet','probabilities.parquet','offsets.npz'):
        path=output/name;path.chmod(0o444);hashes[name]=sha(path)
    write_json(output/'seal.json',dict(protocol_sha256=PROTOCOL,fit_sha256=sha(fit/'fit.json'),hashes=hashes,raw_inputs_sha256=checksum,blocked_reads=blocked,
               landlock_abi=abi,rows=len(f),plays=len(probs),head_forward_seconds=times,wall_seconds=time.monotonic()-started,script_sha256=sha(Path(__file__))))
    print('Sealed forecasts',hashes['forecasts.parquet'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--output',type=Path,default=RUNTIME/'release');a=p.parse_args();forecast(a.fit,a.output)
