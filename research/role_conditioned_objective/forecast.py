"""Outcome-denied CPU inference from fresh release observations and final EMA checkpoints."""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from pilot import ARMS, CK, HERE, KEY, OUT, PARENT, PLAY, PROTOCOL, ROOT, ChampionModel, check, cpu, save, sha, source, verify
sys.path.insert(0,str(ROOT/'research/episodic_release_adapter'))
from predict import seal
import extract as origins
from nfl_reference_predict import HISTORY_COLUMNS, ReferencePredictor


@torch.inference_mode()
def main():
    cpu(); out=OUT/'release';out.mkdir(exist_ok=False)
    split=ROOT/'data/cache/leading_reference/split.json'; paths=[origins.RAW/f'input_2023_w{w}.csv' for w in (17,18)]
    allowed=[split,CK,origins.norm.SOURCE,HERE/'protocol.md',HERE/'pilot.py',Path(__file__),OUT/'fit.json',*paths,*[OUT/(a+'.pt') for a in ARMS]]
    system=[Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]
    abi=seal([*allowed,*system,out]); denied=[]
    for p in [origins.RAW/'output_2023_w17.csv',origins.RAW/'output_2023_w18.csv',origins.CACHE/'data.pkl',origins.REPLAY,origins.OUTPUT/'dev_labels.parquet']:
        try:
            with p.open('rb') as stream:stream.read(1)
        except PermissionError:denied.append(str(p.relative_to(ROOT)))
        else:raise RuntimeError('Outcome file accessible: '+str(p))
    ck=source();fit=json.loads((OUT/'fit.json').read_text());check(sha(HERE/'pilot.py')==fit['fit_code_sha256'] and fit['protocol_sha256']==PROTOCOL,'Fit code/protocol mismatch')
    models={};native=ck['state_dict']
    for arm in (*ARMS,'native'):
        state=dict(native)
        if arm!='native':
            patch=torch.load(verify(OUT/(arm+'.pt'),fit['fits'][arm]['final_ema_sha256']),weights_only=True,map_location='cpu');check(patch['parent']==PARENT and patch['protocol']==PROTOCOL and patch['arm']==arm and patch['updates']==588,'Wrong saved arm')
            check(all(k.startswith(('pred_sequence_layer.','head.model.','head.head_mu.','head.head_var.')) for k in patch['state']),'Modified frozen model')
            state.update(patch['state'])
        model=ChampionModel().eval().requires_grad_(False);model.load_state_dict(state,strict=True);models[arm]=model
    cfg=ck['conditions'];encoder=origins.SourceEncoder(cfg['normalization']);hashes={d['path']:d['sha256'] for d in cfg['cache_manifest']['dataset_files']}
    roster=pd.DataFrame(json.loads(verify(split,'c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a').read_text())['validation']);check(len(roster)==1559 and set(roster.week)=={17,18},'Wrong dev cohort')
    frames=[];start=time.monotonic()
    for w,group in roster.groupby('week'):
        path=origins.RAW/f'input_2023_w{w}.csv';verify(path,hashes[str(path.relative_to(ROOT))]);raw=pd.read_csv(path,usecols=HISTORY_COLUMNS).merge(group[PLAY].astype('int64'),on=PLAY,validate='many_to_one');_,built=ReferencePredictor._build_data(SimpleNamespace(reference=encoder.reference),raw)
        plays=origins.make_plays(raw,group,{k:origins.observation_fields(item) for k,item in built.items()},w)
        for index in range(0,len(plays),64):
            chunk=plays[index:index+64];inputs=encoder.inputs(chunk);check(set(inputs)=={'dynamic','static','player_mask'},'Non-observation input')
            outputs={arm:model(inputs)['mean'].double().numpy() for arm,model in models.items()}
            for j,play in enumerate(chunk):
                n,h=len(play.ids),play.horizon; sign=1. if play.direction=='right' else -1.
                row=dict(game_id=play.game,play_id=play.play,nfl_id=np.repeat(play.ids,h),frame_id=np.tile(np.arange(1,h+1),n),week=w,player_role=np.repeat(play.roles,h),play_direction=play.direction)
                for a,v in outputs.items():
                    xy=play.prefix_xy[:,-1:,:]+sign*(v[j,:n,:h]*encoder.std+encoder.mean);row[a+'_x'],row[a+'_y']=xy.reshape(-1,2).T
                frames.append(pd.DataFrame(row))
        print('Sealed inference progress: week',w,'plays',len(plays),'seconds',round(time.monotonic()-start,1),flush=True)
    f=pd.concat(frames).sort_values(KEY,ignore_index=True);check(len(f)==62758 and not f.duplicated(KEY).any() and np.isfinite(f[[a+'_'+c for a in models for c in 'xy']]).all().all(),'Missing or nonfinite forecasts')
    dest=out/'predictions.parquet';f.to_parquet(dest,index=False);dest.chmod(0o444)
    save(out/'sealed.json',dict(protocol_sha256=PROTOCOL,fit_sha256=sha(OUT/'fit.json'),predictions_sha256=sha(dest),rows=len(f),models=list(models),source_sha256=sha(Path(__file__)),landlock_abi=abi,denied_paths=denied,seconds=time.monotonic()-start))

if __name__=='__main__':main()
