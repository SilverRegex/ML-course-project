"""Seal ordinary release-time forecasts in a process denied development outcomes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from fit import ARMS, CK, HERE, PROTOCOL, ROOT, RUNTIME, SOURCE, SPLIT, ChampionModel, cpu, require, sha, verified, write_json
sys.path.insert(0, str(ROOT/'research/episodic_release_adapter'))
from predict import seal
sys.path.insert(0, str(ROOT/'research/defender_control_variate'))
from score import predict as release_predictions
import extract as origins
from nfl_reference_predict import HISTORY_COLUMNS, ReferencePredictor


def forecast(fit_dir, output):
    cpu();output.mkdir(parents=True,exist_ok=False)
    roster_file=ROOT/'data/cache/leading_reference/split.json'
    inputs=[origins.RAW/f'input_2023_w{w}.csv' for w in (17,18)]
    allowed=[roster_file,SOURCE,origins.norm.SOURCE,HERE/'protocol.md',HERE/'fit.py',Path(__file__),fit_dir/'fit.json',*inputs,*[fit_dir/(a+'.pt') for a in ARMS]]
    system=[Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]
    abi=seal([*allowed,*system,output]);blocked=[]
    for p in [origins.RAW/'output_2023_w17.csv',origins.RAW/'output_2023_w18.csv',origins.CACHE/'data.pkl',origins.REPLAY,origins.OUTPUT/'dev_labels.parquet']:
        try:
            if p.suffix=='.parquet':pq.ParquetFile(p)
            else:
                with p.open('rb') as f:f.read(1)
        except PermissionError:blocked.append(str(p.relative_to(ROOT)))
        else:raise RuntimeError('Scoring outcome accessible: '+str(p))
    start=time.monotonic();fit=json.loads((fit_dir/'fit.json').read_bytes());verified(HERE/'protocol.md',PROTOCOL);verified(HERE/'fit.py',fit['fit_code_sha256'])
    require(fit['protocol_sha256']==PROTOCOL and fit['source_sha256']==CK,'Wrong fitted pair')
    base=torch.load(verified(SOURCE,CK),weights_only=True,map_location='cpu');contract=base['conditions']['normalization']
    models={}
    for a in ARMS:
        ck=torch.load(verified(fit_dir/(a+'.pt'),fit['fits'][a]['checkpoint_sha256']),weights_only=True,map_location='cpu')
        require(ck['arm']==a and ck['updates']==588 and ck['protocol_sha256']==PROTOCOL and ck['normalization']==contract,'Invalid final state')
        models[a]=ChampionModel().eval().requires_grad_(False);models[a].load_state_dict(ck['state_dict'],strict=True)
    models['native']=ChampionModel().eval().requires_grad_(False);models['native'].load_state_dict(base['state_dict'],strict=True)
    hashes={r['path']:r['sha256'] for r in base['conditions']['cache_manifest']['dataset_files']}
    encoder=origins.SourceEncoder(contract);roster=pd.DataFrame(json.loads(verified(roster_file,SPLIT).read_bytes())['validation'])
    require(len(roster)==1559 and set(roster.week)=={17,18} and roster.game_id.nunique()==32,'Wrong development roster')
    parts=[];raw_hashes={};times=[]
    for week,group in roster.groupby('week'):
        path=origins.RAW/f'input_2023_w{week:02d}.csv';raw_hashes[path.name]=sha(path);require(raw_hashes[path.name]==hashes[str(path.relative_to(ROOT))],'Raw input checksum')
        raw=pd.read_csv(path,usecols=HISTORY_COLUMNS).merge(group[origins.KEYS[:2]].astype('int64'),on=origins.KEYS[:2],validate='many_to_one')
        _,built=ReferencePredictor._build_data(SimpleNamespace(reference=encoder.reference),raw)
        plays=origins.make_plays(raw,group,{k:origins.observation_fields(v) for k,v in built.items()},week)
        tick=time.monotonic();parts.append(release_predictions(models,encoder,plays));times.append(time.monotonic()-tick)
        print(f'Week {week}, {len(plays)} releases, {len(parts[-1])} requested frames',flush=True)
    f=pd.concat(parts).sort_values(origins.KEYS,ignore_index=True);require(len(f)==62758 and not f.duplicated(origins.KEYS).any() and np.isfinite(f[[a+'_'+v for a in models for v in 'xy']]).all().all(),'Invalid forecasts')
    dest=output/'forecasts.parquet';f.to_parquet(dest,index=False);dest.chmod(0o444)
    summary=dict(protocol_sha256=PROTOCOL,fit_sha256=sha(fit_dir/'fit.json'),forecasts_sha256=sha(dest),raw_input_sha256=raw_hashes,
                 blocked_reads=blocked,landlock_abi=abi,allowed_project_files=[str(p.relative_to(ROOT)) for p in allowed],rows=len(f),
                 source_sha256=sha(Path(__file__)),model_replay_seconds=sum(times),wall_seconds=time.monotonic()-start)
    write_json(output/'sealed.json',summary);print('Sealed',summary['forecasts_sha256'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--output',type=Path,default=RUNTIME/'release');args=p.parse_args();forecast(args.fit,args.output)
