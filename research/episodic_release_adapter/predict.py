"""Sealed CPU prediction process. Read only raw input weeks, roster and frozen weights."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from episodes import ARMS,HERE,KEYS,PROTOCOL,ROOT,RUNTIME,ReleaseAdapter,assemble,require,sha,write_json
sys.path.insert(0,str(ROOT/'research/origin_innovation'))
import extract as origins
from nfl_reference_predict import HISTORY_COLUMNS, ReferencePredictor


def seal(allowed):
    """Linux Landlock ABI 1, process-local read allowlist covering Python and native file opens."""
    require(platform.system()=='Linux' and platform.machine()=='x86_64','Landlock on x86-64 Linux required for the sealed replay')
    libc=ctypes.CDLL(None,use_errno=True);read_file=1<<2
    def checked(result):
        if result<0: raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        return result
    abi=checked(libc.syscall(444,0,0,1))
    rules=checked(libc.syscall(444,ctypes.byref(ctypes.c_uint64(read_file)),8,0))
    class PathRule(ctypes.Structure):
        _pack_=1
        _fields_=[('access',ctypes.c_uint64),('fd',ctypes.c_int32)]
    for path in allowed:
        fd=os.open(path,os.O_PATH|os.O_CLOEXEC)
        try: checked(libc.syscall(445,rules,1,ctypes.byref(PathRule(read_file,fd)),0))
        finally: os.close(fd)
    checked(libc.prctl(38,1,0,0,0));checked(libc.syscall(446,rules,0));os.close(rules)
    return abi


def raw_origins(ck,roster):
    start=time.monotonic();encoder=origins.SourceEncoder(ck['conditions']['normalization'])
    model=origins.ChampionModel().eval().requires_grad_(False);model.load_state_dict(ck['state_dict'],strict=True)
    hashes={r['path']:r['sha256'] for r in ck['conditions']['cache_manifest']['dataset_files']};frames=[];used={}
    for w,group in roster.groupby('week'):
        path=origins.RAW/f'input_2023_w{w:02d}.csv';used[path.name]=sha(path)
        require(used[path.name]==hashes[str(path.relative_to(ROOT))],'Raw history hash mismatch')
        raw=pd.read_csv(path,usecols=HISTORY_COLUMNS).merge(group[KEYS[:2]].astype('int64'),on=KEYS[:2],validate='many_to_one')
        # The serving builder constructs stationary dummy futures from observed positions.
        _,safe=ReferencePredictor._build_data(SimpleNamespace(reference=encoder.reference),raw)
        observations={k:origins.observation_fields(v) for k,v in safe.items()};del safe
        plays=origins.make_plays(raw,group,observations,w)
        for ix in range(0,len(plays),64):
            frames.extend(origins.forecast_batch(model,plays[ix:ix+64],encoder))
        print(f'Rebuilt both origins and observed suffix errors for week {w}, {len(plays)} plays, elapsed {time.monotonic()-start:.1f}s',flush=True)
    return pd.concat(frames,ignore_index=True),used


@torch.inference_mode()
def run_adapter(ep,model,observed,order,group_size):
    rows_out=np.empty((len(ep.frame),2),np.float32);states=np.empty((len(order),4),np.float32)
    for i in range(0,len(order),group_size):
        ids=order[i:i+group_size];rows,b=ep.batch(ids);c,z=model(*b,observed)
        rows_out[rows]=c.numpy();states[ids]=z.numpy()
    return rows_out,states


def predict(fit_dir,output):
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU only');output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    split=ROOT/'data/cache/leading_reference/split.json';ck_files=[fit_dir/(a+'.pt') for a in ARMS]
    project_files=[HERE/'protocol.md',HERE/'fit.py',HERE/'episodes.py',Path(__file__),Path(origins.__file__),origins.norm.SOURCE,
                   origins.CHECKPOINT,split,fit_dir/'fit.json',*ck_files,*[origins.RAW/f'input_2023_w{w}.csv' for w in (17,18)]]
    # Dependencies may lazily load numerical kernels. Only these system trees and exact project inputs are readable.
    libraries=[Path(sys.base_prefix),ROOT/'.venv-neural',Path('/usr/lib'),Path('/usr/share/zoneinfo'),Path('/sys/devices/system/cpu'),Path('/proc/cpuinfo')]
    abi=seal([*project_files,output,*libraries]);blocked=[]
    for path in (origins.RAW/'output_2023_w17.csv',origins.RAW/'output_2023_w18.csv',origins.CACHE/'data.pkl',origins.REPLAY,
                 origins.OUTPUT/'dev_labels.parquet',origins.OUTPUT/'dev_features.parquet'):
        try:
            if path.suffix=='.parquet': pq.ParquetFile(path)
            else:
                with path.open('rb') as f: f.read(1)
        except PermissionError: blocked.append(str(path.relative_to(ROOT)))
        else: raise ValueError('Label boundary failed: '+str(path))
    start=time.monotonic();require(sha(HERE/'protocol.md')==PROTOCOL,'Protocol changed')
    fit=json.loads((fit_dir/'fit.json').read_bytes());require(fit['protocol_sha256']==PROTOCOL and all(sha(HERE/n)==v for n,v in fit['code_sha256'].items()),'Fit provenance changed')
    require(sha(split)=='c0c979e0572556c80ade0f72bff93551b122d3b1900e326a132ab0989d6ea48a','Roster mismatch')
    roster=pd.DataFrame(json.loads(split.read_bytes())['validation']);require(len(roster)==1559 and set(roster.week)=={17,18},'Wrong development roster')
    raw,raw_hash=raw_origins(origins.load_checkpoint(origins.CHECKPOINT),roster)
    ep=assemble(raw);require(len(ep.frame)==62758 and len(ep.eligible)==1559 and ep.eligible.all(),'Unexpected development coverage')
    ep.frame.to_parquet(output/'observations.parquet',index=False)
    frame=ep.frame[KEYS+['week','player_role','play_direction','pred_x','pred_y']].rename(columns={'pred_x':'champion_x','pred_y':'champion_y'}).copy()
    order=np.arange(len(ep.eligible));base=frame[['champion_x','champion_y']].to_numpy();receipts={}
    for arm in ARMS:
        path=fit_dir/(arm+'.pt');require(sha(path)==fit['fits'][arm]['checkpoint_sha256'],'Adapter checkpoint mismatch')
        ck=torch.load(path,map_location='cpu',weights_only=True);model=ReleaseAdapter(torch.zeros(2,4,2)).eval().requires_grad_(False)
        model.load_state_dict(ck['state_dict'],strict=True);observed=arm=='observed_support';before=[v.clone() for v in model.state_dict().values()]
        tick=time.monotonic();corr,z=run_adapter(ep,model,observed,order,96);elapsed=time.monotonic()-tick
        shuffled,_=run_adapter(ep,model,observed,np.random.default_rng(713).permutation(len(order)),83)
        solo,_=run_adapter(ep,model,observed,order,1)
        perm_delta=float(np.max(np.abs(shuffled-corr)));solo_delta=float(np.max(np.abs(solo-corr)))
        require(max(perm_delta,solo_delta)<3e-6,'Forecast depends on another episode or its order')
        frame[[arm+'_x',arm+'_y']]=base+corr*ep.signs
        if observed:
            substituted,_=run_adapter(ep,model,False,order,96)
            frame[['same_weights_mean_x','same_weights_mean_y']]=base+substituted*ep.signs
        _,batch=ep.batch(order[:8]);x,e,mask,q,groups=batch
        with torch.inference_mode():
            missing,z0=model(x,e,torch.zeros_like(mask),q,groups,observed)
            require(not missing.count_nonzero() and not z0.count_nonzero(),'No-support fallback differs from champion')
        require(all(torch.equal(v,b) for v,b in zip(model.state_dict().values(),before,strict=True)),'Inference mutated parameters or buffers')
        receipts[arm]=dict(seconds=elapsed,max_shuffled_difference_yards=perm_delta,max_solo_difference_yards=solo_delta,
                rms_state=float(np.sqrt(np.mean(z**2))),rms_correction_yards=float(np.sqrt(np.mean(corr**2))),no_support_fallback_exact=True)
    dest=output/'forecasts.parquet';frame.to_parquet(dest,index=False)
    report=dict(protocol_sha256=PROTOCOL,landlock_abi=abi,forbidden_reads_probed=blocked,project_inputs=[str(p.relative_to(ROOT)) for p in project_files],
                raw_inputs_sha256=raw_hash,observations_sha256=sha(output/'observations.parquet'),forecasts_sha256=sha(dest),
                source_sha256=sha(Path(__file__)),plays=len(order),rows=len(frame),costs=receipts,wall_seconds=time.monotonic()-start)
    write_json(output/'prediction_receipt.json',report);print('Sealed forecast SHA-256',report['forecasts_sha256'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fit',type=Path,default=RUNTIME/'fit');p.add_argument('--output',type=Path,default=RUNTIME/'release')
    a=p.parse_args();predict(a.fit,a.output)
