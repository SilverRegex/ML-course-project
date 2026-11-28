"""Fresh isolated CPU process: original mock reference, official local mock, or raw replay."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'runtime/route_clock_delivery';RAW=ROOT/'data/raw'
KEY=['game_id','play_id','nfl_id','frame_id']; MANIFEST='387c518a56813d3274f204bd9fcea4c22ade9d96f7a3ea007722a26a7364c918'
INPUTS={17:'c44be941c5072c786cdbdd9f7b1bd66fe3ee64f840ee6f355bc3691dc2def1da',18:'ead5883c9d27d4c7e7c2f9162649d23a06f83a0b7b27a70ad117d4dcc99541f2'}
MOCK={'test.csv':'6f45e50eb79442561cdb2cc6ba2d05b05f7967fad3964a98916c9a8ffecd44b2','test_input.csv':'f894c3380da3caba2f0dbc0618ccf8e2a256e4e0fec56760fab050b03d964fd7'}


def check(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,record):
    with path.open('x') as stream:json.dump(record,stream,indent=2,allow_nan=False);stream.write('\n')


def isolate(paths):
    check(len(list(Path('/proc/self/task').iterdir()))==1,'Isolation must precede all threads')
    libc=ctypes.CDLL(None,use_errno=True)
    def success(result):
        if result<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        return result
    abi=success(libc.syscall(444,0,0,1));read_file=1<<2;rules=success(libc.syscall(444,ctypes.byref(ctypes.c_uint64(read_file)),8,0))
    class Rule(ctypes.Structure):
        _pack_=1;_fields_=[('access',ctypes.c_uint64),('fd',ctypes.c_int32)]
    for path in paths:
        fd=os.open(path,os.O_PATH|os.O_CLOEXEC)
        try:success(libc.syscall(445,rules,1,ctypes.byref(Rule(read_file,fd)),0))
        finally:os.close(fd)
    success(libc.prctl(38,1,0,0,0));success(libc.syscall(446,rules,0));os.close(rules);return abi


def run(action,dest,week,part):
    begin=time.perf_counter();dest=dest.resolve();payload=OUT/'payload';source=sha(Path(__file__))
    check(dest.is_relative_to(OUT) and dest!=OUT and not any(dest.iterdir()) and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))<=10 and sys.flags.isolated and sys.dont_write_bytecode,'Need fresh isolated output')
    os.chdir(dest);os.environ.update(HOME=str(dest),TMPDIR=str(dest),XDG_CACHE_HOME=str(dest),TORCH_HOME=str(dest))
    allowed=[dest,Path(sys.prefix)/'lib',Path(sys.base_prefix)/'lib',Path(sys.executable).resolve()]+[Path(item) for item in ('/usr/lib','/usr/share/zoneinfo','/sys/devices/system/cpu','/sys/devices/system/node','/proc/cpuinfo','/proc/self/maps','/proc/self/status','/dev/urandom','/dev/null','/etc/ld.so.cache','/etc/hosts','/etc/nsswitch.conf','/etc/resolv.conf','/etc/localtime') if Path(item).exists()]
    origins=ROOT/'research/route_clock_serving';forbidden=[RAW/f'train/output_2023_w{value}.csv' for value in (17,18)]+[ROOT/'data/cache/leading_reference/data.pkl',origins/'raw/points.parquet',ROOT/'runtime/route_progress_clock/monitor/final/comparison/forecasts.parquet']
    if action=='original':
        allowed.extend([ROOT/'src',*[ROOT/path for path in ('research/route_clock_serving/predictor.py','research/route_clock_serving/fetch.py','research/role_energy_serving/predictor.py',
            'research/role_corridor_energy/release_data.py','research/joint_energy_decoder/scene.py','research/role_corridor_serving/predictor.py','research/flight_corridor/features.py','research/route_clock_serving/seed0.pt',
            'research/route_clock_serving/seed1.pt','runtime/role_corridor/role_final.pt','research/role_corridor/moving.pt','runtime/role_corridor_energy/fit/player_energy.pt')]])
        forbidden.append(payload/'adapter.py')
    else:
        allowed.append(payload);forbidden.extend([origins/'predictor.py',origins/'seed0.pt',ROOT/'runtime/role_corridor/role_final.pt'])
    if action=='raw':
        inputs={RAW/f'train/input_2023_w{week}.csv':INPUTS[week]};forbidden.append(RAW/'kaggle_evaluation/nfl_gateway.py')
    else:inputs={RAW/name:token for name,token in MOCK.items()}
    if action=='gateway':
        allowed.extend(Path(name) for name in ('/proc/sys/fs/mount-max','/etc/gai.conf','/etc/host.conf','/etc/services') if Path(name).exists())
        manifest=ROOT/'data/source_manifest.json';check(sha(manifest)=='1a5ef71b8b4bf9a426200fe3e0c5e44a043adf302ab6ec3def0e2ab832e4c32c','Wrong public evaluator provenance')
        inputs.update({ROOT/row['path']:row['sha256'] for row in json.loads(manifest.read_bytes())['verified_files'] if row['path'].startswith('data/raw/kaggle_evaluation/') and row['path'].endswith('.py')})
    allowed.extend(inputs);abi=isolate(allowed)
    for path in forbidden:
        try:
            with path.open('rb') as stream:stream.read(1)
        except PermissionError:continue
        raise ValueError('Readable forbidden file: '+str(path))
    check(all(sha(path)==token for path,token in inputs.items()),'Different external inputs or evaluator');print('Read isolation installed before imports;',action,flush=True)
    import numpy as np
    import pandas as pd
    import polars as pl
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if action=='original':
        sys.path[:0]=[str(ROOT),str(ROOT/'src')];from research.route_clock_serving import predictor as adapter
    else:
        check(sha(payload/'manifest.json')==MANIFEST,'Wrong extracted generation');sys.path.insert(0,str(payload));import adapter
        check(Path(adapter.__file__).resolve()==payload/'adapter.py','Wrong callback')
    warm=time.perf_counter();model=adapter.predictor();load=time.perf_counter()-warm;latencies=[];calls=[0,0,0];start=time.perf_counter()
    def counter(index):
        def hit(*_):calls[index]+=1
        return hit
    handles=[encoder.register_forward_hook(counter(index)) for index,encoder in enumerate([*[net.encoder for net in model.models],model.role.corridor.model.backbone.encoder])]
    def predict(test,test_input):
        seen=time.perf_counter();result=adapter.predict(test,test_input);latencies.append((time.perf_counter()-seen)*1000)
        if len(latencies)%32==0:print(f'{len(latencies)} plays; {time.perf_counter()-start:.1f}s',flush=True)
        return result
    if action=='gateway':
        check(all(address[-1][0] in ('::1','127.0.0.1') for address in socket.getaddrinfo('localhost',50051)),'Nonlocal gateway resolver')
        sys.path.insert(0,str(RAW));from kaggle_evaluation.nfl_inference_server import NFLInferenceServer
        server=NFLInferenceServer(predict);server.run_local_gateway((str(RAW),));points=dest/'submission.parquet';frame=pd.read_parquet(points)
        req=pd.read_csv(RAW/'test.csv');ids=np.concatenate([group.id.to_numpy() for _,group in req.groupby(KEY[:2],sort=False)])
        check(list(frame.columns)==['id','x','y'] and frame.id.is_unique and np.array_equal(frame.id,ids) and server.gateway.data_batch_counter==143,'Official gateway order or batches differ')
    else:
        import pyarrow.parquet
        tables=[];rng=np.random.default_rng(289301+(week or 0)*10+part);points=dest/'points.parquet'
        if action=='original':
            raw=pd.read_csv(RAW/'test_input.csv');observations=raw.groupby(KEY[:2],sort=False)
            for play,req in pd.read_csv(RAW/'test.csv').groupby(KEY[:2],sort=False):
                obs=observations.get_group(play);req=req.iloc[rng.permutation(len(req))];result=predict(req,obs.iloc[rng.permutation(len(obs))]);tables.append(result.assign(id=req.id.to_numpy()))
        else:
            raw=pd.read_csv(next(iter(inputs)),usecols=adapter.serving.HISTORY)
            for ordinal,((game,play),obs) in enumerate(raw.groupby(KEY[:2],sort=True)):
                if ordinal%2!=part:continue
                targets=obs.loc[obs.player_to_predict,['nfl_id','num_frames_output']].drop_duplicates();horizon=int(targets.num_frames_output.iat[0]);req=pd.DataFrame(dict(game_id=game,play_id=play,nfl_id=np.repeat(targets.nfl_id.to_numpy(),horizon),frame_id=np.tile(np.arange(1,horizon+1),len(targets))))
                req=req.iloc[rng.permutation(len(req))];history=obs.iloc[rng.permutation(len(obs))];polars=len(tables)%2==0
                result=predict(pl.from_pandas(req),pl.from_pandas(history)) if polars else predict(req,history);row=req.copy();row[['x','y']]=result.to_numpy();tables.append(row)
        frame=pd.concat(tables,ignore_index=True);frame.to_parquet(points,index=False)
    for handle in handles:handle.remove()
    check(calls==[len(latencies)]*3 and np.isfinite(frame[['x','y']]).all().all() and all(frame[key].dtype==np.float64 for key in ('x','y')),'Invalid callback or backbone count')
    if action!='raw':check(len(frame)==5837 and len(latencies)==143,'Missing mock keys')
    stats=dict(action=action,week=week,part=part,rows=len(frame),plays=len(latencies),calls=calls,points=sha(points),source=source,manifest=MANIFEST,landlock_abi=abi,preimport=True,
               allowed=[str(path) for path in allowed],denied=[str(path.relative_to(ROOT)) for path in forbidden],inputs={str(path.relative_to(ROOT)):token for path,token in inputs.items()},
               argv=sys.argv,affinity=sorted(os.sched_getaffinity(0)),load_seconds=load,loop_seconds=time.perf_counter()-start,wall_seconds=time.perf_counter()-begin,
               callback_ms=dict(median=float(np.median(latencies)),p95=float(np.percentile(latencies,95)),max=max(latencies)))
    write(dest/'seal.json',stats);print('Sealed',len(frame),'rows',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('original','gateway','raw'));parser.add_argument('dest',type=Path);parser.add_argument('--week',type=int,choices=(17,18));parser.add_argument('--part',type=int,default=0,choices=(0,1));args=parser.parse_args();run(args.action,args.dest,args.week,args.part)
