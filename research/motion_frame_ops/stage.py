"""Deliver only an explicitly nominated Git commit and claim its release once."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

import psutil

BASE=Path('/AIRvePFS/dair/zcy-data/nfl-trajectory');PARENT='c013e54edaeb6a099611e514f3c8ba7dfc8b9251'
PREVIOUS=BASE/'releases'/('route-progress-'+PARENT[:12]);RAW=BASE/'releases/discovery-56f234f/out/neural/discovery_ops/final_scoring'
HOST='nb-1501429561391958784-bwprxfytpdz4';PY=BASE/'envs/neural/bin/python';SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','t_a800'];NAME='motion_frame_ops'


def check(ok,msg):
    if not ok:raise ValueError(msg)


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(path.read_bytes())


def publish(path,data):
    with path.open('x') as stream:
        json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def tag(commit):
    check(re.fullmatch('[a-f0-9]{40}',commit),'Expected full integrated commit');return 'motion-frame-'+commit[:12]


def git(root,*args,**kwargs):return subprocess.run(['git',*args],cwd=root,check=True,**kwargs)


def install(commit):
    name=tag(commit);delivery=Path(__file__).resolve().parent;root=BASE/'releases'/name;ops=root/'out/neural'/NAME
    check(socket.gethostname()==HOST and delivery==BASE/'delivery'/name,'Wrong remote host or delivery');manifest=read(delivery/'delivery.json')
    check(manifest['commit']==commit and manifest['parent']==PARENT and manifest['files']=={n:sha(delivery/n) for n in ('release.pack','stage.py')},'Mismatched delivery')
    check(shutil.disk_usage(BASE).free>20*2**30 and not root.exists(),'Insufficient storage or release already claimed; inspect, never relaunch')
    root.mkdir();git(BASE,'clone','-q','--shared','--no-checkout',str(PREVIOUS),str(root))
    with (delivery/'release.pack').open('rb') as stream:git(root,'index-pack','--stdin','--fix-thin',stdin=stream,stdout=sys.stderr)
    git(root,'checkout','-q','--detach',commit);git(root,'merge-base','--is-ancestor',PARENT,commit)
    check(git(root,'rev-parse','HEAD',capture_output=True,text=True).stdout.strip()==commit and sha(root/'research'/NAME/'stage.py')==sha(delivery/'stage.py'),'Wrong frozen source')
    (root/'.venv-neural').symlink_to(BASE/'envs/neural',target_is_directory=True);cache=root/'data/cache/leading_reference';cache.mkdir(parents=True)
    for n in ('data.pkl','manifest.json','split.json'):os.link(PREVIOUS/'data/cache/leading_reference'/n,cache/n)
    refs=ops/'references';refs.mkdir(parents=True);raw=root/'data/raw/train';raw.mkdir(parents=True,exist_ok=True)
    for n in ('output_2023_w17.csv','output_2023_w18.csv'):
        os.link(RAW/'raw'/n,raw/n);os.link(raw/n,refs/n)
    gaussian=RAW/'full/champion_gaussian/evaluation/final_predictions.parquet';check(sha(gaussian)=='8702a217465b87b11c6af2e21cf60dd883b328b5e1b31cb30a2a016a1b61ce61','Wrong frozen baseline');os.link(gaussian,refs/'gaussian.parquet')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,(root,root/'src',root/'scripts'))),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    cmd=[str(root/'.venv-neural/bin/python'),'-u',str(root/'research'/NAME/'campaign.py'),'--remote',commit];publish(ops/'launch_intent.json',dict(command=cmd,commit=commit,delivery=manifest))
    with (ops/'controller.log').open('x') as log:proc=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    publish(ops/'start.json',dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time(),host=HOST,command=cmd,commit=commit,ops=str(ops),delivery=manifest,staged_utc=datetime.now(timezone.utc).isoformat()))
    for _ in range(50):
        check(proc.poll() is None,f'Controller exited: inspect {ops}/controller.log')
        if (ops/'status.json').is_file() and (ops/'owner.json').is_file():return
        time.sleep(.5)
    raise RuntimeError(f'Existing PID {proc.pid} has no startup heartbeat; inspect, never relaunch')


def package(commit):
    name=tag(commit);root=Path(__file__).resolve().parents[2];delivery=root/'runtime'/NAME/'delivery'/name
    git(root,'merge-base','--is-ancestor',PARENT,commit);git(root,'cat-file','-e',commit+':src/nfl_motion_frame.py')
    frozen=git(root,'show',commit+':research/'+NAME+'/stage.py',capture_output=True).stdout;check(frozen==Path(__file__).read_bytes(),'Execute the staged revision of stage.py')
    objects=git(root,'rev-list','--objects','--no-object-names',commit,'^'+PARENT,capture_output=True).stdout
    sizes=git(root,'cat-file','--batch-check=%(objectsize)',input=objects,capture_output=True).stdout.splitlines()
    check(sum(map(int,sizes))+25*2**20<shutil.disk_usage(root).free,'Insufficient local staging headroom')
    delivery.mkdir(parents=True,exist_ok=False)
    with (delivery/'release.pack').open('xb') as stream:git(root,'pack-objects','--revs','--stdout',input=f'{commit}\n^{PARENT}\n'.encode(),stdout=stream)
    (delivery/'stage.py').write_bytes(frozen);publish(delivery/'delivery.json',dict(commit=commit,parent=PARENT,files={n:sha(delivery/n) for n in ('release.pack','stage.py')}));return delivery


def inspect(commit):
    name=tag(commit);here=Path(__file__).resolve().parent;manifest=read(here.parents[1]/'runtime'/NAME/'delivery'/name/'delivery.json');root=BASE/'releases'/name
    script="""import json,os,sys,psutil
from pathlib import Path
root=Path(sys.argv[1]);ops=root/'out/neural/motion_frame_ops';read=lambda n:json.loads((ops/n).read_bytes());r=read('start.json');o=read('owner.json');s=read('status.json');p=psutil.Process(r['pid']);cmd=[str(root/'.venv-neural/bin/python'),'-u',str(root/'research/motion_frame_ops/campaign.py'),'--remote',sys.argv[2]]
if any(o[k]!=r[k] for k in ('pid','created','command','commit')) or r['command']!=cmd or p.cmdline()!=cmd or abs(p.create_time()-r['created'])>.01 or os.getsid(p.pid)!=p.pid or p.cwd()!=str(root):raise ValueError('Remote owner mismatch')
print(json.dumps(dict(start=r,status=s,detached=True)))"""
    res=subprocess.run(SSH+[str(PY),'-B','-',str(root),commit],input=script,text=True,capture_output=True,check=True);out=json.loads(res.stdout);check(out['start']['delivery']==manifest and out['start']['commit']==commit,'Remote release mismatch');dest=here/'verified_start.json'
    if not dest.exists():publish(dest,out)
    else:check(read(dest)['start']==out['start'],'Conflicting existing start receipt')
    print(json.dumps(out));return out


def ship(commit):
    delivery=package(commit);remote=BASE/'delivery'/delivery.name;subprocess.run(SSH+['mkdir',str(remote)],check=True)
    subprocess.run(['scp','-q','-o','BatchMode=yes',*[str(delivery/n) for n in ('release.pack','delivery.json','stage.py')],'t_a800:'+str(remote)+'/'],check=True)
    subprocess.run(SSH+[str(PY),'-B',str(remote/'stage.py'),'--install',commit],check=True);inspect(commit);start_monitor(commit)


def start_monitor(commit):
    here=Path(__file__).resolve().parent;root=here.parents[1];out=root/'runtime'/NAME/'monitor';out.mkdir(parents=True,exist_ok=True)
    check(read(here/'verified_start.json')['start']['commit']==commit and sha(here/'monitor.py')==hashlib.sha256(git(root,'show',commit+':research/'+NAME+'/monitor.py',capture_output=True).stdout).hexdigest(),'Wrong monitor or observed release')
    cmd=[str(root/'.venv-neural/bin/python'),'-Bu',str(here/'monitor.py')];env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1');intent=out/'start_intent.json';publish(intent,dict(command=cmd,commit=commit))
    with (out/'monitor.log').open('x') as log:proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=root,start_new_session=True)
    for _ in range(100):
        check(proc.poll() is None,f'Monitor exited; inspect {out}/monitor.log. Remote controller is separate.')
        if (out/'status.json').is_file() and read(out/'status.json')['pid']==proc.pid:break
        time.sleep(.5)
    else:raise RuntimeError(f'No heartbeat from existing monitor {proc.pid}; inspect without duplicating')
    owner=psutil.Process(proc.pid);check(owner.cmdline()==cmd and os.getsid(proc.pid)==proc.pid,'Wrong local monitor identity');publish(here/'monitor_start.json',dict(command=cmd,pid=proc.pid,created=owner.create_time(),commit=commit,remote=read(here/'verified_start.json')['start']['pid']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);modes=parser.add_mutually_exclusive_group(required=True);modes.add_argument('--ship');modes.add_argument('--install');modes.add_argument('--inspect');modes.add_argument('--monitor');args=parser.parse_args()
    if args.ship:ship(args.ship)
    elif args.install:install(args.install)
    elif args.inspect:inspect(args.inspect)
    else:start_monitor(args.monitor)
