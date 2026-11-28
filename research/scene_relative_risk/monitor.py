"""Read-only campaign monitor; mirror completed fixed-pass results with SHA checks."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAMPAIGNS = {'scene_relative_risk':'scene-relative-', 'motion_goal_factorization':'motion-goal-'}
OUT = None
START = None
SSH = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2','t_a800']
FILES = ('comparison/result.json','comparison/games.csv','comparison/seal.json','comparison/forecasts.parquet','full_acceptance.json','preflight_acceptance.json')

PROBE = '''import hashlib,json,os,psutil,sys,time
from pathlib import Path
ops=Path(sys.argv[1]);expect=sys.argv[2];read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
o=read(ops/'owner.json');start=read(ops/'start.json');s=read(ops/'status.json');stage=s['stage'];issues=[];jobs={};files={}
if start['commit']!=expect or any(o[k]!=start[k] for k in ('pid','created','command','commit')):raise ValueError('Changed remote owner')
if stage not in ('complete','failed'):
 p=psutil.Process(o['pid'])
 if abs(p.create_time()-o['created'])>.01 or p.cmdline()!=o['command'] or os.getsid(p.pid)!=p.pid:raise ValueError('Lost live controller')
if stage in ('full_running','preflight_running'):
 folder=ops/stage.removesuffix('_running');p=folder/'state.json'
 if p.is_file():
  state=read(p);issues.extend([state['gpu_error']] if state.get('gpu_error') else [])
  for name,r in state['jobs'].items():
   prog=r.get('progress',{});jobs[name]=dict(state=r.get('state'),gpu=r.get('gpu'),epoch=prog.get('epoch'),eta_seconds=prog.get('eta_seconds'))
   issues.extend(str(v) for v in [r.get('error'),*prog.get('errors',[]),*prog.get('alerts',[])] if v)
if stage=='complete':
 for n in sys.argv[3:]:files[n]=sha(ops/n)
 if files['comparison/result.json']!=s['result_sha256']:raise ValueError('Changed final comparison')
print(json.dumps(dict(controller=o['pid'],commit=expect,status=s,jobs=jobs,issues=issues,files=files)))'''


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def publish(stage,**extra):
    p=OUT/'status.tmp';p.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra),indent=2)+'\n');p.replace(OUT/'status.json')


def mirror(files):
    with TemporaryDirectory(dir=OUT) as tmp:
        directory=Path(tmp)/'results';directory.mkdir()
        for name in FILES:
            dest=directory/name;dest.parent.mkdir(exist_ok=True)
            with dest.open('xb') as f:subprocess.run(SSH+['cat',START['ops']+'/'+name],check=True,stdout=f,timeout=90)
            if sha(dest)!=files[name]:raise ValueError('Mismatched retrieved bytes: '+name)
        (directory/'hashes.json').write_text(json.dumps(files,indent=2)+'\n');directory.rename(OUT/'final')


def main(campaign):
    global OUT, START
    OUT = ROOT/'runtime'/campaign/'monitor'
    START = json.loads((ROOT/'research'/campaign/'verified_start.json').read_bytes())['start']
    commit = START['commit']
    expected = Path('/AIRvePFS/dair/zcy-data/nfl-trajectory/releases')/(CAMPAIGNS[campaign]+commit[:12])/'out/neural'/campaign
    if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit) or START['ops']!=str(expected):
        raise ValueError('Unexpected committed release or observation path')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'final').exists():raise FileExistsError('Already retrieved the final comparison')
        try:
            misses=0
            while True:
                proc=subprocess.run(SSH+['/AIRvePFS/dair/zcy-data/nfl-trajectory/envs/neural/bin/python','-',START['ops'],START['commit'],*FILES],input=PROBE,text=True,capture_output=True,timeout=50)
                if proc.returncode==255 and misses<2:
                    misses+=1;publish('connection_interrupted',attempt=misses,attention_required=True);time.sleep(30);continue
                proc.check_returncode();misses=0;r=json.loads(proc.stdout);s=r['status']['stage']
                if r['controller']!=START['pid'] or s=='failed':raise RuntimeError(r)
                if s=='complete':
                    publish('mirroring',remote=r,attention_required=bool(r['issues']))
                    mirror(r['files'])
                    publish('complete',files=r['files']);return
                publish(s,remote=r,attention_required=bool(r['issues']))
                time.sleep(60)
        except Exception as exc:
            publish('failed',attention_required=True,error=repr(exc));raise


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--campaign',choices=tuple(CAMPAIGNS),default='scene_relative_risk');main(cli.parse_args().campaign)
