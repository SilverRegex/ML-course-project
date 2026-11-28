"""Acquire only the two fixed-pass synchronized-time checkpoints from the frozen release."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; FINAL=ROOT/'runtime/route_progress_clock/monitor/final'
COMMIT='c013e54edaeb6a099611e514f3c8ba7dfc8b9251'; START=ROOT/'research/route_progress_clock/verified_start.json'
ACCEPT='0933925a022771839102de90b898bdae1251b466b1ebc869194ba251620d691e'
SEEDS=('561fb78bdc02cc941dbd1ef5898a0290a4f1310fa5b699eb3ea7e61d833e30f2','4627d1cf4c71317b5e14a78314c049b38283fe496b82628efdb1511255e53a4d')
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','t_a800']


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def check(ok,message):
    if not ok:raise ValueError(message)


def read(path):return json.loads(path.read_bytes())


def write(path,record):
    with path.open('x') as stream:json.dump(record,stream,indent=2,allow_nan=False);stream.write('\n')


def evaluations():
    check(sha(START)=='4dbf615050f12ad3ce2309eef14559ef1e4b0fa340e1eee188fe43c77bd0b673' and sha(FINAL/'full_acceptance.json')==ACCEPT,'Wrong campaign')
    start=read(START)['start']; reports=read(FINAL/'full_acceptance.json'); records=[reports[f'route_time_seed{seed}']['evaluation'] for seed in range(2)]
    check(start['commit']==COMMIT and start['ops']==f'/AIRvePFS/dair/zcy-data/nfl-trajectory/releases/route-progress-{COMMIT[:12]}/out/neural/route_progress_clock','Wrong release')
    for seed,report in enumerate(records):
        check((report['training_commit'],report['seed'],report['model'],report['controls'],report['epoch'],report['model_kind'],report['selection'],report['checkpoint_sha256'],report['preflight'])==
              (COMMIT,seed,'discovery_route_clock',{'clock':'time'},120,'ema','fixed_final_pass',SEEDS[seed],False),'Wrong accepted model')
    return start,records


def fetch():
    start,reports=evaluations();paths=[f"{start['ops']}/replay/full/route_time_seed{seed}/final.pt" for seed in range(2)]
    check(not (HERE/'fetch.json').exists() and not any((HERE/f'seed{seed}.pt').exists() for seed in range(2)),'Weights already acquired')
    sources=reports[0]['training_source_sha256'];check(reports[1]['training_source_sha256']==sources,'Different training code')
    for path,expected in sources.items():
        blob=subprocess.check_output(['git','show',COMMIT+':'+path],cwd=ROOT);check(hashlib.sha256(blob).hexdigest()==expected,'Wrong commit blob: '+path)
    remote=subprocess.check_output(SSH+['sha256sum','--',*paths],text=True).splitlines();check(remote==[f'{value}  {path}' for value,path in zip(SEEDS,paths,strict=True)],'Remote weights did not match campaign')
    def copy(seed):
        path=HERE/f'seed{seed}.pt';tmp=path.with_suffix('.part')
        with tmp.open('xb') as stream:subprocess.run(SSH+['cat','--',paths[seed]],stdout=stream,check=True)
        check(sha(tmp)==SEEDS[seed] and tmp.stat().st_size<30000000,'Corrupt checkpoint');tmp.rename(path)
        return dict(remote=paths[seed],file=path.name,sha256=sha(path),bytes=path.stat().st_size)
    with ThreadPoolExecutor(max_workers=2) as pool:weights=list(pool.map(copy,range(2)))
    write(HERE/'fetch.json',dict(host='t_a800',commit=COMMIT,acceptance=ACCEPT,start=sha(START),source_blobs=sources,weights=weights,fetch_source=sha(Path(__file__)),protocol=sha(HERE/'protocol.md')));print(weights,flush=True)


if __name__=='__main__':fetch()
