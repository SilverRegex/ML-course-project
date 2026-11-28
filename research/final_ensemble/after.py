"""Concurrent fixed head fitting and label-denied held-game forecast consumers."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from common import RUN,read,put,sha,require,forecast_view,KEYS,key_hash


def fit_heads(directory):
    import pandas as pd
    from heads import fit
    identity=read(directory/'identity.json');manifest,held=forecast_view(identity)
    split=read(ROOT/'data/cache/leading_reference/split.json')
    roster=pd.concat([pd.DataFrame(split[k]) for k in ('training','validation')],ignore_index=True)
    roster=roster.astype({'game_id':'int64','play_id':'int64','week':'int64'})
    fitting=roster[roster.game_id.isin(identity['fit_games'])].reset_index(drop=True)
    require(len(fitting)==identity['fit_plays'],'Head fitting membership differs')
    fit(directory/'final.pt',directory/'heads',fitting,held,raw_sha256=manifest,cpu_threads=4)


def consolidate_role(directory):
    import pandas as pd
    id_=read(directory/'identity.json');source=directory/'heads/predictions.parquet';frame=pd.read_parquet(source)
    # Raw observation role metadata is reconstructed independently for key checking.
    from common import raw_week
    manifest,roster=forecast_view(id_);roles=[]
    for week,group in roster.groupby('week'):
        raw=raw_week('input',week,group,manifest)
        part=raw.loc[raw.player_to_predict,KEYS[:3]+['player_role']].drop_duplicates(KEYS[:3]).rename(columns={'player_role':'role'})
        roles.append(part)
    role=pd.concat(roles,ignore_index=True);table=frame[KEYS+['week']].copy()
    table=table.merge(role,on=KEYS[:3],how='left',validate='many_to_one');require(table.role.notna().all(),'Missing role metadata')
    table['fold']=id_['fold'];table[['pred_x','pred_y']]=frame[['energy_x','energy_y']].to_numpy()
    table[['flip_x','flip_y']]=frame[['energy_reflected_x','energy_reflected_y']].to_numpy()
    table=table.sort_values(KEYS,ignore_index=True);dest=directory/'predictions.parquet';require(not dest.exists(),'Existing final role forecasts')
    table.to_parquet(dest,index=False)
    bound={name:sha(directory/name) for name in ('heads/fit.json','heads/moving.pt','heads/player_energy.pt','heads/isolation.json','heads/seal.json')}
    put(directory/'seal.json',dict(family='role',fold=id_['fold'],smoke=id_['smoke'],rows=len(table),keys_sha256=key_hash(table),
        points_sha256=sha(dest),identity_sha256=sha(directory/'identity.json'),fit_sha256=sha(directory/'fit.json'),
        training_games=id_['fit_games'],held_games=id_['held_games'],bound_files=bound))


def worker(directory):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Post-training consumer is CPU only')
    id_=read(directory/'identity.json');rec=read(directory/'fit.json')
    require(not id_['smoke'] and rec['final_sha256']==sha(directory/'final.pt'),'Wrong production checkpoint')
    frozen=RUN/'source/research/final_ensemble'
    if id_['model']=='role':
        fit_heads(directory)
        if id_['fold']:
            subprocess.run([sys.executable,'-I','-B',str(frozen/'isolation.py'),'heads','--directory',str(directory),
                            '--heads',str(directory/'heads'),'--threads','4'],check=True)
            consolidate_role(directory)
    elif id_['fold']:
        subprocess.run([sys.executable,'-I','-B',str(frozen/'isolation.py'),'backbone','--directory',str(directory),'--threads','4'],check=True)
    put(directory/'post_acceptance.json',dict(fit_sha256=sha(directory/'fit.json'),model=id_['model'],fold=id_['fold'],
        final_sha256=sha(directory/'final.pt'),head_sha256=sha(directory/'heads/fit.json') if id_['model']=='role' else None,
        seal_sha256=sha(directory/'seal.json') if id_['fold'] else None))


def publish(path,value):
    temporary=path.with_suffix('.partial');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def watch():
    with (RUN/'post_controller.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        put(RUN/'post_controller.json',dict(pid=os.getpid(),at_unix=time.time(),argv=sys.argv))
        pending=None;live={};done=[];failed=[]
        while pending is None or pending or live:
            planfile=RUN/'training_plan.json'
            if pending is None:
                if not planfile.exists():time.sleep(10);continue
                pending=[j['name'] for j in read(planfile)['jobs'] if j['family']=='role' or j['fold']]
            for name,p in list(live.items()):
                status=p.poll()
                if status is None:continue
                if status==0:
                    require((RUN/name/'post_acceptance.json').exists(),'Missing post-training acceptance');done.append(name)
                else:failed.append(dict(name=name,exit=status))
                del live[name]
            ready=[name for name in pending if (RUN/name/'fit.json').exists()]
            for name in ready[:max(0,3-len(live))]:
                directory=RUN/name;log=RUN/'logs'/f"post_{name.replace('/','_')}.log"
                cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(directory)]
                put(RUN/'intents'/f"post_{name.replace('/','_')}.json",dict(argv=cmd,at_unix=time.time()))
                with log.open('x') as stream:
                    p=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1'),stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                live[name]=p;pending.remove(name)
            report=dict(stage='waiting_or_processing' if pending or live else ('failed' if failed else 'complete'),at_unix=time.time(),
                completed=done,failed=failed,pending=pending,running={name:dict(pid=p.pid) for name,p in live.items()})
            publish(RUN/'post_status.json',report)
            if not pending and not live:break
            time.sleep(20)
        require(not failed,'Post-training consumers failed; no silent retry')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('watch','worker'));ap.add_argument('directory',type=Path,nargs='?');a=ap.parse_args()
    watch() if a.mode=='watch' else worker(a.directory)
