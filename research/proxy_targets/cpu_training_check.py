"""Exercise real trainer/EMA updates and compare the matched none and plain champion controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def run(root):
    plan = json.loads((ROOT/'research/proxy_targets/training_plan.json').read_bytes())
    jobs = [(j['name'], j['model'],j['loss'],j['controls']) for j in plan['jobs']]
    jobs.append(('unwrapped_champion','champion','temporal_huber',{}))
    if root.exists() or os.getenv('CUDA_VISIBLE_DEVICES')!='': raise ValueError('Use a fresh root and CPU only')
    root.mkdir(parents=True); command_log = {}
    def train(job):
        name, model, loss, controls = job; d = root/name
        cmd = [sys.executable,'scripts/train_leading.py','--output',str(d),'--model',model,'--loss',loss,'--controls',json.dumps(controls,sort_keys=True),
               '--epochs','2','--limit-train-plays','128','--limit-val-plays','32','--batch-size','64','--hidden-dim','256',
               '--ema-start','0','--ema-decay','.9','--threads','2','--workers','0','--seed','0','--device','cpu','--precision','float32',
               '--normalization','research/discovery_20261127_normalization.json']
        with (root/(name+'.log')).open('x') as log:
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        command_log[name] = cmd[1:];e=[json.loads(v) for v in (d/'epochs.jsonl').read_text().splitlines()];r=json.loads((d/'result.json').read_bytes())
        if len(e)!=2 or e[-1]['evaluated_model']!='ema' or any(v['skipped_optimizer_steps'] for v in e): raise ValueError('Invalid training smoke: '+name)
        if name in ('proxy_brake','proxy_ball_gap') and any(v['train_components']['proxy_count']<=0 for v in e): raise ValueError('No active labels: '+name)
        if r['prediction_sha256']!=hashlib.sha256((d/'validation_predictions.parquet').read_bytes()).hexdigest(): raise ValueError('Saved predictions changed')
        return name,{'epochs':[{k:v[k] for k in ('pass','validation_rmse_yards','train_loss','skipped_optimizer_steps','train_components')} for v in e],
                        'source_sha256':r['conditions']['training_identity']['source_sha256'],'prediction_sha256':r['prediction_sha256']}
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool: checks=dict(pool.map(train,jobs))
    a,b=(checks[n] for n in ('unwrapped_champion','proxy_none'))
    if (a['prediction_sha256']!=b['prediction_sha256'] or any(x[k]!=y[k] for x,y in zip(a['epochs'],b['epochs']) for k in ('validation_rmse_yards','train_loss'))):
        raise ValueError('None control did not reproduce unwrapped champion')
    return {'conditions':'Execution check only: 128 training and 32 development plays, two passes, all four CPU trainers execute in parallel. No accuracy claims.',
            'commands':command_log,'runs':checks,'plain_champion_parity':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():raise FileExistsError(a.report)
    r=run(a.root)
    with a.report.open('x') as f:json.dump(r,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print('All four CPU execution checks passed; matched control reproduces the unwrapped champion.')
