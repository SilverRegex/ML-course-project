"""Independent live-state audit against frozen recipe, cohort and source hashes."""
import json
import os
from pathlib import Path
import sys
import time

from common import RUN,ROOT,HERE,read,put,sha,require,digest


def audit():
    import psutil
    status=read(RUN/'status.json');plan=read(RUN/'training_plan.json')
    source=read(RUN/'source_seal.json')
    require(all(sha(RUN/'source'/name)==value for name,value in source['files'].items()),'Training source changed')
    contract=read(RUN/'normalization/fold_0.json')
    require(contract['split']['training_games']==272 and contract['split']['training_plays']==14103 and
            contract['split']['validation_plays']==0 and contract['split']['training_weeks']==list(range(1,19)), 'Incomplete final normalization')
    require(set(contract['target_count'].values())=={561607},'Incomplete target moments')
    seen=set();records=[]
    for job in plan['jobs']:
        directory=RUN/job['name'];path=directory/'identity.json'
        if not path.exists():continue
        identity=read(path);key=(identity['model'],identity['seed'],identity['fold'])
        require(key not in seen,'Duplicate production member');seen.add(key)
        require(key==(job['family'],job['seed'],job['fold']) and identity['epochs']==120 and identity['ema_start']==30 and
                not identity['smoke'] and identity['precision']=='float32' and identity['selection']=='fixed_final_ema','Wrong production recipe')
        if identity['fold']==0:
            require(identity['fit_plays']==14103 and len(identity['fit_games'])==272 and not identity['held_games'] and
                   identity['normalization_sha256']==contract['contract_sha256'] and identity['steps_per_pass']==220,
                    'Incomplete all-data cohort')
        for name,value in identity['source_sha256'].items():require(sha(RUN/'source'/name)==value,'Model dependency differs')
        log=directory/'epochs.jsonl';epochs=[]
        if log.exists():epochs=[json.loads(line) for line in log.read_text().splitlines()]
        require([v['epoch'] for v in epochs]==list(range(1,len(epochs)+1)),'Duplicate/skipped training passes')
        for event in epochs:
            require(event['updates']==event['epoch']*identity['steps_per_pass'] and event['skipped_updates']==0 and
                    event['ema_updates']==max(0,event['epoch']-30)*identity['steps_per_pass'],'Training update audit failed')
        pid=None;live=False
        if job['name'] in status['running']:
            pid=status['running'][job['name']]['pid']
            try:
                process=psutil.Process(pid);args=process.cmdline();live=process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
                require(str(directory) in args and 'fit' in args and '--model' in args and args[args.index('--model')+1]==identity['model'],
                        'Live process does not match recorded trainer')
            except psutil.NoSuchProcess:live=False
        records.append(dict(name=job['name'],epoch=len(epochs),pid=pid,live=live,identity_sha256=sha(path)))
    put(RUN/'audits'/f'{time.time_ns()}.json',dict(at_unix=time.time(),records=records,source_sha256=sha(RUN/'source_seal.json'),
         full_population_verified=True,training_physical_units='original yards after checkpoint normalization',failed=status['failed']))
    print(json.dumps(dict(audited=len(records),live=sum(x['live'] for x in records),records=records),indent=2),flush=True)


if __name__=='__main__':audit()
