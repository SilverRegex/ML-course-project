"""Run independent controlled experiments concurrently and monitor progress."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil


EXPERIMENTS = [
    ('champion_full', ['--model', 'champion']),
    ('champion_no_frame_shift', ['--model', 'champion', '--no-frame-shift']),
    ('champion_huber', ['--model', 'champion', '--loss', 'huber']),
    ('champion_no_rotation', ['--model', 'champion', '--no-rotation']),
    ('gru_interaction', ['--model', 'gru']),
    ('gru_individual', ['--model', 'gru_individual']),
    ('champion_no_auxiliary', ['--model', 'champion', '--auxiliary-weight', '0']),
]


def gpu_status():
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used',
                                      '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(['index','utilization','memory_mib'], map(int, line.split(','))))
            for line in result.strip().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--gpus', nargs='+', type=int, default=[0,1,3,4,5,6])
    parser.add_argument('--parallel', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-existing-memory-mib', type=int, default=16000,
                        help='Allow sharing GPUs with small resident workloads')
    parser.add_argument('--max-existing-utilization', type=int, default=90)
    parser.add_argument('--resume', action='store_true',
                        help='Adopt running children from the previous monitor after launcher restart')
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=args.resume)
    pending = list(EXPERIMENTS)
    active, results = {}, {}
    if args.resume:
        previous = json.loads((root/'monitor.json').read_text())
        results.update(previous['completed'])
        for entry in previous['active']:
            pid, name, gpu = entry['pid'], entry['name'], entry['gpu']
            process = psutil.Process(pid)
            command = process.cmdline()
            if 'scripts/train_neural.py' not in command or str(root/name) not in command:
                raise ValueError(f'Refusing to adopt unexpected process {pid}')
            class AdoptedProcess:
                def __init__(self, process, result_path):
                    self.process = process
                    self.pid = process.pid
                    self.result_path = result_path

                def poll(self):
                    if self.process.is_running() and self.process.status() != psutil.STATUS_ZOMBIE:
                        return None
                    return 0 if self.result_path.exists() else 1
            active[gpu] = {'name':name,'process':AdoptedProcess(process, root/name/'result.json'),
                           'stream':open(os.devnull,'w'),'log':root/f'{name}.log'}
        adopted = {job['name'] for job in active.values()} | set(results)
        pending = [(name, options) for name, options in pending if name not in adopted]
    (root/('launcher_resume.json' if args.resume else 'launcher.json')).write_text(json.dumps({'started_at_utc':datetime.now(timezone.utc).isoformat(),
                                                'arguments':vars(args),'experiments':EXPERIMENTS}, indent=2)+'\n')
    while pending or active:
        states = gpu_status()
        for gpu, job in list(active.items()):
            code = job['process'].poll()
            if code is not None:
                job['stream'].close()
                results[job['name']] = {'gpu':gpu,'exit_code':code,'log':str(job['log'])}
                print(json.dumps({'event':'finished','name':job['name'],'gpu':gpu,'exit_code':code}), flush=True)
                del active[gpu]
        # Recheck external use before each launch, not just at program start.
        for state in states:
            gpu = state['index']
            if not pending or len(active) >= args.parallel:
                break
            if (gpu not in args.gpus or gpu in active
                    or state['memory_mib'] > args.max_existing_memory_mib
                    or state['utilization'] > args.max_existing_utilization):
                continue
            name, options = pending.pop(0)
            log = root / f'{name}.log'
            stream = log.open('w', buffering=1)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUBLAS_WORKSPACE_CONFIG=':4096:8',
                       PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='6')
            command = [sys.executable,'-u','scripts/train_neural.py','--output',str(root/name),
                       '--epochs',str(args.epochs),'--batch-size',str(args.batch_size),*options]
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
            active[gpu] = {'name':name,'process':process,'stream':stream,'log':log}
            print(json.dumps({'event':'started','name':name,'gpu':gpu,'pid':process.pid,'command':command}), flush=True)
        progress = {'updated_at_utc':datetime.now(timezone.utc).isoformat(), 'gpus':states,
                    'completed':results, 'pending':[name for name,_ in pending], 'active':[]}
        for gpu, job in active.items():
            path = root/job['name']/'status.json'
            status = json.loads(path.read_text()) if path.exists() else {'state':'initializing'}
            progress['active'].append({'name':job['name'],'gpu':gpu,'pid':job['process'].pid,**status})
        temporary = root/'monitor.partial'
        temporary.write_text(json.dumps(progress,indent=2)+'\n')
        temporary.replace(root/'monitor.json')
        if active or pending:
            time.sleep(15)
    (root/'launcher_result.json').write_text(json.dumps(results,indent=2)+'\n')
    if any(record['exit_code'] != 0 for record in results.values()):
        raise SystemExit('One or more experiments failed; inspect individual logs')


if __name__ == '__main__':
    main()
