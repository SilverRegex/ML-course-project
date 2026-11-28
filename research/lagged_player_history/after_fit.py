"""Wait for both committed final passes; seal and score exactly once, never retraining."""
import os
import subprocess
import time

from campaign import HERE,PROJECT,RUN,RELEASE,sha,read,write,now,check


def run():
    sources=[HERE/name for name in ('campaign.py','after_fit.py','score.py','replay.py')]+[PROJECT/rel for rel in (
        'research/context_suffix/run.py','research/path_responsibility/prepare.py','research/role_corridor_energy/release_data.py','research/role_corridor_serving/predictor.py',
        'research/role_priority/diagnostics_routing.py','research/joint_energy_decoder/scene.py')];hashes={str(path):sha(path) for path in sources};launch=sha(RUN/'launch.json')
    write(RUN/'replay_intent.json',dict(utc=now(),pid=os.getpid(),training_launch=launch,sources=hashes,raw_input_audit=sha(RUN/'raw_input_audit.json'),
        cpu_affinity='48-63',device='CPU',actions=['replay.py seal','score.py'],retries=0));print('Waiting for pass-120 final EMA exports; no interim predictions will be used.',flush=True)
    while not (RUN/'training_completion.json').exists():
        os.kill(read(RUN/'intent.json')['supervisor'],0);time.sleep(20)
    check(sha(RUN/'launch.json')==launch and all(sha(path)==hashes[str(path)] for path in sources),'Frozen replay dependencies changed')
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1','POLARS_MAX_THREADS':'1'}
    for name,cmd in [('raw_replay',['replay.py','seal']),('score',['score.py'])]:
        print(now(),name,flush=True)
        with (RUN/f'logs/{name}.log').open('x') as stream:
            subprocess.run(['taskset','-c','48-63',str(PROJECT/'.venv-neural/bin/python'),'-Bu',str(HERE/cmd[0]),*cmd[1:]],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    write(RUN/'complete.json',dict(utc=now(),replay_intent=sha(RUN/'replay_intent.json'),fit=sha(RUN/'training_completion.json'),final=sha(RUN/'score/result.json')));print(now(),'finished',flush=True)


if __name__=='__main__':run()
