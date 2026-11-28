"""Resume the existing accepted dataset after its transient status-query failure.

This does not rebuild, refit or select models. The original submit helper uses
saved dataset/kernel/submission receipts and exact-description reconciliation.
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, RUN, HERE, read, put, require, sha
from finish import publish


def main():
    import kaggle
    import psutil
    from official import DATASET
    with (RUN/'finish_controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(read(RUN/'finish/submit_official/exit.json')['exit'] != 0,
                'Original official stage did not record a failure')
        require(read(RUN/'status.json')['stage'] == 'backbones_complete' and
                read(RUN/'post_status.json')['stage'] == 'complete' and
                read(RUN/'delivery/verified/acceptance.json')['accepted'] and
                read(RUN/'selection/verification.json')['accepted'],
                'Upstream acceptance missing')
        require(not (RUN/'complete.json').exists(), 'Campaign already complete')
        api = kaggle.api
        dataset = json.loads(api.dataset_status(DATASET,format='json'))
        require(dataset == dict(status='ready',current_version_number=1),
                'The already-created private dataset is not ready at version one')
        put(RUN/'official/dataset_ready_recovery.json',dict(**dataset,at_unix=time.time(),
            original_create_sha256=sha(RUN/'official/dataset_create.json'),
            reason='Initial dataset status query returned HTTP 403 immediately after successful creation; later read-only query is ready'))
        stage = RUN/'finish/resume_official'
        stage.mkdir(exist_ok=False)
        command = [sys.executable,'-B','-u',str(HERE/'official.py'),'submit']
        put(stage/'intent.json',dict(argv=command,source_sha256=sha(HERE/'official.py'),
            dataset_reused=True,models_unchanged=True,at_unix=time.time()))
        with (stage/'execution.log').open('x') as stream:
            child = subprocess.Popen(command,cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
                         OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        put(stage/'process.json',dict(pid=child.pid,creation_time=psutil.Process(child.pid).create_time(),
                                     argv=command,at_unix=time.time()))
        while child.poll() is None:
            publish(RUN/'finish_status.json',dict(stage='submit_official_resumed',
                child_pid=child.pid,log=str(stage/'execution.log'),at_unix=time.time()))
            time.sleep(15)
        put(stage/'exit.json',dict(exit=child.returncode,at_unix=time.time()))
        require(child.returncode == 0, 'Official continuation failed; inspect existing receipts, never duplicate submission')
        result = read(RUN/'official/official_result.json')
        require(result['status']=='COMPLETE' and result['all_weeks_refit'] and
                result['private_score'] is not None,'Missing corrected official result')
        verification = api.get_submission(result['reference'])
        require(verification.status.name=='COMPLETE' and
                float(verification.private_score)==float(result['private_score']) and
                verification.description==result['description'],
                'Independent official score query differs')
        put(RUN/'complete.json',dict(official_result_sha256=sha(RUN/'official/official_result.json'),
            submission=result['reference'],private_score=result['private_score'],all_weeks_refit=True,
            selection_sha256=sha(RUN/'selection/decision/decision.json'),at_unix=time.time(),
            continuation_source_sha256=sha(Path(__file__))))
        publish(RUN/'finish_status.json',dict(stage='complete',at_unix=time.time(),result=result))


if __name__=='__main__':main()
