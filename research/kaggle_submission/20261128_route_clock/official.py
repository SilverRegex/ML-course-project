"""Publish and submit the verified fixed ensemble once, then poll its private score."""
import fcntl
import json
from pathlib import Path
import sys
import time

from build import COMP, DATASET, HERE, KERNEL, NB, ROOT, RUN, sha
sys.path.insert(0,str(ROOT/'scripts'))
from submit_kaggle import emit, save, safe_error, utc_now, verify_outputs, wait_kernel

MESSAGE = ('Fixed route-clock ensemble: role .50, time Gaussian seeds0/1 .25 each; '
           'no dev-fitted weights; manifest '+json.loads((HERE/'package.json').read_bytes())['manifest_sha256'][:12])


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run():
    import kaggle
    import numpy as np
    import pandas as pd
    api = kaggle.api
    receipt = read(HERE/'package.json')
    mock = RUN/'mock/submission.parquet'
    require(read(HERE/'dataset_create.json')['status']=='Ok', 'Private dataset was not created')
    require(sha((NB/'inference.py').read_bytes())==receipt['code_sha256'], 'Changed notebook source')
    require(sha(mock.read_bytes())==read(HERE/'local_mock.json')['sha256'], 'Changed accepted local mock')
    for _ in range(90):
        dataset = json.loads(api.dataset_status(DATASET,format='json'))
        save(HERE/'dataset_status.json', dataset)
        if dataset.get('status')=='ready':
            break
        emit('dataset_waiting', status=dataset.get('status'))
        time.sleep(10)
    require(dataset.get('status')=='ready' and int(dataset['current_version_number'])==1,
            'Expected ready private dataset version 1')
    require(api.get_config_value('username')==KERNEL.split('/')[0], 'Wrong Kaggle owner')
    push = HERE/'kernel_push.json'
    if not push.exists():
        with (RUN/'push.intent').open('x') as stream:
            stream.write(utc_now())
        save(push, api.kernels_push(str(NB),timeout='1800').to_dict())
    saved = read(push)
    require(saved['ref'].removeprefix('/code/')==KERNEL and not any(saved.get(key) for key in
        ('error','invalidDatasetSources','invalidCompetitionSources','invalidKernelSources')), 'Invalid pushed notebook')
    version = saved['versionNumber']
    exact = KERNEL+'/'+str(version)
    emit('kernel_version', kernel=exact)
    wait_kernel(api,exact,HERE,3600,15)
    pull = RUN/'remote_source'
    output = RUN/'kernel_output'
    pull.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    api.kernels_pull(exact,str(pull),quiet=True,metadata=True)
    metadata = read(pull/'kernel-metadata.json')
    require(sha((pull/metadata['code_file']).read_bytes())==receipt['code_sha256']
            and metadata['is_private'] and not metadata['enable_internet'] and not metadata['enable_gpu']
            and metadata['competition_sources']==[COMP] and metadata['dataset_sources'] in ([DATASET],[DATASET+'/1']),
            'Remote notebook differs from fixed local source')
    save(HERE/'remote_metadata.json',metadata)
    verify_outputs(api,exact,output,mock,HERE)
    remote = pd.read_parquet(output/'submission.parquet')
    local = pd.read_parquet(mock)
    require(np.array_equal(remote.id,local.id), 'Kaggle changed mock request ordering')
    require(read(HERE/'inference_environment.json')['manifest']==receipt['manifest_sha256'],
            'Kaggle loaded another model manifest')
    created = HERE/'submission_create.json'
    if not created.exists():
        matches = [row for row in (api.competition_submissions(COMP,page_size=40) or [])
                   if row.description==MESSAGE]
        require(len(matches)<=1,'Ambiguous prior exact-description submission')
        if matches:
            save(created,dict(ref=matches[0].ref,recovered_by_exact_description=True))
        else:
            with (RUN/'submit.intent').open('x') as stream:
                stream.write(utc_now())
            response = api.competition_submit_code('submission.parquet',MESSAGE,competition=COMP,
                kernel=KERNEL,kernel_version=version,quiet=True)
            save(created,response.to_dict())
    reference = read(created)['ref']
    emit('official_submission',ref=reference)
    for _ in range(240):
        submission = api.get_submission(reference)
        status = submission.status.name
        record = dict(reference=reference,kernel=exact,dataset=DATASET+'/1',status=status,
            description=submission.description,private_score=submission.private_score or None,
            public_score=submission.public_score or None,error=safe_error(submission.error_description or ''),utc=utc_now())
        save(HERE/'submission_status.json',record)
        emit('submission_status',**record)
        if status=='COMPLETE':
            require(record['description']==MESSAGE and record['private_score'] is not None,
                    'No matching private score returned')
            save(HERE/'official_result.json',dict(**record,development_rmse=receipt['manifest']['development_rmse'],
                training_weeks=receipt['manifest']['training_weeks'],manifest_sha256=receipt['manifest_sha256'],
                model_weights=receipt['manifest']['model_weights'],augmented_inference=False))
            return
        if status in ('ERROR','CANCELED','CANCELLED','CANCEL_REQUESTED'):
            raise RuntimeError(record['error'] or status)
        time.sleep(15)
    raise TimeoutError('Continue polling the same submission reference; never create a replacement')


if __name__=='__main__':
    try:
        with (RUN/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
    except Exception as error:
        emit('error',type=type(error).__name__,message=safe_error(error))
        sys.exit(1)
