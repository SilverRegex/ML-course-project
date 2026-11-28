"""Submit the exact fixed validation candidate once. Keep local and remote receipts separate."""
import fcntl
import json
from pathlib import Path
import sys
import time

from build import COMP, DATASET, KERNEL, HERE, NB, ROOT, RUN, sha
sys.path.insert(0,str(ROOT/'scripts'))
from submit_kaggle import emit, save, safe_error, utc_now, verify_outputs, wait_kernel

MESSAGE='Frozen 0.470318 development candidate; weeks 1-16, seed 0, persistent motion + Gaussian; manifest '+json.loads((HERE/'package.json').read_bytes())['manifest_sha256'][:12]

def read(p): return json.loads(p.read_bytes())

def require(value,msg):
    if not value: raise ValueError(msg)

def run():
    import kaggle
    api=kaggle.api; receipt=read(HERE/'package.json')
    require(read(HERE/'dataset_create.json')['status']=='Ok' and sha((NB/'inference.py').read_bytes())==receipt['code_sha256'],'Wrong private input or code')
    mock=RUN/'mock/submission.parquet';require(sha(mock.read_bytes())==read(HERE/'local_mock.json')['sha256'],'Wrong staged mock')
    for _ in range(60):
        d=json.loads(api.dataset_status(DATASET,format='json'));save(HERE/'dataset_status.json',d)
        if d.get('status')=='ready':break
        time.sleep(10)
    require(d.get('status')=='ready' and int(d['current_version_number'])==1,'Dataset is not version 1 ready')
    account=api.get_config_value('username'); require(account==KERNEL.split('/')[0],'Owner mismatch')
    if not (HERE/'kernel_push.json').exists():
        with (RUN/'push.intent').open('x') as s:s.write(utc_now())
        k=api.kernels_push(str(NB),timeout='1800').to_dict();save(HERE/'kernel_push.json',k)
    k=read(HERE/'kernel_push.json');require(k['ref'].removeprefix('/code/')==KERNEL and not any(k.get(key) for key in ('error','invalidDatasetSources','invalidCompetitionSources','invalidKernelSources')),'Invalid remote kernel binding')
    ver=k['versionNumber'];exact=KERNEL+'/'+str(ver);emit('kernel_version',kernel=exact)
    wait_kernel(api,exact,HERE,3600,20)
    directory=RUN/'kernel_output';directory.mkdir(exist_ok=True);pull=RUN/'remote_source';pull.mkdir(exist_ok=True)
    api.kernels_pull(exact,str(pull),quiet=True,metadata=True); m=read(pull/'kernel-metadata.json')
    require(sha((pull/m['code_file']).read_bytes())==receipt['code_sha256'] and m['is_private'] and not m['enable_internet'] and not m['enable_gpu'] and m['competition_sources']==[COMP] and m['dataset_sources'] in ([DATASET],[DATASET+'/1']),'Remote notebook differs from approved candidate');save(HERE/'remote_metadata.json',m)
    verify_outputs(api,exact,directory,mock,HERE);require(read(HERE/'inference_environment.json')['manifest']==receipt['manifest_sha256'],'Remote manifest identity differs')
    submitted=HERE/'submission_create.json'
    if not submitted.exists():
        matches=[x for x in (api.competition_submissions(COMP,page_size=40) or []) if x.description==MESSAGE];require(len(matches)<=1,'Ambiguous prior submission')
        if matches:save(submitted,{'ref':matches[0].ref,'recovered_by_exact_description':True})
        else:
            with (RUN/'submit.intent').open('x') as s:s.write(utc_now())
            r=api.competition_submit_code('submission.parquet',MESSAGE,competition=COMP,kernel=KERNEL,kernel_version=ver,quiet=True).to_dict();save(submitted,r)
    ref=read(submitted)['ref'];emit('official_submission',ref=ref)
    for _ in range(180):
        obj=api.get_submission(ref);status=obj.status.name
        r=dict(reference=ref,kernel=exact,dataset=DATASET+'/1',status=status,description=obj.description,private_score=obj.private_score or None,public_score=obj.public_score or None,error=safe_error(obj.error_description or ''),utc=utc_now());save(HERE/'submission_status.json',r);emit('status',**r)
        if status=='COMPLETE':
            require(r['description']==MESSAGE and r['private_score'] is not None,'No matching private score returned');save(HERE/'official_result.json',dict(**r,development_rmse=receipt['manifest']['development_rmse'],training_weeks=receipt['manifest']['training_weeks'],manifest_sha256=receipt['manifest_sha256']));return
        if status in ('ERROR','CANCELED','CANCELLED','CANCEL_REQUESTED'):raise RuntimeError(r['error'] or status)
        time.sleep(15)
    raise TimeoutError('Check the same submission reference again')

if __name__=='__main__':
    try:
        with (RUN/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
    except Exception as e:
        emit('error',type=type(e).__name__,message=safe_error(e));sys.exit(1)
