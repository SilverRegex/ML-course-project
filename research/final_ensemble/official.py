"""Publish the accepted all-week ensemble once and retrieve its official score."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

from common import ROOT,RUN,HERE,read,put,sha,require
sys.path.insert(0,str(ROOT/'scripts'))
from submit_kaggle import wait_kernel,verify_outputs,safe_error,utc_now,save,emit

COMP='nfl-big-data-bowl-2026-prediction'
DATASET='gladiabotz/nfl-final-all18-ensemble-20261129'
KERNEL='gladiabotz/nfl-final-all18-ensemble-inference'
OFFICIAL=RUN/'official'


def build():
    package=read(RUN/'delivery/package.json');archive=RUN/'delivery/final-ensemble.zip'
    require(package['archive_sha256']==sha(archive),'Changed accepted archive')
    require(read(RUN/'delivery/verified/acceptance.json')['accepted'],'Missing independent serving acceptance')
    dataset=OFFICIAL/'dataset';notebook=OFFICIAL/'notebook';dataset.mkdir(parents=True,exist_ok=False);notebook.mkdir()
    with ZipFile(archive) as zipped:files={name:hashlib.sha256(zipped.read(name)).hexdigest() for name in zipped.namelist()}
    inner=read(RUN/'delivery/payload/manifest.json')
    manifest=dict(files=files,archive_sha256=package['archive_sha256'],all_weeks_refit=True,
       training_weeks=list(range(1,19)),training_plays=14103,training_games=272,training_rows=561607,
       families=inner['families'],weights=inner['weights'],seeds=[0,1,2],reflection_average=inner['reflection_average'],
       final_pass=120,selection_sha256=inner['selection_sha256'],protocol_sha256=inner['protocol_sha256'],
       bias='Historically explored data; group-held coefficient evaluation conditional on overlapping base learners. Private score evaluated once.')
    put(dataset/'final_ensemble_manifest.json',manifest);os.link(archive,dataset/'final-ensemble.zip')
    manifest_sha=sha(dataset/'final_ensemble_manifest.json')
    code=(HERE/'inference.py').read_text().replace('__MANIFEST_SHA__',manifest_sha).replace('__ARCHIVE_SHA__',package['archive_sha256'])
    (notebook/'inference.py').write_text(code)
    put(dataset/'dataset-metadata.json',dict(id=DATASET,title='NFL Final All18 Multi Seed Ensemble',licenses=[dict(name='other')]))
    put(notebook/'kernel-metadata.json',dict(id=KERNEL,title='NFL Final All18 Ensemble Inference',code_file='inference.py',language='python',kernel_type='script',
        is_private=True,enable_gpu=False,enable_internet=False,dataset_sources=[DATASET+'/1'],competition_sources=[COMP],kernel_sources=[]))
    put(OFFICIAL/'package.json',dict(manifest_sha256=manifest_sha,archive_sha256=package['archive_sha256'],code_sha256=sha(notebook/'inference.py'),dataset=DATASET,kernel=KERNEL))


def mock():
    package=read(OFFICIAL/'package.json');out=OFFICIAL/'local_mock';out.mkdir(exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NFL_MODEL_BUNDLE=str(OFFICIAL/'dataset'),NFL_COMPETITION_DATA=str(ROOT/'data/raw'),
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with (out/'execution.log').open('x') as f:
        subprocess.run([sys.executable,'-B','-u',str(OFFICIAL/'notebook/inference.py')],cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    import pandas as pd
    import numpy as np
    points=pd.read_parquet(out/'submission.parquet')
    require(list(points)==['id','x','y'] and not points.id.duplicated().any() and np.isfinite(points[['x','y']]).all().all(),'Invalid local gateway')
    require(read(out/'inference_environment.json')['manifest']==package['manifest_sha256'],'Wrong local loaded ensemble')
    put(OFFICIAL/'local_mock.json',dict(rows=len(points),points_sha256=sha(out/'submission.parquet'),manifest_sha256=package['manifest_sha256']))
    # Exercise Kaggle's automatic ZIP extraction layout before any upload.
    extracted=OFFICIAL/'extracted_fixture';extracted.mkdir(exist_ok=False)
    os.link(OFFICIAL/'dataset/final_ensemble_manifest.json',extracted/'final_ensemble_manifest.json')
    directory=extracted/'final-ensemble';directory.mkdir()
    for file in (RUN/'delivery/payload').iterdir():
        if file.is_file():os.link(file,directory/file.name)
    second=OFFICIAL/'extracted_mock';second.mkdir()
    env['NFL_MODEL_BUNDLE']=str(extracted)
    with (second/'execution.log').open('x') as f:
        subprocess.run([sys.executable,'-B','-u',str(OFFICIAL/'notebook/inference.py')],cwd=second,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    replay=pd.read_parquet(second/'submission.parquet')
    require(replay.equals(points),'ZIP and extracted Kaggle layouts produce different gateway output')
    put(OFFICIAL/'extracted_mock.json',dict(bitwise_original_gateway_parity=True,rows=len(replay),points_sha256=sha(second/'submission.parquet')))


def submit():
    import kaggle
    import numpy as np
    import pandas as pd
    api=kaggle.api;package=read(OFFICIAL/'package.json');dataset=OFFICIAL/'dataset';notebook=OFFICIAL/'notebook'
    require(api.get_config_value('username')=='gladiabotz','Wrong Kaggle owner')
    require(sha(notebook/'inference.py')==package['code_sha256'],'Changed final notebook')
    local=OFFICIAL/'local_mock/submission.parquet'
    require(sha(local)==read(OFFICIAL/'local_mock.json')['points_sha256'],'Changed local gateway forecast')
    require(read(OFFICIAL/'extracted_mock.json')['bitwise_original_gateway_parity'],'Extracted-only gateway not accepted')
    message='All18 final: 3 seeds per family, game-held nested averaging; manifest '+package['manifest_sha256'][:16]
    if not (OFFICIAL/'dataset_create.json').exists():
        with (OFFICIAL/'dataset.intent').open('x') as f:f.write(utc_now())
        result=api.dataset_create_new(str(dataset),public=False,quiet=True,convert_to_csv=False,dir_mode='skip')
        save(OFFICIAL/'dataset_create.json',result.to_dict())
    require(read(OFFICIAL/'dataset_create.json')['status']=='Ok','Kaggle private dataset creation failed')
    for _ in range(120):
        status=json.loads(api.dataset_status(DATASET,format='json'));save(OFFICIAL/'dataset_status.json',status)
        if status.get('status')=='ready':break
        time.sleep(10)
    require(status.get('status')=='ready' and int(status['current_version_number'])==1,'Unexpected hosted dataset version')
    if not (OFFICIAL/'kernel_push.json').exists():
        with (OFFICIAL/'kernel.intent').open('x') as f:f.write(utc_now())
        save(OFFICIAL/'kernel_push.json',api.kernels_push(str(notebook),timeout='1800').to_dict())
    pushed=read(OFFICIAL/'kernel_push.json')
    require(pushed['ref'].removeprefix('/code/')==KERNEL and not any(pushed.get(k) for k in ('error','invalidDatasetSources','invalidCompetitionSources','invalidKernelSources')),'Invalid pushed notebook')
    version=pushed['versionNumber'];exact=KERNEL+'/'+str(version);emit('kernel_version',kernel=exact)
    wait_kernel(api,exact,OFFICIAL,7200,15)
    output=OFFICIAL/'kernel_output';output.mkdir(exist_ok=True)
    verify_outputs(api,exact,output,local,OFFICIAL)
    require(np.array_equal(pd.read_parquet(output/'submission.parquet').id,pd.read_parquet(local).id),'Hosted request ordering changed')
    require(read(OFFICIAL/'inference_environment.json')['manifest']==package['manifest_sha256'],'Kaggle loaded another manifest')
    if not (OFFICIAL/'submission_create.json').exists():
        matches=[s for s in (api.competition_submissions(COMP,page_size=40) or []) if s.description==message]
        require(len(matches)<=1,'Ambiguous duplicate submission descriptions')
        if matches:save(OFFICIAL/'submission_create.json',dict(ref=matches[0].ref,recovered_by_exact_description=True))
        else:
            with (OFFICIAL/'submit.intent').open('x') as f:f.write(utc_now())
            save(OFFICIAL/'submission_create.json',api.competition_submit_code('submission.parquet',message,competition=COMP,kernel=KERNEL,kernel_version=version,quiet=True).to_dict())
    ref=read(OFFICIAL/'submission_create.json')['ref'];emit('official_submission',reference=ref)
    for _ in range(480):
        result=api.get_submission(ref);status=result.status.name
        rec=dict(reference=ref,kernel=exact,dataset=DATASET+'/1',status=status,private_score=result.private_score or None,
             public_score=result.public_score or None,error=safe_error(result.error_description or ''),description=result.description,utc=utc_now())
        save(OFFICIAL/'submission_status.json',rec);emit('submission_status',**rec)
        if status=='COMPLETE':
            require(result.description==message and rec['private_score'] is not None,'No matching private result')
            save(OFFICIAL/'official_result.json',dict(**rec,all_weeks_refit=True,training_rows=561607,manifest_sha256=package['manifest_sha256']))
            return
        require(status not in ('ERROR','CANCELED','CANCELLED','CANCEL_REQUESTED'),rec['error'] or status)
        time.sleep(15)
    raise TimeoutError('Keep polling this same submission; do not create a duplicate')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('build','mock','submit'));a=ap.parse_args()
    OFFICIAL.mkdir(parents=True,exist_ok=True)
    with (OFFICIAL/(a.mode+'.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'build':build,'mock':mock,'submit':submit}[a.mode]()
