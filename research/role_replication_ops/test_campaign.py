"""Run in the pinned training checkout. Uses fake devices and process records only."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import campaign as c


def test_six_jobs_only_seed_varies_and_cpu_evidence():
    c.checkout(); full,short=c.plans()
    jobs=c.launcher.validate_jobs(full)
    assert len(jobs)==6
    for a,b in zip(full['jobs'][:3],full['jobs'][3:]):
        assert dict(a,seed=2,name=b['name'])==b
    cpu=c.read(c.HERE/'cpu_receipt.json');c.check_local(cpu,short)
    assert all(j['optimizer_updates']==4 and j['evaluation']['raw_target_rows']==1205 for j in cpu['jobs'])
    cpu['jobs'][2]['evaluation']['seed']=0
    with pytest.raises(ValueError,match='CPU acceptance'):c.check_local(cpu,short)


def test_pass_frame_identity_and_terminal_release():
    e=c.read(c.HERE/'pass_frame_owner.json');p=c.launcher.Process(e['pid'],e['created'],tuple(e['command']))
    for stage in ('waiting_for_reservations','full_running','complete'):
        assert not c.pass_status(e,e,{'stage':stage},[p])
    assert c.pass_status(e,e,{'stage':'complete'},[])
    with pytest.raises(RuntimeError,match='Unresolved'):c.pass_status(e,e,{'stage':'full_running'},[])
    with pytest.raises(ValueError,match='command changed'):c.pass_status(e,e,{'stage':'complete'},[c.launcher.Process(p.pid,p.created,('different',))])
    with pytest.raises(ValueError,match='receipt'):c.pass_status(e,dict(e,pid=0),{'stage':'complete'},[])


def test_profiled_admission_memory_uuid_and_reservations():
    full,_=c.plans();p=[dict(model=m,peak_gpu_memory_bytes=n*2**20) for m,n in [('champion',1024),('discovery_role_decomposition',2304),('discovery_role_decomposition',2048)]]
    jobs=c.launcher.validate_jobs(c.admitted_plan(full,p)); assert [j.min_free_mib for j in jobs[:3]]==[4608,4608,3072]
    roster={0:'gpu0',1:'gpu1',2:'gpu2'}
    g=[c.launcher.GPU(i,roster[i],0,88,n,81920) for i,n in enumerate([8000,4607,4608])];c.handoff.validate_inventory(g,roster)
    def select(reserved):return c.launcher.job_gpu_candidates(jobs[0],g,set(roster),reserved,{},default_min_free_mib=2048,idle_seconds=0,now=10,utilization_limit=100)
    assert select({0}).index==2 and select({0,2}) is None
    with pytest.raises(ValueError,match='remapped'):c.handoff.validate_inventory(g,{0:'gpu1',1:'gpu0',2:'gpu2'})


def test_fake_six_run_schedule_publishes_seed_only_after_three_independent_verifications(tmp_path,monkeypatch):
    plan,_=c.plans();jobs=c.launcher.validate_jobs(plan);(tmp_path/'full').mkdir();dest=tmp_path/'full'
    c.publish(dest/'plan.json',{'plan_id':'known','jobs':[c.launcher.job_spec(j)for j in jobs],'cache_sha256':c.CACHE,'settings':{'root':str(dest)}})
    monkeypatch.setattr(c,'OPS',tmp_path)
    finished=[]
    def fake(dest,schedule,job,row,short,roster):
        finished.append(job.name);return dict(seed=job.seed,epoch=job.epochs,model=job.model)
    monkeypatch.setattr(c,'accept_job',fake);monkeypatch.setattr(c,'paired',lambda seed,group: {'checked':len(group)})
    monitor,accepted=c.acceptance_monitor('full',plan,{})
    state={'plan_id':'known','jobs':{j.name:{'state':'pending'} for j in jobs}}
    for n,j in enumerate(jobs):
        state['jobs'][j.name]={'state':'complete'};monitor(dest,state);monitor(dest,state)
        assert (tmp_path/'ready/seed_1.json').is_file()==(n>=2)
        assert (tmp_path/'ready/seed_2.json').is_file()==(n==5)
    assert finished==list(accepted) and len(finished)==6
    assert list(c.read(tmp_path/'ready/seed_1.json')['jobs'])==[j.name for j in jobs[:3]]


def test_paired_inference_aligns_raw_keys_and_sign(tmp_path):
    n=62758; plays=np.arange(n)%1559
    raw=pd.DataFrame(dict(game_id=1+plays%32,play_id=1+plays,nfl_id=np.full(n,70),frame_id=1+np.arange(n)//1559,
                          x=np.ones(n),y=np.ones(n),week=17+plays%2,play_direction=['right']*n));jobs={}
    for i,arm in enumerate(c.ARMS):
        name=arm+'_seed1';p=tmp_path/(name+'.parquet');raw.assign(pred_x=1.+i,pred_y=1.+i).iloc[::-1].to_parquet(p,index=False)
        jobs[name]=dict(epoch=120,seed=1,raw_sha256={'raw':'123'},split_sha256='456',checkpoint_sha256=str(i),parameter_count=10-i//2,predictions=str(p))
    result=c.paired(1,jobs);assert sorted(round(v['improvement_yards']) for v in result.values())==[1,2]
    wrong=deepcopy(jobs);wrong['champion_huber_seed1']['checkpoint_sha256']='0'
    with pytest.raises(ValueError,match='unique'):c.paired(1,wrong)


def test_conflicting_ready_file_never_overwritten(tmp_path):
    p=tmp_path/'ready/seed_1.json';c.publish(p,{'v':1})
    with pytest.raises(FileExistsError):c.publish(p,{'v':2})
    assert c.read(p)=={'v':1}
