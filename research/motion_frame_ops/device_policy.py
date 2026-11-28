"""Validate overlapping immutable peer reservations immediately before admission."""
from pathlib import Path
import os
import sys
import time

import psutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'research/pass_frame_ops'))
import controller as admission

p=admission.prior
launcher=admission.launcher
OPS=ROOT/'out/neural/motion_frame_ops'
PEERS={'temporal_error_sharing':'temporal-sharing-', 'landmark_dropout':'landmark-dropout-', 'route_progress_clock':'route-progress-'}
FIXED={5,6}


def check(ok, msg):
    if not ok: raise ValueError(msg)


def blocked(reservation, states, slots, live):
    check(states and set(states.values())<={'pending','running','complete'},'Unresolved peer state')
    check(set(slots)<=set(states) and set(slots.values())<=set(reservation) and live<=set(slots),'Unknown peer assignment')
    check(all(name in slots for name,state in states.items() if state!='pending'),'Missing immutable peer assignment')
    if 'pending' in states.values(): return set(reservation)
    return {slots[name] for name,state in states.items() if state=='running' or name in live}


class Reservations:
    def __init__(self,pins=None):
        self.ids={row['index']:row['uuid'] for row in p.read_json(ROOT/'research/discovery_remote_20261127/startup_snapshot.json')['inventory']}
        self.fixed={index:self.ids[index] for index in sorted(FIXED)}
        self.peers=[]
        for name,prefix in PEERS.items():
            if pins is None:
                start=p.read_json(ROOT/'research'/name/'verified_start.json')['start'];audit=p.read_json(ROOT/'research'/name/'cuda_start.json')
            else:start,audit=pins[name]
            root=p.BASE/(prefix+start['commit'][:12]);ops=Path(start['ops']);owner=p.read_json(ops/'owner.json');phase=ops/'full'
            check(ops==root/'out/neural'/name and all(start[key]==owner[key] for key in ('pid','created','commit','command')) and
                  p.read_json(ops/'start.json')==start and all(p.digest(ops/key)==audit['hashes'][key] for key in ('full_command.json','full/plan.json')),'Unverified peer: '+name)
            spec=p.read_json(phase/'plan.json'); allowed={int(index):uuid for index,uuid in p.read_json(ops/'full_command.json')['allowed'].items()}; jobs=launcher.validate_jobs(p.read_json(ops/'full_plan.json'))
            check(allowed and all(self.ids.get(index)==uuid for index,uuid in allowed.items()) and sorted(allowed)==sorted(spec['gpus']) and
                  spec['settings']['root']==str(phase) and spec['cache_sha256']==p.CACHE and spec['jobs']==[launcher.job_spec(job) for job in jobs],'Peer device or job roster changed: '+name)
            self.peers.append((name,ops,owner,spec,allowed,jobs))

    def observe(self,devices):
        admission.validate_inventory(devices,self.ids);processes=launcher.process_inventory();foreign=set(admission.other_launchers(processes,OPS));known=set();denied=set();pending=[]
        for proc in processes:
            if any(Path(arg).name=='admitted_launcher.py' for arg in proc.command[:4]):
                root=launcher.command_option(proc.command,'--root');check(root and Path(root).is_absolute(),'Unknown admission wrapper');path=Path(root).resolve()
                if path.is_relative_to(p.BASE) and not path.is_relative_to(OPS):foreign.add(str(path))
        for name,ops,owner,spec,res,jobs in self.peers:
            phase=ops/'full';status=p.read_json(ops/'status.json');state=p.read_json(phase/'state.json');known.add(str(phase));p.verify_queue_identity(state,spec)
            states={n:entry['state'] for n,entry in state['jobs'].items()};check(set(states)=={job.name for job in jobs} and not state.get('gpu_error'),'Unknown or halted peer queue: '+name)
            check(status['stage'] in ('full_running','complete'),'Peer controller is not in full training or complete: '+name)
            if status['stage']=='complete':
                check(set(states.values())=={'complete'} and set(p.read_json(ops/'full_acceptance.json'))==set(states) and status['result_sha256']==p.digest(ops/'comparison/result.json'),'Unverified peer completion: '+name)
            else:
                proc=psutil.Process(owner['pid']);check(proc.cmdline()==owner['command'] and abs(proc.create_time()-owner['created'])<.01 and os.getsid(proc.pid)==proc.pid,'Lost peer controller: '+name)
            slots={};live=set()
            for job in jobs:
                dest=phase/'runs'/job.name;known.add(str(dest));recpath=phase/'jobs'/(job.name+'.json')
                if states[job.name]=='pending' and not recpath.exists():
                    check(str(dest) not in foreign,'Live peer without assignment');continue
                rec=p.read_json(recpath);launcher.validate_record(rec,spec,job,dest);check(res.get(rec['gpu'])==rec['gpu_uuid'],'Peer physical GPU changed');slots[job.name]=rec['gpu']
                if str(dest) in foreign:
                    check(launcher.matching_process(rec,processes) is not None,'Unverified peer trainer');live.add(job.name)
            denied.update(blocked(res,states,slots,live))
            if 'pending' in states.values(): pending.append(name)
        check(not foreign-known,'Unrecognized competing project process: '+str(foreign-known))
        return set(self.fixed)-denied,pending

    def allowed(self,devices):
        free,pending=self.observe(devices)
        return set() if pending else free

    def wait_for_peer_assignments(self):
        while True:
            _,pending=self.observe(launcher.query_gpus())
            if not pending:return
            p.status(OPS,'waiting_for_peer_assignments',pending=pending);time.sleep(30)
