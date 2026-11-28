"""Only admit on a predecessor's reserved card once its scheduler cannot reuse it."""
from pathlib import Path
import sys
import psutil

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path[:0]=[str(ROOT/'research/pass_frame_ops'),str(ROOT/'scripts')]
import controller as admission
p=admission.prior; launcher=admission.launcher
PEERS=('temporal_error_sharing','landmark_dropout'); OPS=ROOT/'out/neural/route_progress_clock'


def blocked_slots(reservation, states, slots, live):
    states_allowed={'running','complete','pending'}
    if not states or not set(states.values())<=states_allowed or any(k not in states or v not in reservation for k,v in slots.items()):
        raise ValueError('Unrecognized peer assignment')
    if any(states[n]!='pending' and n not in slots for n in states): raise ValueError('Assigned job has no device record')
    if 'pending' in states.values(): return set(reservation)
    return {gpu for n,gpu in slots.items() if states[n]=='running' or n in live}


class Reservations:
    def __init__(self):
        self.ids={g['index']:g['uuid'] for g in p.read_json(ROOT/'research/discovery_remote_20261127/startup_snapshot.json')['inventory']}
        self.peers=[];taken=set()
        for name in PEERS:
            start=p.read_json(ROOT/'research'/name/'verified_start.json')['start']; audit=p.read_json(ROOT/'research'/name/'cuda_start.json');ops=Path(start['ops']);d=ops/'full';owner=p.read_json(ops/'owner.json');
            if (ops!=p.BASE/(('temporal-sharing-' if name==PEERS[0] else 'landmark-dropout-')+start['commit'][:12])/'out/neural'/name or any(owner[k]!=start[k] for k in ('pid','created','command','commit')) or any(p.digest(ops/k)!=audit['hashes'][k] for k in ('full_command.json','full/plan.json'))):raise ValueError('Unrecognized peer ownership or plan')
            res={int(i):u for i,u in p.read_json(ops/'full_command.json')['allowed'].items()}; jobs=launcher.validate_jobs(p.read_json(ops/'full_plan.json')); spec=p.read_json(d/'plan.json')
            if any(self.ids.get(i)!=u for i,u in res.items()) or taken&set(res) or set(spec['gpus'])!=set(res):raise ValueError('Peer GPU identity or disjointness changed')
            self.peers.append((ops,start,spec,jobs,res));taken.update(res)

    def allowed(self, devices):
        admission.validate_inventory(devices,self.ids);foreign=set(admission.other_launchers(launcher.process_inventory(),OPS));known=set();blocked=set()
        for ops,start,spec,jobs,res in self.peers:
            stage=p.read_json(ops/'status.json')['stage'];d=ops/'full';state=p.read_json(d/'state.json');known.add(str(d))
            if stage not in ('full_running','complete') or state['plan_id']!=spec['plan_id'] or set(state['jobs'])!={j.name for j in jobs}:raise ValueError('Unexpected peer state')
            if stage!='complete':
                pr=psutil.Process(start['pid'])
                if pr.cmdline()!=start['command'] or abs(pr.create_time()-start['created'])>.01:raise ValueError('Cannot verify peer liveness')
            lives=set();slots={};states={n:v['state'] for n,v in state['jobs'].items()}
            for j in jobs:
                n=j.name;dest=d/'runs'/n;known.add(str(dest))
                if str(dest) in foreign:lives.add(n)
                if states[n]=='pending':continue
                rec=p.read_json(d/'jobs'/(n+'.json'));launcher.validate_record(rec,spec,j,dest)
                if res.get(rec['gpu'])!=rec['gpu_uuid']:raise ValueError('Unrecognized peer GPU')
                slots[n]=rec['gpu']
            blocked.update(blocked_slots(res,states,slots,lives))
        if foreign-known:raise ValueError('Unrecognized trainer in project storage: '+str(foreign-known))
        return set(self.ids)-blocked
