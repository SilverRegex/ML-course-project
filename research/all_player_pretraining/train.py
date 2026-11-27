"""One pilot arm, two fixed budgets, fresh optimizer at the stage boundary."""
import argparse
import hashlib
import json
import resource
import time
from collections import Counter

from common import (ARMS, CK, PROTOCOL, HERE, ROOT, RUN, ChampionModel, historical, inputs,
                    native, native_sample, packed_point, sha, torch, write_json)


class StageDataset(torch.utils.data.Dataset):
    def __init__(self, arm, records, cache, contract):
        self.arm, self.rows, self.store, self.contract = arm, records, cache['data'], contract
        if arm != 'history':
            frame = cache['training'].set_index('game_play_id',drop=False).loc[[r['key'] for r in records]]
            self.ds = native(frame.reset_index(drop=True), cache, contract)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row = self.rows[i]; h=row['h']; item=self.store[row['key']]
        if self.arm=='history':
            out=historical(item,row['cut'],h,self.contract)
        else:
            sample=self.ds[i]
            if int(sample['forecast_horizon'])!=h or int(sample['forecast_shift'])!=0:
                raise ValueError('Unexpected native horizon or shift')
            out=native_sample(sample,item,self.arm=='masked_native',self.contract)
        out['index']=i
        if (not torch.equal(out['target_mask'],out['requested_player_mask'][:,None] & (torch.arange(48)<h)) or
                self.arm=='history' and not torch.equal(out['player_mask'],out['requested_player_mask'])):
            raise ValueError('Supervision differs from the explicit request')
        return out


def group(name):
    if name.startswith('encoder.layers.'):
        return '.'.join(name.split('.')[:3])
    if name.startswith('head.'):
        return '.'.join(name.split('.')[:2])
    return name.split('.')[0]


def train(arm,threads):
    torch.set_num_threads(threads);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(28001)
    start=time.monotonic(); ck,cache,contract=inputs()
    receipt=json.loads((HERE/'schedule_receipt.json').read_bytes()); sched=RUN/'schedule.json'
    if sha(sched)!=receipt['schedule_sha256'] or receipt['protocol_sha256']!=PROTOCOL:
        raise ValueError('Changed sample schedule')
    schedule=json.loads(sched.read_bytes());m=ChampionModel().eval();m.load_state_dict(ck['state_dict'],strict=True)
    for module in (m.head.head_var,m.head.head_aux_mu,m.head.head_aux_var):module.requires_grad_(False)
    params={k:p for k,p in m.named_parameters() if p.requires_grad}; all_groups=set(map(group,params))
    assert {'sequence_stem','feature_stem','merge_layer','encoder.layers.0','encoder.layers.1','encoder.layers.2','pred_sequence_layer','head.model','head.head_mu'}==all_groups
    scale=torch.tensor([contract['target_std'][k] for k in ('dx','dy')],dtype=torch.float32)
    stages={}
    for stage,lr in [('pre',.00002),('fine',.00001)]:
        ds=StageDataset(arm if stage=='pre' else 'ordinary_native',schedule[stage],cache,contract)
        batches=torch.utils.data.DataLoader(ds,batch_size=32,shuffle=False,num_workers=2,prefetch_factor=2)
        optimizer=torch.optim.AdamW(params.values(),lr=lr,weight_decay=.0001)
        before={k:p.detach().clone() for k,p in params.items()}
        if stage=='fine':ema={k:v.clone() for k,v in before.items()}
        rows=targets=0;total=0.; digest=hashlib.sha256(); grad_groups=set(); started=time.monotonic()
        print(f'{arm} {stage} started with {len(ds)} plays and {len(batches)} updates',flush=True)
        for idx,b in enumerate(batches,1):
            if not torch.equal(b['index'],torch.arange((idx-1)*32,idx*32)):
                raise ValueError('Unexpected batch order')
            # Include observations, full labels, requests and masks in the pairing receipt.
            for name in ('dynamic','static','player_mask','requested_player_mask','target','target_mask','index'):
                digest.update(b[name].contiguous().numpy().tobytes())
            optimizer.zero_grad(set_to_none=True)
            point=packed_point(m,b);sel=b['requested_player_mask'];valid=b['target_mask'][sel]
            if idx==1:
                with torch.no_grad():full=m({k:b[k] for k in ('dynamic','static','player_mask')})['mean'][sel]
                torch.testing.assert_close(point.detach(),full,atol=1e-5,rtol=1e-5)
            error=(point[valid]-b['target'][sel][valid])*scale
            loss=error.square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite physical MSE')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(),10.,error_if_nonfinite=True)
            if idx==1:
                for k,p in params.items():
                    if p.grad is None:raise ValueError(f'No gradient route to {k}')
                    if torch.count_nonzero(p.grad):grad_groups.add(group(k))
                if grad_groups!=all_groups:raise ValueError('Missing gradient in point network')
            optimizer.step()
            if stage=='fine':
                with torch.no_grad():
                    for k,p in params.items():ema[k].lerp_(p,.05)
            rows+=int(valid.sum());targets+=int(sel.sum());total+=float(error.detach().double().square().sum())
            if idx==1 or idx%16==0:print(f'{arm} {stage} {idx}/{len(batches)} rows={rows} mse={total/(2*rows):.5f} stage_seconds={time.monotonic()-started:.1f}',flush=True)
        if stage=='fine':
            with torch.no_grad():
                for k,p in params.items():p.copy_(ema[k])
        delta=Counter()
        for k,p in params.items():delta[group(k)]+=float((p.detach()-before[k]).double().square().sum())
        if not all(v>0 for v in delta.values()):raise ValueError('A point model block did not update')
        expected=receipt['fine_native_rows' if stage=='fine' else 'pre_history_rows' if arm=='history' else 'pre_native_rows']
        if rows!=expected or len(batches)!=(64 if stage=='pre' else 128):raise ValueError('Exposure mismatch')
        stages[stage]=dict(updates=len(batches),plays=len(ds),trajectories=targets,rows=rows,physical_mse_yards2=total/(2*rows),
            seconds=time.monotonic()-started,batches_sha256=digest.hexdigest(),parameter_change_l2={k:v**.5 for k,v in delta.items()},
            first_batch_nonzero_gradient_blocks=sorted(grad_groups),lr=lr)
    unchanged={k:v for k,v in m.state_dict().items() if k not in params}
    assert all(torch.equal(v,ck['state_dict'][k]) for k,v in unchanged.items())
    dest=RUN/f'{arm}.pt';torch.save(dict(model='champion',state_dict=m.state_dict(),arm=arm,source_sha256=CK,protocol_sha256=PROTOCOL,
            schedule_sha256=receipt['schedule_sha256'],normalization=contract),dest)
    write_json(HERE/f'{arm}_fit.json',dict(arm=arm,stages=stages,weights_sha256=sha(dest),protocol_sha256=PROTOCOL,
        schedule_sha256=receipt['schedule_sha256'],initial_sha256=CK,normalization_sha256=contract['contract_sha256'],
        point_parameters=sum(p.numel() for p in params.values()),all_parameters=sum(p.numel() for p in m.parameters()),torch_threads=threads,
        wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),loader_cpu_seconds=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
        peak_parent_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        source_sha256={p.name:sha(p) for p in (HERE/'common.py',HERE/'train.py',HERE/'prepare.py')}))
    print(f'{arm} final EMA saved and hashed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('arm',choices=ARMS);parser.add_argument('--threads',type=int,default=8)
    a=parser.parse_args();train(a.arm,a.threads)
