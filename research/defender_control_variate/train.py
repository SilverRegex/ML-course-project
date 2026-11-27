"""Matched true-release decoder fits with one same-play receiver error adjustment."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'runtime/defender_control_variate'
sys.path.insert(0,str(ROOT/'research/decoder_adaptation'))
from run import (CK, ChampionModel, LeadingPlayDataset, PairedDataset, _load_reference, context, evaluate,
                 leading_collate, load_inputs, norm, packed_mean, sha)
from nfl_exploration_common import request_mask

PROTOCOL = '6df1bfa656a05e814b0237d6d4e5c452851d196163ae8ac194ba02dd98dc4cb3'
CONTROL_RECEIPT = '4e05cea96c87a80c3f874a988ff16b61d276fdd0f17136e4ff25d4e241e8e048'
REFERENCE_RUN = '0646b5d0a0eeca2557f4a1e778d63e508486d030245fbe1e707fda82164a8b31'
CONTROL = ROOT/'runtime/decoder_adaptation/true'
SOURCE = ROOT/'runtime/role_priority/champion_huber_final.pt'
OBS = ('dynamic','static','player_mask')


def require(condition,text):
    if not condition:
        raise ValueError(text)


def receipt():
    require(sha(HERE/'protocol.md')==PROTOCOL and sha(ROOT/'research/decoder_adaptation/run.py')==REFERENCE_RUN,'Protocol or shared trainer changed')
    require(sha(CONTROL/'result.json')==sha(ROOT/'research/decoder_adaptation/receipts/true.json')==CONTROL_RECEIPT,'Control receipt changed')
    ref = json.loads((CONTROL/'result.json').read_bytes())
    require(ref['source_sha256']==sha(SOURCE)==CK and ref['model_sha256']==sha(CONTROL/'model.pt')
            and ref['prediction_sha256']==sha(CONTROL/'predictions.parquet') and ref['arm']=='true' and ref['optimizer_updates']==588,'Control identity')
    return ref


def roles_and_mask(b):
    require(b['forecast_shift'].eq(0).all(),'True-release origin required')
    valid = request_mask(b,48)
    require(torch.equal(valid,b['target_mask']),'Labels must cover the identical requested frames')
    selected = valid.any(-1)
    roles = b['static'][:,:,:4]
    receiver = selected & roles[:,:,1].eq(1)
    defenders = selected & roles[:,:,0].eq(1)
    require(receiver.sum(1).eq(1).all() and roles[selected].sum(-1).eq(1).all()
            and torch.equal(receiver|defenders,selected),'Need a unique requested targeted receiver and known scoring roles')
    return selected,valid,receiver,defenders


@torch.no_grad()
def yard_adjustment(target, std, valid, receiver, defenders, frozen_rx):
    """Return the term to ADD to prediction-minus-label error, in valid packed row order."""
    require(not frozen_rx.requires_grad and frozen_rx.shape==target[receiver].shape,'Detached per-play receiver forecast required')
    rx_valid = valid[receiver]
    require((~valid | rx_valid[:,None,:]).all(),'Defender frame without receiver label')
    rx_error = torch.where(rx_valid[:,:,None],(target[receiver]-frozen_rx)*std,0.)
    play,player,frame = valid.nonzero(as_tuple=True)
    return torch.where(defenders[play,player,None], .35*rx_error[play,frame], 0.)


class DecoderFit:
    def __init__(self,teacher):
        self.model = copy.deepcopy(teacher)
        for block in (self.model.pred_sequence_layer,self.model.head.model,self.model.head.head_mu):
            block.requires_grad_(True)
        self.params = {k:v for k,v in self.model.named_parameters() if v.requires_grad}
        self.ema = {k:v.detach().clone() for k,v in self.params.items()}
        self.opt = torch.optim.AdamW(self.params.values(),lr=.0001,weight_decay=.0001)

    def update(self,state,selected,valid,b,adjustment=None):
        self.opt.zero_grad(set_to_none=True)
        mean = packed_mean(self.model,state,selected)
        mask = valid[selected]
        error = (mean[mask]-b['target'][selected][mask])*b['target_std']
        if adjustment is not None:
            error = error + adjustment
        loss = error.square().mean()
        require(torch.isfinite(loss),'Nonfinite physical MSE')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params.values(),10.,error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            for k,p in self.params.items():
                self.ema[k].lerp_(p,.01)
        return float(error.detach().square().sum())

    def final_state(self):
        with torch.no_grad():
            for k,p in self.params.items():
                p.copy_(self.ema[k])
        return self.model.state_dict()


def write_json(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def fit(output):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Hide CUDA for this experiment')
    ref = receipt()
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8);torch.manual_seed(0);torch.use_deterministic_algorithms(True)
    ck = torch.load(SOURCE,map_location='cpu',weights_only=True)
    c = ck['conditions']
    cache,contract = load_inputs(ROOT/'data/cache/leading_reference',c,norm)
    source,cfg = _load_reference(norm.SOURCE)
    source = norm.apply_normalization(source,contract)
    ds = PairedDataset(source,cfg,cache['training'],cache['data'],train=True,seed=0,actual_origin=True)
    require(len(ds)==12544 and set(cache['training'].week)==set(range(1,17)),'Training split mismatch')
    teacher = ChampionModel().eval();teacher.load_state_dict(ck['state_dict']);teacher.requires_grad_(False)
    adjusted,control = DecoderFit(teacher),DecoderFit(teacher)
    require(sum(p.numel() for p in adjusted.params.values())==ref['trainable_parameters']==407362,'Wrong decoder size')
    history,parity = [],[]
    updates = 0
    started = time.monotonic()
    for epoch,comparator in zip((121,122,123),ref['training'],strict=True):
        ds.epoch = epoch
        order = np.random.default_rng(20261127+epoch).permutation(len(ds))
        loader = torch.utils.data.DataLoader(ds,batch_size=64,sampler=order.tolist(),num_workers=2,collate_fn=leading_collate)
        hashes = {k:hashlib.sha256() for k in ('candidate_shift','actual_shift','field_axes_rounded')}
        shifts = rows = def_rows = 0
        sse = {'adjusted':0.,'control':0.}
        for it,b in enumerate(loader):
            require(np.array_equal(b['index'].numpy(),order[it*64:(it+1)*64]),'Batch order differs')
            for k,n in (('candidate_shift','candidate_shift'),('actual_shift','forecast_shift')):
                hashes[k].update(b[n].numpy().tobytes())
            hashes['field_axes_rounded'].update(b['field_axes'].numpy().round(5).tobytes())
            shifts += int(b['candidate_shift'].gt(0).sum())
            selected,valid,receiver,defenders = roles_and_mask(b)
            observations = {k:b[k] for k in OBS}
            state = context(teacher,observations)
            with torch.no_grad():
                frozen_rx = packed_mean(teacher,state,receiver)
                if it==0:
                    full_rx = teacher(observations)['mean'][receiver]
                    delta = float((full_rx-frozen_rx).abs().max())
                    require(delta<=1e-5,'Packed frozen receiver differs from full frozen champion')
                    parity.append(delta)
            correction = yard_adjustment(b['target'],b['target_std'],valid,receiver,defenders,frozen_rx)
            sse['control'] += control.update(state,selected,valid,b)
            sse['adjusted'] += adjusted.update(state,selected,valid,b,correction)
            rows += int(valid.sum());def_rows += int(valid[defenders].sum());updates += 1
            if (it+1)%50==0:
                print(f'Pass {epoch}, batch {it+1}/{len(loader)}, elapsed {time.monotonic()-started:.1f}s',flush=True)
        identity = dict(pass_number=epoch,order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                        candidate_positives=shifts,target_rows=rows,**{k+'_sha256':h.hexdigest() for k,h in hashes.items()})
        require(all(v==comparator[k] for k,v in identity.items()),f'Archived pass {epoch} does not match')
        history.append(dict(**identity,defender_rows=def_rows,receiver_rows=rows-def_rows,
                            physical_training_mse={k:v/(2*rows) for k,v in sse.items()},archived_mse=comparator['train_coordinate_mse']))
        print(f'Pass {epoch} complete, verified {rows} rows and all control exposure hashes',flush=True)
    elapsed = time.monotonic()-started
    archive = torch.load(CONTROL/'model.pt',weights_only=True,map_location='cpu')['state_dict']
    matched = control.final_state(); state = adjusted.final_state()
    require(archive.keys()==matched.keys()==state.keys() and updates==588,'State schema or update count')
    unmatched = [k for k,v in matched.items() if not torch.equal(v,archive[k])]
    changed = sorted(k for k,v in state.items() if not torch.equal(v,ck['state_dict'][k]))
    require(changed==ref['changed_tensors'] and all(torch.equal(v,ck['state_dict'][k]) for k,v in teacher.state_dict().items()),
            'Updated frozen tensors or teacher changed')
    def save(name,weights):
        path = output/(name+'.pt')
        with path.open('xb') as f:
            torch.save(dict(model='champion',state_dict=weights,normalization=contract,source_sha256=CK,protocol_sha256=PROTOCOL,
                            training_arm=name,receiver_adjustment=.35 if name=='adjusted' else 0.,updates=updates),f)
        return sha(path)
    candidate_sha = save('adjusted',state)
    matched_sha = save('control',matched) if unmatched else ref['model_sha256']
    report = dict(protocol_sha256=PROTOCOL,script_sha256=sha(Path(__file__)),reference_runner_sha256=REFERENCE_RUN,
                  reference_training_runner_sha256=ref['script_sha256'],control_receipt_sha256=CONTROL_RECEIPT,source_sha256=CK,
                  control_sha256=matched_sha,adjusted_sha256=candidate_sha,exact_control=not unmatched,control_differing_tensors=unmatched,
                  control_max_tensor_delta=max((float((matched[k]-archive[k]).abs().max()) for k in unmatched),default=0.),
                  packed_receiver_max_abs_difference_per_pass=parity,updates=updates,parameters=ref['total_parameters'],
                  trainable_parameters=ref['trainable_parameters'],changed_tensors=changed,training=history,
                  training_loop_seconds=elapsed,threads=8,batch_size=64)
    write_json(output/'fit.json',report)
    print(f'Finished {updates} updates, exact control = {not unmatched}, candidate SHA-256 {candidate_sha}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=RUNTIME/'fit')
    fit(p.parse_args().output)
