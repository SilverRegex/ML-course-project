"""Three matched decoder-only passes, with one-way supervision on the early view."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from paired import ARMS, HERE, PROTOCOL, RUNTIME, decode_postrelease, manifest, origins, packed_mean, prepare, require


def losses(release, early, truth, teacher, mask, eligible, distill):
    direct_loss=(release[mask]-truth[mask]).square().mean()
    emask=mask[eligible, :early.shape[1]]
    early_valid=early[emask]
    early_truth=(early_valid-truth[eligible,:early.shape[1]][emask]).square().mean()
    if not distill:
        return .5*direct_loss+.5*early_truth
    later_target=teacher[eligible,:early.shape[1]][emask].detach()
    early_teacher=(early_valid-later_target).square().mean()
    return .5*direct_loss+.25*early_truth+.25*early_teacher


def fit_one(arm,b,source,checkpoint,output):
    start=time.monotonic()
    model=copy.deepcopy(source)
    for module in (model.pred_sequence_layer,model.head.model,model.head.head_mu):
        module.requires_grad_(True)
    trainable={k:v for k,v in model.named_parameters() if v.requires_grad}
    require(sum(v.numel() for v in trainable.values())==407362,'Wrong decoder scope')
    ema={k:v.detach().clone() for k,v in trainable.items()}
    opt=torch.optim.AdamW(trainable.values(),lr=.0001,weight_decay=.0001)
    offsets=np.r_[0,b.counts.cumsum()]
    history=[];updates=0
    for epoch in (121,122,123):
        order=np.random.default_rng(20261127+epoch).permutation(len(b.counts))
        full_rows=early_rows=0;loss_sum=0.
        for plays in order.reshape(-1,64):
            ix=np.concatenate([np.arange(offsets[j],offsets[j+1]) for j in plays])
            active=b.eligible[ix];ex=ix[active.numpy()]
            mask=torch.arange(48)[None,:]<b.horizon[ix,None]
            require(len(ex)>0 and b.horizon[ex].max()<=44,'No eligible earlier batch or unsupported horizon')
            opt.zero_grad(set_to_none=True)
            pred=packed_mean(model,torch.cat((b.states[ix],b.early_states[ex])),slice(None))
            release=decode_postrelease(pred[:len(ix)],0,b.anchor[ix],b.sign[ix],b.target_mean,b.target_std)
            early=decode_postrelease(pred[len(ix):],4,b.early_anchor[ex],b.sign[ex],b.target_mean,b.target_std)
            loss=losses(release,early,b.true_xy[ix],b.teacher_xy[ix],mask,active,arm=='release_teacher')
            require(torch.isfinite(loss),'Nonfinite physical objective')
            loss.backward();torch.nn.utils.clip_grad_norm_(trainable.values(),10.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                for k,v in trainable.items():ema[k].lerp_(v,.01)
            full_rows+=int(mask.sum());early_rows+=int(mask[active].sum());updates+=1;loss_sum+=float(loss.detach())
        require((full_rows,early_rows)==(498849,498777),'Missing training coordinates')
        history.append(dict(epoch=epoch,shuffle_sha256=hashlib.sha256(order.tobytes()).hexdigest(),rows=full_rows,
                            early_rows=early_rows,mean_batch_objective=loss_sum/196))
        print(f'{arm}: pass {epoch}, {updates} updates, {time.monotonic()-start:.1f}s',flush=True)
    with torch.no_grad():
        for k,v in trainable.items():v.copy_(ema[k])
    changed={k for k,v in model.state_dict().items() if not torch.equal(v,checkpoint['state_dict'][k])}
    require(changed==set(trainable) and updates==588,'Unexpected optimizer budget or changed tensors')
    path=output/(arm+'.pt')
    with path.open('xb') as stream:
        torch.save(dict(model='champion',state_dict=model.state_dict(),normalization=checkpoint['conditions']['normalization'],
                        training_arm=arm,source_sha256=origins.CHECKPOINT_SHA,protocol_sha256=PROTOCOL,updates=updates),stream)
    return dict(seconds=time.monotonic()-start,updates=updates,training=history,checkpoint_sha256=origins.file_hash(path),
                changed_tensors=sorted(changed),trainable_parameters=407362,total_parameters=sum(v.numel() for v in model.parameters()))


def main(output):
    require(os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU-only execution required')
    record=manifest();output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(0)
    checkpoint=origins.load_checkpoint(origins.CHECKPOINT)
    source=origins.ChampionModel().eval().requires_grad_(False);source.load_state_dict(checkpoint['state_dict'],strict=True)
    inputs,prep=prepare(record,checkpoint,source)
    print(json.dumps(prep),flush=True)
    fits={arm:fit_one(arm,inputs,source,checkpoint,output) for arm in ARMS}
    require(all(a['shuffle_sha256']==b['shuffle_sha256'] for a,b in zip(*(fits[arm]['training'] for arm in ARMS),strict=True)), 'Unmatched orders')
    payload=dict(protocol_sha256=PROTOCOL,checkpoint_sha256=origins.CHECKPOINT_SHA,extract_manifest_sha256=origins.file_hash(origins.OUTPUT/'manifest.json'),
                 original_training_commit=record['training_commit'],cache_sha256=record['cache_sha256'],normalization_sha256=record['normalization_sha256'],
                 training_inputs={k:v for k,v in record['artifacts'].items() if k.startswith('train')},preparation=prep,arms=fits,
                 code_sha256={str(path.relative_to(HERE.parents[1])):origins.file_hash(path) for path in
                              (HERE/'fit.py',HERE/'paired.py',Path(origins.__file__),HERE.parent/'decoder_adaptation/run.py')})
    (output/'fit.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=RUNTIME/'fit');main(p.parse_args().output)
