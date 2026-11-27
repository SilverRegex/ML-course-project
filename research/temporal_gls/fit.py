"""Fit paired point decoders on identical augmented release examples."""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

from temporal import HERE, ROOT, PROTOCOL, RUNTIME, TemporalLoss, digest, training_matrices
sys.path.insert(0,str(ROOT/'research/defender_control_variate'))
from train import (CK, CONTROL, SOURCE, DecoderFit, PairedDataset, ChampionModel, context,
                   leading_collate, load_inputs, norm, packed_mean, roles_and_mask, _load_reference)


def require(ok, reason):
    if not ok: raise ValueError(reason)


def save_json(path, record):
    with path.open('x') as f:
        json.dump(record,f,indent=2,allow_nan=False);f.write('\n')


def fit():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Run CPU only with CUDA hidden')
    require(digest(HERE/'protocol.md')==PROTOCOL and digest(SOURCE)==CK,'Protocol or source mismatch')
    expected=json.loads((CONTROL/'result.json').read_text())
    require(digest(CONTROL/'result.json')=='4e05cea96c87a80c3f874a988ff16b61d276fdd0f17136e4ff25d4e241e8e048','Archived control receipt mismatch')
    require(digest(CONTROL/'model.pt')==expected['model_sha256'],'Control state mismatch')
    torch.set_num_threads(8);torch.random.default_generator.manual_seed(0);torch.use_deterministic_algorithms(True)
    output=RUNTIME/'fit';output.mkdir(exist_ok=False)
    start=time.monotonic();matrices,correlation=training_matrices(); objective=TemporalLoss(matrices)
    save_json(output/'correlation.json',correlation)
    print('Frozen training-only matrices:',{k:v['rows'] for k,v in correlation['roles'].items()},flush=True)
    source=torch.load(SOURCE,map_location='cpu',weights_only=True)
    cache,contract=load_inputs(ROOT/'data/cache/leading_reference',source['conditions'],norm)
    reference,config=_load_reference(norm.SOURCE)
    train=PairedDataset(norm.apply_normalization(reference,contract),config,cache['training'],cache['data'],train=True,seed=0,actual_origin=True)
    require(len(train)==12544 and set(train.frame.week)==set(range(1,17)),'Train split mismatch')
    base=ChampionModel().eval().requires_grad_(False);base.load_state_dict(source['state_dict'])
    mse,gls=DecoderFit(base),DecoderFit(base)
    require(sum(p.numel() for p in gls.params.values())==expected['trainable_parameters']==407362,'Decoder parameter count')
    history=[];updates=0; parity=None
    for epoch,ref in zip((121,122,123),expected['training'],strict=True):
        train.epoch=epoch;order=np.random.default_rng(20261127+epoch).permutation(len(train))
        loader=torch.utils.data.DataLoader(train,batch_size=64,sampler=order.tolist(),num_workers=2,collate_fn=leading_collate)
        draws={k:hashlib.sha256() for k in ('candidate_shift','actual_shift','field_axes_rounded')}
        rows=defenders=positive=0;control_sse=gls_sse=gls_sum=0.
        for step,b in enumerate(loader):
            require(np.array_equal(b['index'].numpy(),order[step*64:(step+1)*64]),'Order mismatch')
            draws['candidate_shift'].update(b['candidate_shift'].numpy().tobytes());draws['actual_shift'].update(b['forecast_shift'].numpy().tobytes());draws['field_axes_rounded'].update(b['field_axes'].numpy().round(5).tobytes())
            positive+=int((b['candidate_shift']>0).sum())
            selected,valid,receiver,defense=roles_and_mask(b)
            observations={k:b[k] for k in ('dynamic','static','player_mask')};state=context(base,observations)
            gls.opt.zero_grad(set_to_none=True);mean=packed_mean(gls.model,state,selected)
            if parity is None:
                with torch.no_grad():parity=float((mean.detach()-base(observations)['mean'][selected]).abs().max())
                require(parity<1e-5,'Packed head mismatch')
            loss,sse=objective(mean,b['target'][selected],b['target_std'],valid[selected],receiver[selected].long())
            require(torch.isfinite(loss),'Nonfinite temporal GLS loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(gls.params.values(),10.,error_if_nonfinite=True);gls.opt.step()
            with torch.no_grad():
                for k,v in gls.params.items():gls.ema[k].lerp_(v,.01)
            control_sse+=mse.update(state,selected,valid,b)
            n=int(valid.sum());rows+=n;defenders+=int(valid[defense].sum());updates+=1
            gls_sse+=float(sse);gls_sum+=2*n*loss.detach().item()
            if (step+1)%40==0:print(f'Pass {epoch}, batch {step+1}/196, both arms {updates}/588, elapsed {time.monotonic()-start:.1f}s',flush=True)
        stamp=dict(pass_number=epoch,order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),candidate_positives=positive,target_rows=rows,
                   **{k+'_sha256':v.hexdigest() for k,v in draws.items()})
        require(all(ref[k]==v for k,v in stamp.items()),'Control draw or exposure mismatch')
        history.append(dict(**stamp,defender_rows=defenders,control_mse=control_sse/(2*rows),gls_mse=gls_sse/(2*rows),gls_objective=gls_sum/(2*rows)))
        print('Completed pass',epoch,history[-1]['control_mse'],history[-1]['gls_mse'],flush=True)
    archive=torch.load(CONTROL/'model.pt',weights_only=True,map_location='cpu')['state_dict']
    hashes={}; states={k:arm.final_state() for k,arm in [('gls',gls),('mse',mse)]}
    exact=all(torch.equal(v,archive[k]) for k,v in states['mse'].items());require(updates==588,'Incomplete budget')
    for name,state in states.items():
        require(sorted(k for k,v in state.items() if not torch.equal(v,source['state_dict'][k]))==expected['changed_tensors'],'Wrong final parameters')
        path=output/(name+'.pt');torch.save(dict(model='champion',state_dict=state,source_sha256=CK,normalization=contract,protocol_sha256=PROTOCOL,arm=name,updates=updates),path);hashes[name]=digest(path)
    save_json(output/'training.json',dict(protocol_sha256=PROTOCOL,source_sha256=CK,matrices_sha256=correlation['matrices_sha256'],updates_per_arm=updates,trainable=407362,total_parameters=sum(v.numel() for v in base.parameters()),
                        identical_control_state_to_archive=exact,packed_parity_yards_normalized=parity,epochs=history,model_sha256=hashes,seconds=time.monotonic()-start,
                        implementation_sha256={str(p.relative_to(ROOT)):digest(p) for p in [HERE/'fit.py',HERE/'temporal.py',ROOT/'research/defender_control_variate/train.py',ROOT/'research/decoder_adaptation/run.py']}))
    print(f'Saved final states; archived MSE bitwise parity {exact}',flush=True)

if __name__=='__main__':fit()
