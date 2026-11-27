"""Fit the frozen shared linear correction to the Gaussian champion and replay its folded state."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'research/role_priority'), str(ROOT/'src'), str(ROOT/'scripts')]
import frozen_readout as frozen
import fit_leading_normalization as norm
from analyze_leading import KEYS, paired_game_bootstrap, pooled_rmse, squared_errors
from evaluate_discovery_final import load_inputs, read_raw
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate, reference_rows
from nfl_reference_predict import _load_reference

GAUSSIAN = ROOT/'runtime/weight_interpolation/champion_gaussian_final.pt'
HUBER_FOLDED = ROOT/'runtime/role_priority/folded_model/model.pt'
MODEL_HASH = '47b38b40dd9e846b0511098536053cfa253751ab9ae4a45d6b17b679cc30d84c'
PROTOCOL_HASH = '1a8ea34df34c849ab83a21ebca4d58faa156e0e0ecbb18b7e409e9bd41591a2c'
FROZEN_HASH = '9ce31ae8195195b7f340e3c043e200e417ac26029b84581118e778cc3cd774b3'
SOURCES = {'gaussian': ('champion_gaussian','8702a217465b87b11c6af2e21cf60dd883b328b5e1b31cb30a2a016a1b61ce61'),
           'huber': ('champion_temporal_huber',frozen.FORECAST)}
PRED = ['pred_x','pred_y']


def read_model(path):
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    model = ChampionModel().eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model, checkpoint


def loader(dataset):
    return torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2, collate_fn=leading_collate)


def observations(batch):
    if torch.count_nonzero(batch['forecast_shift']):
        raise ValueError('Every play must start at actual release')
    return {k:batch[k] for k in ('dynamic','static','player_mask')}


def mask_and_design(batch, mean, captured):
    if len(captured)!=1: raise ValueError('Expected exactly one observed decoder activation')
    z=captured.pop().reshape(*mean.shape[:2],32,48).permute(0,1,3,2)
    mask=batch['target_mask']
    expected=batch['requested_player_mask'][:,:,None] & (torch.arange(48)<batch['forecast_horizon'][:,None,None])
    if not torch.equal(mask,expected): raise ValueError('Supervision differs from request layout')
    return mask, np.pad(z[mask].double().numpy(),((0,0),(0,1)),constant_values=1.)


def fit(model, dataset, captured):
    xx=np.zeros((33,33));xy=np.zeros((33,2));exposures=0;start=time.monotonic()
    for step,batch in enumerate(loader(dataset),1):
        mean=model(observations(batch))['mean'];mask,x=mask_and_design(batch,mean,captured)
        y=(batch['target'][mask].double().numpy()-mean[mask].double().numpy())*dataset.target_std
        xx += x.T@x; xy += x.T@y; exposures+=len(x)
        if step%20==0 or step==196:
            print(f'Training statistics {step}/196 batches, {exposures} rows, {time.monotonic()-start:.1f}s',flush=True)
    if exposures!=498849 or xx[-1,-1]!=exposures:raise ValueError('Training supervision incomplete')
    w=frozen.solve(xx,xy)
    if w.shape!=(33,2) or not np.isfinite(w).all():raise ValueError('Invalid fit')
    return w


def keyed(frame,raw):
    frame=frame.copy()
    for k in KEYS: frame[k]=frame[k].astype('int64')
    frame=frame.sort_values(KEYS).reset_index(drop=True)
    if (not frame[KEYS].equals(raw[KEYS]) or not np.array_equal(frame[['x','y']],raw[['x','y']])
        or not np.array_equal(frame.week,raw.week) or not np.isfinite(frame[PRED]).all().all()):
        raise ValueError('Missing keys, raw-label mismatch or nonfinite forecast')
    return frame[PRED].to_numpy(dtype=np.float64)


@torch.inference_mode()
def run(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or frozen.sha(HERE/'protocol.md')!=PROTOCOL_HASH:
        raise ValueError('Require CPU and frozen protocol')
    if frozen.sha(GAUSSIAN)!=MODEL_HASH or frozen.sha(Path(frozen.__file__))!=FROZEN_HASH:
        raise ValueError('Gaussian checkpoint or ridge implementation changed')
    output.mkdir(exist_ok=False,parents=True); start=time.monotonic()
    torch.set_num_threads(8)
    native,ck=read_model(GAUSSIAN); cond=ck['conditions']; args=cond['arguments']
    if (ck['model'],ck['epoch'],ck['model_kind'],ck['selection'],args['loss'],args['seed'])!=('champion',120,'ema','fixed_final_pass','gaussian',0):
        raise ValueError('Unexpected source checkpoint')
    cache,contract=load_inputs(ROOT/'data/cache/leading_reference',cond,norm)
    ref,cfg=_load_reference(norm.SOURCE); ref=norm.apply_normalization(ref,contract)
    train=LeadingPlayDataset(ref,cfg,cache['training'],cache['data'],train=False)
    dev=LeadingPlayDataset(ref,cfg,cache['validation'],cache['data'],train=False)
    if (len(train),len(dev))!=(12544,1559) or set(train.frame.week)!=set(range(1,17)) or set(dev.frame.week)!={17,18} or set(train.frame.game_id)&set(dev.frame.game_id):
        raise ValueError('Unexpected splits')
    captured=[]; hook=native.head.head_mu.register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0]))
    w=fit(native,train,captured); coeff=output/'coefficients.json'; coeff.write_text(json.dumps(w.tolist(),allow_nan=False)+'\n')
    adjusted=ChampionModel().eval();adjusted.load_state_dict(ck['state_dict']);point=adjusted.head.head_mu[0]
    delta=torch.from_numpy(w/train.target_std)
    point.weight.copy_((point.weight.double()+delta[:-1].T[:,:,None]).float());point.bias.copy_((point.bias.double()+delta[-1]).float())
    dest=output/'model.pt';torch.save(dict(model='champion',state_dict=adjusted.state_dict(),normalization=contract,
        selection='train_only_shared_readout_after_fixed_pass',source_checkpoint_sha256=MODEL_HASH,coefficients_sha256=frozen.sha(coeff)),dest)
    folded,loaded=read_model(dest);changed=[k for k,v in ck['state_dict'].items() if not torch.equal(v,loaded['state_dict'][k])]
    if set(changed)!={'head.head_mu.0.weight','head.head_mu.0.bias'}:raise ValueError('Unexpected changed tensors')
    huber_receipt=json.loads((ROOT/'research/role_priority/folded_replay.json').read_text())
    if frozen.sha(HUBER_FOLDED)!=huber_receipt['folded_checkpoint_sha256']:raise ValueError('Wrong folded Huber checkpoint')
    huber,_=read_model(HUBER_FOLDED)
    print('Fit saved. Replaying reloaded Gaussian and calibrated Huber on raw development universe.',flush=True)
    outputs={k:[] for k in ('native_replay','explicit','folded_gaussian','folded_huber')}
    for step,batch in enumerate(loader(dev),1):
        obs=observations(batch); mean=native(obs)['mean'];mask,x=mask_and_design(batch,mean,captured)
        explicit=mean.double().numpy();explicit[mask.numpy()]+=x@w/dev.target_std
        values=(mean.numpy(),explicit,folded(obs)['mean'].numpy(),huber(obs)['mean'].numpy())
        for name,value in zip(outputs,values):outputs[name].extend(value)
        if step%8==0:print(f'Development replay {step}/25 batches',flush=True)
    hook.remove()
    raw,raw_hashes=read_raw(ROOT/'data/raw/train',dev.frame,cond['cache_manifest']['dataset_files'],False)
    if len(raw)!=62758 or raw.game_id.nunique()!=32:raise ValueError('Raw coverage mismatch')
    pred={k:keyed(reference_rows(dev,v),raw) for k,v in outputs.items()}
    for name,(folder,digest) in SOURCES.items():
        path=ROOT/'runtime/discovery_slices'/folder/'evaluation/final_predictions.parquet'
        if frozen.sha(path)!=digest:raise ValueError('Native forecast hash mismatch')
        pred[name]=keyed(pd.read_parquet(path),raw)
    y=raw[['x','y']].to_numpy(); errors={k:squared_errors(v-y) for k,v in pred.items()};scores={k:pooled_rmse(e) for k,e in errors.items()}
    for name,expected in [('gaussian',.4798731279591866),('huber',.47903334227097266)]:
        if abs(scores[name]-expected)>1e-12:raise ValueError('Pinned native score mismatch')
    parity={a:float(np.max(abs(pred[a]-pred[b]))) for a,b in [('native_replay','gaussian'),('explicit','folded_gaussian')]}
    if max(parity.values())>2e-4 or abs(scores['explicit']-scores['folded_gaussian'])>2e-6 or abs(scores['native_replay']-scores['gaussian'])>2e-6 or abs(scores['folded_huber']-huber_receipt['score_rmse_yards'])>2e-6:
        raise ValueError(f'Physical replay parity failure: {parity}, {scores}')
    table=raw.copy()
    for name,arr in pred.items():table[[name+'_x',name+'_y']]=arr
    predfile=output/'predictions.parquet';table.to_parquet(predfile,index=False)
    groups=pd.DataFrame(dict(game_id=raw.game_id,n=1,**errors)).groupby('game_id').sum()
    groups.to_csv(output/'games.csv',float_format='%.17g'); comparisons={}
    for baseline in ('gaussian','huber','folded_huber'):
        stats=paired_game_bootstrap(errors['folded_gaussian'],errors[baseline],raw.game_id,resamples=2000,seed=0)
        stats['game_wins']=int((groups[baseline]>groups.folded_gaussian).sum());stats['game_ties']=int((groups[baseline]==groups.folded_gaussian).sum()); comparisons[baseline]=stats
    draw=np.random.default_rng(0).integers(0,len(groups),size=(2000,len(groups))); denom=2*groups.n.to_numpy()[draw].sum(1)
    boot={k:np.sqrt(groups[k].to_numpy()[draw].sum(1)/denom) for k in ('gaussian','folded_gaussian','huber','folded_huber')}
    bootstrap_difference=(boot['gaussian']-boot['folded_gaussian'])-(boot['huber']-boot['folded_huber'])
    transfer_difference=(scores['gaussian']-scores['folded_gaussian'])-(scores['huber']-scores['folded_huber'])
    report=dict(protocol_sha256=PROTOCOL_HASH,script_sha256=frozen.sha(Path(__file__)),frozen_solve_source_sha256=FROZEN_HASH,
                training_plays=len(train),training_player_frames=498849,development_plays=len(dev),development_games=32,development_player_frames=len(raw),
                training_seed=0,ema_pass=120,readout_input_channels=32,ridge_fraction=.01,extraction_mode='CPU float32 eval, true release, augmentation disabled',
                cpu_threads=8,batch_size=64,loader_workers=2,parameter_count=sum(p.numel() for p in folded.parameters()),modified_tensors=changed,
                input_hashes=dict(source_gaussian=MODEL_HASH,source_folded_huber=frozen.sha(HUBER_FOLDED),cache=cond['cache_sha256'],normalization=contract['contract_sha256'],
                                  native_forecasts={k:v[1] for k,v in SOURCES.items()},raw_labels=raw_hashes),
                artifact_hashes={p.name:frozen.sha(p) for p in (dest,coeff,predfile,output/'games.csv')},
                max_coordinate_parity_difference_yards=parity,scores_rmse_yards=scores,paired_gains_over_references=comparisons,
                gaussian_gain_minus_huber_gain_yards=transfer_difference,gaussian_gain_minus_huber_gain_ci95=np.quantile(bootstrap_difference,[.025,.975]).tolist(),
                screen_threshold_yards=scores['huber']-.005,elapsed_seconds=time.monotonic()-start)
    (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(scores),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'runtime/gaussian_readout/fit');run(p.parse_args().output)
