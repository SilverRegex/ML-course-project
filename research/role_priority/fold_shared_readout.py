"""Fold the shared yard-space linear correction into the champion's existing point head."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from train_leading import evaluate
from analyze_leading import KEYS, squared_errors, pooled_rmse
from evaluate_discovery_final import load_inputs, read_raw
import fit_leading_normalization as norm


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def materialize(args):
    torch.set_num_threads(8)
    if os.getenv('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():raise ValueError('Use CPU only and a fresh directory')
    evidence=json.loads((ROOT/'research/role_priority/frozen_result.json').read_bytes())
    weights=ROOT/'research/role_priority/frozen_coefficients.json'
    if sha(weights)!=evidence['coefficients_sha256'] or sha(args.checkpoint)!=evidence['base_checkpoint_sha256']:
        raise ValueError('Correction or source checkpoint changed')
    w=torch.tensor(json.loads(weights.read_bytes())['shared'],dtype=torch.float64)
    if tuple(w.shape)!=(2,33,2) or not torch.equal(w[0],w[1]):raise ValueError('Shared correction required')
    source=torch.load(args.checkpoint,weights_only=True,map_location='cpu');cond=source['conditions']
    if source['model']!='champion' or source['epoch']!=120 or source['selection']!='fixed_final_pass':raise ValueError('Invalid source identity')
    cache,contract=load_inputs(ROOT/'data/cache/leading_reference',cond,norm); ref,cfg=_load_reference(norm.SOURCE)
    ds=LeadingPlayDataset(norm.apply_normalization(ref,contract),cfg,cache['validation'],cache['data'])
    head=ChampionModel().eval();head.load_state_dict(source['state_dict']);point=head.head.head_mu[0]
    std=torch.tensor(ds.target_std,dtype=torch.float64); delta=w[0]/std
    with torch.no_grad():
        point.weight.copy_((point.weight.double()+delta[:-1].T[:,:,None]).float());point.bias.copy_((point.bias.double()+delta[-1]).float())
    state=head.state_dict(); changed=[n for n in state if not torch.equal(state[n],source['state_dict'][n])]
    if set(changed)!={'head.head_mu.0.weight','head.head_mu.0.bias'}:raise ValueError('Expected only final xy convolution parameters to change')
    args.output.mkdir(parents=True)
    dest=args.output/'model.pt';torch.save(dict(model='champion',state_dict=state,selection='train_only_shared_readout_after_fixed_pass',source_checkpoint_sha256=evidence['base_checkpoint_sha256'],coefficients_sha256=sha(weights),normalization=contract),dest)
    model=ChampionModel().eval();model.load_state_dict(torch.load(dest,map_location='cpu',weights_only=True)['state_dict'])
    loader=torch.utils.data.DataLoader(ds,batch_size=64,shuffle=False,num_workers=2,collate_fn=leading_collate)
    _,frame=evaluate(model,loader,ds,torch.device('cpu')); raw,raw_hashes=read_raw(ROOT/'data/raw/train',cache['validation'],cond['cache_manifest']['dataset_files'],False)
    for k in KEYS:frame[k]=frame[k].astype('int64')
    frame=frame.sort_values(KEYS).reset_index(drop=True)
    if (not frame[KEYS].equals(raw[KEYS]) or not np.array_equal(frame[['x','y']],raw[['x','y']]) or len(frame)!=62758
            or raw_hashes!=evidence['raw_hash']):raise ValueError('Baseline full development universe changed')
    y=raw[['x','y']].to_numpy();yp=frame[['pred_x','pred_y']].to_numpy();score=pooled_rmse(squared_errors(yp-y))
    if abs(score-evidence['scores']['shared'])>2e-6:raise ValueError('Folded prediction score differs from unfused calibration')
    report=dict(model='single unchanged champion inference graph',source_sha256=sha(args.checkpoint),training_rows=498849,development_rows=len(frame),seed=0,pass_number=120,
                modified_tensors=changed,parameter_count=sum(p.numel() for p in model.parameters()),score_rmse_yards=score,unfused_score_rmse_yards=evidence['scores']['shared'],
                folded_checkpoint_sha256=sha(dest),method='Training-only true-release ridge correction folded into the point head; fixed normalization. The 32-game development set is not independent confirmation.')
    (args.output/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);materialize(parser.parse_args())
