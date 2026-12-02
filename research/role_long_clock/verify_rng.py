"""Confirm that omitting intermediate evaluation preserves all process RNG states on the historical path."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=HERE/'release/seed0';sys.path[:0]=[str(BASE/'scripts'),str(BASE/'src')]
import train_leading as trainer
import fit_leading_normalization as normalization


def states():
    return {name:hashlib.sha256(value).hexdigest() for name,value in [('python',pickle.dumps(random.getstate())),('numpy',pickle.dumps(np.random.get_state())),('torch',torch.get_rng_state().numpy().tobytes())]}


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='';torch.set_num_threads(2);trainer.set_seed(0)
    cached=ROOT/'data/cache/leading_reference/data.pkl';assert trainer.sha256(cached)==normalization.PINNED_CACHE_SHA256
    with cached.open('rb') as stream:cache=pickle.load(stream)
    reference,cfg=trainer._load_reference(normalization.SOURCE);norm=normalization.load_contract(BASE/'research/discovery_20261127_normalization.json',cache_sha256=normalization.PINNED_CACHE_SHA256)
    dataset=trainer.LeadingPlayDataset(normalization.apply_normalization(reference,norm),cfg,cache['training'].head(32),cache['data'])
    loader=torch.utils.data.DataLoader(dataset,batch_size=64,num_workers=2,collate_fn=trainer.leading_collate)
    model=trainer.make_model('discovery_role_decomposition',256,mode='role');prior=torch.get_rng_state();before=states()
    _,frame=trainer.evaluate(model,loader,dataset,torch.device('cpu'));real=states();torch.set_rng_state(prior)
    list(torch.utils.data.DataLoader((),num_workers=0));dummy=states();assert real==dummy and real['torch']!=before['torch'] and all(real[k]==before[k] for k in ('python','numpy'))
    print(json.dumps(dict(equal=True,plays=len(dataset),rows=len(frame),cohort='first 32 training plays only',before=before,after=real),indent=2))


if __name__=='__main__':main()
