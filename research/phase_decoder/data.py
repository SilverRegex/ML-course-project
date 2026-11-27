"""Verified champion and chronological data. Extract frozen features once for both arms."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from model import ROOT, champion_features
sys.path.insert(0, str(ROOT/'scripts'))
from nfl_champion import ChampionModel
from nfl_leading_dataset import LeadingPlayDataset, leading_collate
from nfl_reference_predict import _load_reference
from evaluate_discovery_final import load_inputs
import fit_leading_normalization as norm

HERE = ROOT/'research/phase_decoder'
RUN = ROOT/'runtime/phase_decoder'
CHECKPOINT = ROOT/'runtime/role_priority/champion_huber_final.pt'
CK = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
PROTOCOL = '62d88e831f096ad81256b2f78cf9ec15cce3158c858c46c9303700c313b4304d'
ARCHIVE = ROOT/'runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet'
ARCHIVE_SHA = '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')


def source(split):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or sha(CHECKPOINT) != CK or sha(HERE/'protocol.md') != PROTOCOL:
        raise ValueError('CPU policy, checkpoint or predeclaration differs')
    ck = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if (ck['model'], ck['epoch'], ck['selection']) != ('champion', 120, 'fixed_final_pass'):
        raise ValueError('Wrong parent')
    cache, contract = load_inputs(ROOT/'data/cache/leading_reference', ck['conditions'], norm)
    train, dev = cache['training'], cache['validation']
    if (set(train.week) != set(range(1, 17)) or set(dev.week) != {17, 18} or
            len(train) != 12544 or len(dev) != 1559 or set(train.game_id) & set(dev.game_id)):
        raise ValueError('Unexpected chronological split')
    ref, cfg = _load_reference(norm.SOURCE)
    ds = LeadingPlayDataset(norm.apply_normalization(ref, contract), cfg, cache[split], cache['data'], train=False)
    model = ChampionModel().eval().requires_grad_(False)
    model.load_state_dict(ck['state_dict'], strict=True)
    return model, ds, ck['conditions'], contract


def loader(ds):
    return torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, collate_fn=leading_collate)


def extract():
    torch.set_num_threads(8)
    start = time.monotonic()
    model, ds, cond, contract = source('training')
    parts = {k: [] for k in ('features', 'error', 'length', 'plays')}
    rows = 0
    for i, b in enumerate(loader(ds)):
        f, mean, length = champion_features(model, b)
        req = b['requested_player_mask']
        valid = torch.arange(48)[None] < length[:, None]
        if (b['forecast_shift'].any() or not torch.equal(b['target_mask'][req], valid) or
                b['target_mask'][~req].any() or not torch.equal(b['index'],torch.arange(i*64, i*64+len(req)))):
            raise ValueError('Misaligned request or augmented play')
        err = ((b['target'][req] - mean) * b['target_std']).masked_fill(~valid[..., None], 0.)
        if not f.isfinite().all() or not err.isfinite().all():
            raise ValueError('Nonfinite feature or target')
        for k,v in [('features',f),('error',err),('length',length),('plays',b['index'][:,None].expand_as(req)[req])]:
            parts[k].append(v.numpy())
        rows += int(length.sum())
        if i % 20 == 0:
            print(f'training features: {i+1}/196 batches in {time.monotonic()-start:.1f}s',flush=True)
    arrays = {k: np.concatenate(v) for k,v in parts.items()}
    if rows != 498849 or len(np.unique(arrays['plays'])) != 12544 or len(arrays['length']) != 40981:
        raise ValueError('Incomplete training extraction')
    path = RUN/'training.npz'
    np.savez(path, **arrays)
    write_json(HERE/'extraction.json', dict(plays=len(ds), games=int(ds.frame.game_id.nunique()), rows=rows,
        trajectories=len(arrays['length']),weeks=sorted(map(int,ds.frame.week.unique())),protocol_sha256=PROTOCOL,
        checkpoint_sha256=CK,cache_sha256=cond['cache_sha256'],normalization_sha256=contract['contract_sha256'],
        features_sha256=sha(path),wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),
        worker_cpu_seconds=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print('Frozen training features ready.',flush=True)


if __name__=='__main__':
    extract()
