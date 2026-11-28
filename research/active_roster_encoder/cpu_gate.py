"""Bounded CPU training, fixed-pass EMA serialization, and original-CSV replay."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), str(ROOT/'src')]
import evaluate_discovery_final as raw_eval
import fit_leading_normalization as normalization
import train_leading as trainer
from nfl_active_roster import ActiveRosterChampion
from research.role_corridor_energy import release_data

PROTOCOL = 'd7397baca3b42f1eea2cde66916ce95632be7cf6e8f4cf7357f407186be7d77b'
CACHE_SHA = '755699f90f1b62e38429cbd6e354b739fcdd47ce311af89062318cfce372b5dd'
NORM_SHA = 'cc08c0d2e8b077ce40793cb8ff8ad2ca22f1ce0c32e56142cb6e6ed7edf90aaf'
KEYS = raw_eval.KEYS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def raw_inputs(validation, files, contract):
    hashes = {item['path']: item['sha256'] for item in files}
    scenes = []
    for week, group in validation.astype({'game_id':'int64','play_id':'int64'}).groupby('week'):
        raw = release_data.raw_table('input', week, group, hashes)
        scenes.extend(release_data.observed_plays(raw, group))
    encoded = [release_data.serving.encode(play, contract) for _, _, play in scenes]
    return scenes, {key:torch.cat([entry[key] for entry in encoded]) for key in ('dynamic','static','player_mask')}


@torch.inference_mode()
def raw_replay(model, scenes, inputs, mean, std):
    forecasts = model(inputs)['mean'].double().numpy()
    parts = []
    for forecast, (game, play_id, play) in zip(forecasts, scenes, strict=True):
        count, horizon = play.targets, play.horizon
        xy = play.release[:count,None] + (-1 if play.left else 1)*(forecast[:count,:horizon]*std + mean)
        parts.append(pd.DataFrame(dict(game_id=game, play_id=play_id, nfl_id=np.repeat(play.ids[:count], horizon),
            frame_id=np.tile(np.arange(1,horizon+1),count), pred_x=xy[:,:,0].ravel(), pred_y=xy[:,:,1].ravel())))
    return pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)


def fit(job, cache, reference, config, raw, scenes, inputs, out):
    seed, layout = job['seed'], job['controls']['layout']
    trainer.set_seed(seed)
    train = trainer.LeadingPlayDataset(reference, config, cache['training'].head(128), cache['data'], train=True, seed=seed)
    val = trainer.LeadingPlayDataset(reference, config, cache['validation'].head(32), cache['data'])
    options = dict(batch_size=64, num_workers=0, collate_fn=trainer.leading_collate)
    train_loader = DataLoader(train, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(seed), **options)
    val_loader = DataLoader(val, shuffle=False, **options)
    model = ActiveRosterChampion(hidden_dim=job['hidden_dim'], layout=layout)
    initial = state_hash(model)
    optimizer = torch.optim.RAdam(model.parameters(), lr=job['learning_rate'], weight_decay=job['weight_decay'],
                                  decoupled_weight_decay=True)
    ema = trainer.ReferenceEma(model, decay=.9)
    augmentation, losses, epochs, real_rows = hashlib.sha256(), [], [], []
    for epoch in (1, 2):
        trainer.set_training_pass(train, epoch)
        model.train()
        scaler = trainer.pass_grad_scaler('radam', 'cpu', 'float32')
        for batch in train_loader:
            for name in ('index', 'dynamic', 'static', 'player_mask', 'target_mask', 'target', 'auxiliary_target'):
                augmentation.update(batch[name].numpy().tobytes())
            real_rows.append(int(batch['player_mask'].sum()))
            optimizer.zero_grad(set_to_none=True)
            losses_here = trainer.compute_training_objective(model, batch, family=job['model'], kind=job['loss'], precision='float32')
            scaler.scale(losses_here['loss']).backward()
            norm, skipped = trainer.apply_optimizer_update(model, optimizer, scaler, optimizer_kind='radam',
                                         device='cpu', precision='float32', clip_norm=200., ema=ema)
            require(not skipped and torch.isfinite(norm), 'Invalid requested optimizer update')
            losses.append({k: float(v.detach()) for k,v in losses_here.items()})
        score, _ = trainer.evaluate(ema.module, val_loader, val, torch.device('cpu'))
        epochs.append(score)
        print(job['name'], 'pass', epoch, 'EMA RMSE', score, flush=True)
    require(ema.updates == len(losses) == 4 and state_hash(ema.module) != state_hash(model), 'Wrong fixed-pass EMA')
    serialized = io.BytesIO()
    torch.save(dict(model_kind='ema', epoch=2, updates=4, state_dict=ema.module.state_dict()), serialized)
    serialized.seek(0)
    payload = torch.load(serialized, map_location='cpu', weights_only=True)
    restored = ActiveRosterChampion(layout=layout, hidden_dim=job['hidden_dim']).eval()
    restored.load_state_dict(payload['state_dict'], strict=True)
    require(state_hash(restored) == state_hash(ema.module), 'Restored EMA differs')
    frozen_score, predictions = trainer.evaluate(restored, val_loader, val, torch.device('cpu'))
    aligned, raw_score = raw_eval.score_raw(predictions, raw, frozen_score, epochs[-1])
    obs = raw_replay(restored, scenes, inputs, val.target_mean, val.target_std)
    require(len(obs) == len(raw) == 1205 and obs[KEYS].equals(raw[KEYS]), 'Raw observation-derived request keys differ')
    coord = ['pred_x','pred_y']
    delta = float(np.max(np.abs(obs[coord].to_numpy() - aligned[coord].to_numpy())))
    independent = float(np.sqrt(np.mean((obs[coord].to_numpy() - raw[['x','y']].to_numpy())**2)))
    require(delta < 2e-4 and abs(independent - epochs[-1]) <= 2e-6, 'Raw-input score disagrees')
    path = out / (job['name'] + '.parquet')
    obs.to_parquet(path,index=False)
    return dict(seed=seed, layout=layout, parameters=sum(p.numel() for p in model.parameters()),
                initial_state=initial, final_ema_state=state_hash(restored), augmentation_sha256=augmentation.hexdigest(),
                real_player_rows_by_batch=real_rows, physical_slots_per_batch=64*22,
                training_plays=len(train), validation_plays=len(val), fixed_pass=2, optimizer_updates=4,
                ema_updates=ema.updates, losses=losses, pass_ema_rmse_yards=epochs, raw_key_rows=len(obs),
                raw_key_rmse_yards=raw_score, raw_input_rmse_yards=independent,
                max_raw_input_coordinate_difference_yards=delta, predictions_sha256=raw_eval.file_hash(path))


def run(out):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA for the CPU gate')
    require(out.resolve().is_relative_to(HERE) and not out.exists(), 'Use a fresh gate directory inside this study')
    out.mkdir()
    require(raw_eval.file_hash(HERE/'protocol.md') == PROTOCOL, 'Protocol differs')
    plan = json.loads((HERE/'training_plan.json').read_bytes())['jobs']
    require([(j['seed'], j['controls']['layout']) for j in plan] == [(s,m) for s in (0,1) for m in ('padded','packed')], 'Unmatched full plan')
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    directory = ROOT/'data/cache/leading_reference'
    manifest = json.loads((directory/'manifest.json').read_bytes())
    contract = normalization.load_contract(ROOT/plan[0]['normalization'], cache_sha256=CACHE_SHA)
    require(contract['contract_sha256'] == NORM_SHA, 'Wrong training normalization')
    cache, contract = raw_eval.load_inputs(directory, dict(cache_manifest=manifest, cache_sha256=CACHE_SHA, normalization=contract), normalization)
    reference, config = trainer._load_reference(normalization.SOURCE)
    reference = normalization.apply_normalization(reference, contract)
    validation = cache['validation'].head(32)
    raw, hashes = raw_eval.read_raw(ROOT/'data/raw/train', validation, manifest['dataset_files'], True)
    scenes, inputs = raw_inputs(validation, manifest['dataset_files'], contract)
    jobs = [fit(job,cache,reference,config,raw,scenes,inputs,out) for job in plan]
    for padded, packed in zip(jobs[::2],jobs[1::2],strict=True):
        for name in ('initial_state','augmentation_sha256','parameters','real_player_rows_by_batch'):
            require(padded[name] == packed[name], 'Paired setup diverged at '+name)
    sources = ['scripts/train_leading.py','scripts/train_champion_reference.py','scripts/evaluate_discovery_final.py',
               'scripts/fit_leading_normalization.py','src/nfl_leading_dataset.py','src/nfl_champion.py','src/nfl_losses.py',
               'research/role_corridor_energy/release_data.py','research/role_corridor_serving/predictor.py',
               'research/active_roster_encoder/cpu_gate.py','src/nfl_active_roster.py']
    record = dict(protocol_sha256=PROTOCOL, plan_sha256=raw_eval.file_hash(HERE/'training_plan.json'),
                  sources={name:raw_eval.file_hash(ROOT/name) for name in sources}, cache_sha256=CACHE_SHA,
                  normalization_contract_sha256=NORM_SHA, raw_labels=hashes, backend='cpu', threads=3,
                  torch_version=torch.__version__, seconds=time.monotonic()-start, jobs=jobs)
    (out/'receipt.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'cpu')
    run(parser.parse_args().out)
