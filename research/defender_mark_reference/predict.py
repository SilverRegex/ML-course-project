"""Generate game-excluded forecasts without reading outcome files."""
import argparse
from dataclasses import replace
from pathlib import Path
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet  # load the writer before restricting filesystem reads
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts')]
from nfl_champion import ChampionModel
from nfl_training_state import load_training_state
from research.role_corridor_energy import release_data as rd
from research.energy_seed_mean.evaluate import check, sha, read, dump
from research.seed_objective_ensemble.replay import seal

HERE = Path(__file__).resolve().parent
TEACHERS = ROOT / 'runtime/crossfit_full_cpu/fb16361988e0af7ea97ee9762605780b62ce3df5'
PLAN = ROOT / 'research/crossfit_champion/game_folds.json'
MERGE = ROOT / 'research/crossfit_champion/production_merge.json'
PROTOCOL = 'd8b97114d3ce4e3a98231c81a8a123f9c95ef60f8968e17ed47203e3fd67a2f6'
KEY = rd.KEYS


def roles_for_defenders(play):
    """Return focal-slot -> (closest, next closest); slots refer to the original roster."""
    receiver, = np.flatnonzero(play.roles == 'Targeted Receiver')
    others = np.flatnonzero(play.roles == 'Other Route Runner')
    xy = play.motion[:, -10:, :2].astype(np.float64)
    result = {}
    for focal in np.flatnonzero(play.roles[:play.targets] == 'Defensive Coverage'):
        if not len(others):
            continue
        gap = np.linalg.norm(xy - xy[focal], axis=2).mean(axis=1)
        order = others[np.lexsort((play.ids[others], gap[others]))]
        if gap[order[0]] + 2 <= gap[receiver]:
            result[focal] = (order[0], order[min(1, len(order) - 1)])
    return result


def change_reference(play, slot):
    real, = np.flatnonzero(play.roles == 'Targeted Receiver')
    check(play.roles[slot] == 'Other Route Runner', 'Reference must be an observed alternative runner')
    roles = play.roles.copy()
    roles[real], roles[slot] = roles[slot], roles[real]
    return replace(play, roles=roles)


def load_teachers():
    check(sha(PLAN) == 'a93ea6e07364c84bf9467e1031dcbca3880ec9779c293275068c5e4968d603d2'
          and sha(MERGE) == 'a9f686406eafc74c283803480114ba61e6ed07cec9746d14690dcf6d5a98428d', 'Changed source folds')
    models, assignments = {}, {}
    for fold, rec in zip(read(PLAN)['folds'], read(MERGE)['fold_receipts'], strict=True):
        n = fold['fold']; folder = TEACHERS / f'fold_{n}'; ptr = folder / 'training_state/latest.json'
        check(rec['fold'] == n and read(ptr)['sha256'] == rec['state_sha256'] and not set(fold['held_out_games']) & set(fold['training_games']), 'Wrong teacher')
        ident = read(folder / 'identity.json'); contract = read(folder / 'normalization.json')
        check(contract == read(ROOT / f'research/crossfit_champion/normalization/fold_{n}.json') and contract['contract_sha256'] == rec['normalization_sha256'], 'Wrong fold scale')
        state = load_training_state(ptr, ident)
        check(state['completed_pass'] == 120 and state['ema']['updates'] == rec['ema_updates'], 'Wrong final-pass EMA')
        m = ChampionModel().cpu().eval().requires_grad_(False); m.load_state_dict(state['ema']['state'], strict=True)
        models[n] = m, contract
        for game in fold['held_out_games']:
            check(game not in assignments, 'Repeated held game'); assignments[game] = n
    check(len(assignments) == 240, 'Missing games'); return models, assignments


@torch.inference_mode()
def evaluate_chunk(chunk, model, norm):
    assignments = [roles_for_defenders(p) for _, _, p in chunk]
    # Cache each distinct scene once; selecting a different opponent changes all relative channels.
    inputs, lookup = [], {}
    for j, ((_, _, p), selected) in enumerate(zip(chunk, assignments, strict=True)):
        for slot in [-1, *sorted({int(s) for pair in selected.values() for s in pair})]:
            lookup[j, slot] = len(inputs)
            inputs.append(rd.serving.encode(p if slot == -1 else change_reference(p, slot), norm))
    values = []
    for start in range(0, len(inputs), 64):
        b = inputs[start:start+64]
        values.extend(model({k: torch.cat([v[k] for v in b]) for k in ('dynamic','static','player_mask')})['mean'].numpy())
    sd = np.array([norm['target_std'][k] for k in ('dx','dy')]); mu = np.array([norm['target_mean'][k] for k in ('dx','dy')]); frames = []
    for j, ((game, play, p), selected) in enumerate(zip(chunk, assignments, strict=True)):
        n, h = p.targets, p.horizon; sign = -1 if p.left else 1
        def decoded(slot):
            return p.release[:n,None] + sign * (np.asarray(values[lookup[j,slot]][:n,:h], dtype=float)*sd + mu)
        native = decoded(-1); near = native.copy(); control = native.copy(); eligible = np.zeros(n, bool)
        for f, (a, b) in selected.items():
            near[f] = decoded(a)[f]; control[f] = decoded(b)[f]; eligible[f] = True
        frame = pd.DataFrame(dict(game_id=game, play_id=play, nfl_id=np.repeat(p.ids[:n],h), frame_id=np.tile(np.arange(1,h+1),n),
            defender=np.repeat(p.roles[:n] == 'Defensive Coverage',h), eligible=np.repeat(eligible,h)))
        for name, point in [('native',native),('marked',near),('control',control)]:
            check(np.isfinite(point).all(), 'Nonfinite physical forecast'); frame[[name+'_x',name+'_y']] = point.reshape(-1,2)
        frames.append(frame)
    return frames, len(inputs)


def predict(week, dest):
    check(week in range(1,17) and os.getenv('CUDA_VISIBLE_DEVICES') == '', 'Weeks 1-16 on CPU only')
    torch.set_num_threads(2); torch.set_num_interop_threads(1); start = time.monotonic()
    check(sha(HERE/'protocol.md') == PROTOCOL, 'Wrong protocol'); code = sha(Path(__file__))
    models, assigned = load_teachers(); roster, hashes = rd.roster('training'); group = roster[roster.week == week]
    src = ROOT/f'data/raw/train/input_2023_w{week:02}.csv'; folder = dest/f'week_{week:02}'; folder.mkdir(parents=True, exist_ok=False)
    allowed = [src, folder, Path(sys.base_prefix), ROOT/'.venv-neural', Path('/usr/lib'), Path('/usr/share/zoneinfo'), Path('/sys/devices/system/cpu'), Path('/proc/cpuinfo')]
    abi = seal(allowed); check(abi > 0, 'No read isolation')
    for path in (ROOT/f'data/raw/train/output_2023_w{week:02}.csv', TEACHERS/'merged/teacher.parquet'):
        try:
            with path.open('rb') as f: f.read(1)
        except PermissionError: continue
        raise ValueError('Outcomes or saved predictions accessible')
    obs = rd.raw_table('input',week,group,hashes); result = []; views = 0
    items = list(rd.observed_plays(obs,group))
    for fold, (m,norm) in models.items():
        chosen = [i for i in items if assigned[i[0]] == fold]
        for k in range(0,len(chosen),32):
            part, num = evaluate_chunk(chosen[k:k+32],m,norm); result.extend(f.assign(fold=fold,week=week) for f in part); views += num
    frame = pd.concat(result,ignore_index=True).sort_values(KEY,ignore_index=True); path = folder/'points.parquet'
    check(not frame.duplicated(KEY).any() and frame.groupby(KEY[:2]).ngroups == len(group),'Missing or duplicate release')
    frame.to_parquet(path, index=False)
    dump(folder/'seal.json',dict(week=week, rows=len(frame), plays=len(group), views=views, points=sha(path), source=code, protocol=PROTOCOL,
                                observations=hashes[str(src.relative_to(ROOT))],landlock=abi,elapsed_s=time.monotonic()-start))
    print(f'week {week}: sealed {len(group)} plays, {len(frame)} rows, {views} views',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('week',type=int); parser.add_argument('dest',type=Path)
    args=parser.parse_args(); predict(args.week,args.dest)
