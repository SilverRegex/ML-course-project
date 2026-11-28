"""Train two supervised release views, optionally penalizing their restored disagreement."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'scripts')]
from research.context_suffix import run as common
from research.role_corridor_energy import release_data as raw
from research.sideline_symmetry.evaluate import mirror_observations, restore

PROTOCOL = '3ae6393c75462d308877e8b0a496457947e2760d199867136758f4481c7231a7'
GPU = {'supervised': '4', 'consistent': '5'}
KEY = raw.KEYS
check, sha, dump = raw.require, raw.sha, raw.write_json


def read(path):
    return json.loads(path.read_bytes())


def identities():
    check(sha(HERE/'protocol.md') == PROTOCOL, 'Frozen protocol mismatch')
    paths = [Path(__file__), Path(raw.__file__), Path(common.__file__), Path(raw.serving.__file__),
             ROOT/'src/nfl_champion.py', ROOT/'research/sideline_symmetry/evaluate.py']
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def local_dir(path):
    path = path.resolve()
    check(path.is_relative_to(HERE) and path != HERE, 'Outputs must stay in experiment directory')
    return path


def encoded(plays, norm):
    samples = [raw.serving.encode(play, norm) for play in plays]
    return {key: torch.cat([sample[key] for sample in samples]) for key in samples[0]}


def order_hash(values):
    return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


@torch.no_grad()
def prepare(model, norm):
    roster, hashes = raw.roster('training')
    shape = (len(roster), 22)
    features = torch.empty(2, *shape, 256, device='cuda')
    active = torch.zeros(shape, dtype=torch.bool)
    requested = torch.zeros_like(active)
    horizons = torch.zeros(shape[0], dtype=torch.long)
    targets = torch.zeros(*shape, 48, 2)
    order, directions, used = [], set(), {}
    parity = 0.
    opposite_target_error = 0.
    start = time.monotonic()
    for week, group in roster.groupby('week'):
        observations = raw.raw_table('input', week, group, hashes)
        labels = raw.raw_table('output', week, group, hashes).sort_values(KEY, ignore_index=True)
        for kind in ('input', 'output'):
            path = f'data/raw/train/{kind}_2023_w{week:02}.csv'
            used[path] = hashes[path]
        indices = labels.groupby(KEY[:2], sort=False).indices
        players, frames = (labels[name].to_numpy() for name in KEY[2:])
        points = labels[['x', 'y']].to_numpy()
        streams = zip(raw.observed_plays(observations, group),
                      raw.observed_plays(mirror_observations(observations), group), strict=True)
        for chunk in itertools.batched(streams, 64):
            offset = len(order)
            span = slice(offset, offset + len(chunk))
            for view in range(2):
                batch = encoded([pair[view][2] for pair in chunk], norm)
                if view == 0:
                    active[span] = batch['player_mask']
                    requested[span] = batch['requested_player_mask']
                    horizons[span] = batch['forecast_horizon']
                else:
                    check(torch.equal(active[span], batch['player_mask']) and
                          torch.equal(requested[span], batch['requested_player_mask']) and
                          torch.equal(horizons[span], batch['forecast_horizon']), 'View mask mismatch')
                batch = {key: value.cuda() for key, value in batch.items()}
                hidden = common.frozen_features(model, batch)
                features[view, span] = hidden
                if offset == 0:
                    mask = batch['requested_player_mask']
                    packed = common.predict_packed(model, hidden, batch['player_mask'], mask)
                    parity = max(parity, (packed-model(batch)['mean'][mask]).abs().max().item())
                    check(parity < 2e-5, f'Packed/full parity error: {parity}')
            for native, opposite in chunk:
                game, play_id, play = native
                flipped = opposite[2]
                check(native[:2] == opposite[:2] and play.left == flipped.left and
                      np.array_equal(play.ids, flipped.ids) and np.array_equal(play.roles, flipped.roles),
                      'Views do not represent the same players and release')
                sign = -1 if play.left else 1
                duration, count = play.horizon, play.targets
                rows = indices[game, play_id]
                check(np.array_equal(players[rows], np.repeat(play.ids[:count], duration)) and
                      np.array_equal(frames[rows], np.tile(np.arange(1, duration+1), count)), 'Wrong target keys')
                truth = points[rows].reshape(count, duration, 2)
                delta = sign*(truth-play.release[:count, None])
                opposite_delta = sign*(restore(truth)-flipped.release[:count, None])
                opposite_target_error = max(opposite_target_error, np.abs(opposite_delta-delta*[1, -1]).max())
                check(opposite_target_error < 1e-10, 'Physical target restoration failed')
                targets[len(order), :count, :duration] = torch.from_numpy(delta)
                directions.add(bool(play.left))
                order.append((int(game), int(play_id)))
        print(f'Packed week {week}/16, {len(order)}/12544 plays in {time.monotonic()-start:.1f}s', flush=True)
    rows = int((requested.sum(1)*horizons).sum())
    check(rows == 498849 and len(order) == len(set(order)) == 12544 and roster.game_id.nunique() == 240
          and len(directions) == 2, 'Wrong training population')
    return (features, active.cuda(), requested.cuda(), horizons.cuda(), targets.cuda()), dict(
        plays=len(order), rows_per_view=rows, games=240, roster_order=order_hash(order), raw_sha256=used,
        packed_full_max_difference=parity, reflected_label_max_difference_yards=float(opposite_target_error))


def terms(native, restored, truth):
    return torch.stack(((native-truth).square().mean(), (restored-truth).square().mean(),
                        (native-restored).square().mean()))


def batch_terms(model, data, indices, center, scale, clock, reflection):
    features, masks, requests, horizons, targets = data
    active, choose = masks[indices], requests[indices]
    valid = clock < horizons[indices, None].expand_as(choose)[choose][:, None]
    points = common.predict_packed(model, features[:, indices].flatten(0, 1), active.repeat(2, 1),
                                   choose.repeat(2, 1))*scale+center
    native, flipped = points.chunk(2)
    truth = targets[indices][choose][valid]
    return terms(native[valid], flipped[valid]*reflection, truth), len(truth)


def accumulate(records, values, rows):
    records[:3] += values.detach().double()*rows
    records[3] += rows


def summary(totals):
    native, flipped, disagreement, rows = totals.tolist()
    check(int(rows) == 498849, 'Incomplete pass exposure')
    return dict(rows_per_view=int(rows), native_mse=native/rows, reflected_mse=flipped/rows,
                disagreement_mse=disagreement/rows)


def fit(arm, directory):
    start = time.monotonic()
    code = identities()
    check(os.getenv('CUDA_VISIBLE_DEVICES') == GPU[arm] and torch.cuda.device_count() == 1, 'Unexpected CUDA allocation')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    out = local_dir(directory)/arm
    out.mkdir(parents=True, exist_ok=False)
    model, norm = common.gaussian()
    model.cuda()
    print(f'{arm} started on GPU {GPU[arm]} ({torch.cuda.get_device_name()}); protocol {PROTOCOL}', flush=True)
    data, manifest = prepare(model, norm)
    attention = model.encoder.layers[-1]
    decoder = (model.pred_sequence_layer, model.head.model, model.head.head_mu)
    for module in (attention, *decoder):
        module.requires_grad_(True)
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    count = sum(value.numel() for value in trainable.values())
    check(count == 1460290, 'Wrong trainable layer set')
    average = {name: value.detach().clone() for name, value in trainable.items()}
    optimizer = torch.optim.AdamW([dict(params=attention.parameters(), lr=.000010),
                                   dict(params=itertools.chain.from_iterable(mod.parameters() for mod in decoder),
                                        lr=.000025)], weight_decay=.0001)
    center, scale = (value.cuda() for value in common.physical(norm))
    constants = (center, scale, torch.arange(48, device='cuda'), center.new_tensor([1., -1.]))
    summaries, updates = [], 0
    coefficient = .25 if arm == 'consistent' else 0.
    for epoch in range(2):
        order = np.random.default_rng(20261128+epoch).permutation(12544)
        totals = torch.zeros(4, dtype=torch.float64, device='cuda')
        for indices in torch.tensor(order, device='cuda').reshape(-1, 64):
            values, rows = batch_terms(model, data, indices, *constants)
            loss = .5*(values[0]+values[1])+coefficient*values[2]
            check(loss.isfinite().item(), 'Nonfinite training objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), 10., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for name, value in trainable.items():
                    average[name].lerp_(value, .01)
            updates += 1
            accumulate(totals, values, rows)
            if updates % 49 == 0:
                print(f'{arm}: {updates}/392 updates, elapsed {time.monotonic()-start:.1f}s', flush=True)
        summaries.append(dict(**summary(totals), order=order_hash(order)))
    check(updates == 392, 'Wrong optimizer budget')
    path = out/'ema.pt'
    torch.save(dict(arm=arm, parent=common.GAUSSIAN_SHA, protocol=PROTOCOL,
                    weights={name: value.cpu() for name, value in average.items()}), path)
    with torch.no_grad():
        for name, value in trainable.items():
            value.copy_(average[name])
        totals.zero_()
        for indices in torch.arange(12544, device='cuda').reshape(-1, 64):
            accumulate(totals, *batch_terms(model, data, indices, *constants))
    dump(out/'fit.json', dict(arm=arm, coefficient=coefficient, parent=common.GAUSSIAN_SHA, protocol=PROTOCOL,
                              code=code, training=manifest, parameters=count, names=sorted(trainable), updates=updates,
                              epochs=summaries, final_training=summary(totals), ema_sha256=sha(path),
                              torch=str(torch.__version__), cuda=torch.version.cuda, gpu=GPU[arm],
                              gpu_name=torch.cuda.get_device_name(), seconds=time.monotonic()-start))
    print(f'{arm} final EMA sealed: {sha(path)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=GPU)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    fit(args.arm, args.directory)
