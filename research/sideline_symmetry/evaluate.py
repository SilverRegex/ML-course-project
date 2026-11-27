"""Predict from observations in two field views; score a sealed prediction file separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.role_corridor_serving import predictor as serve
from nfl_champion import ChampionModel

KEY = serve.KEYS
WIDTH = float(serve.FIELD[1])
ARCHIVE = ROOT / 'research/role_corridor/forecasts.parquet'
ARCHIVE_SHA = 'bd82a23d764fbefe7cc958518309128a4af44d2d381fea4412ba27f37c0ac1d0'
HUBER = ROOT / 'runtime/role_priority/champion_huber_final.pt'
HUBER_SHA = '940b9bc75f61819462a847648acb86b6cf967d907684b1cc17dc2b50a82ebd2c'
COHORT = (62758, 1559, 32)
SYSTEMS = ('champion', 'corridor')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def write(path, obj):
    with path.open('x') as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write('\n')


def mirror_observations(history):
    transformed = history.copy()
    for col in ('y', 'ball_land_y'):
        transformed[col] = WIDTH - history[col]
    for col in ('dir', 'o'):
        transformed[col] = (180.0 - history[col]) % 360.0
    return transformed


def restore(xy):
    out = xy.copy()
    out[..., 1] = WIDTH - out[..., 1]
    return out


class Models:
    def __init__(self):
        self.role = serve.RoleCorridorPredictor()
        ck = serve.load_pinned(HUBER, HUBER_SHA)
        require(ck['conditions']['normalization'] == self.role.norm, 'Normalization mismatch')
        self.champion = ChampionModel(hidden_dim=ck['hidden_dim']).eval().requires_grad_(False)
        self.champion.load_state_dict(ck['state_dict'], strict=True)

    @torch.inference_mode()
    def predict(self, requests, history):
        play = serve.parse_play(requests, history)
        batch = serve.encode(play, self.role.norm)
        sign = -1.0 if play.left else 1.0
        outputs = {}
        for name, model in [('champion', self.champion), ('corridor', self.role.model)]:
            mean = model(batch)['mean'][0, :play.targets, :play.horizon].numpy().astype(np.float64)
            proposal = play.release[:play.targets, None] + sign * (mean * self.role.std + self.role.mean)
            if name == 'corridor':
                proposal = serve.correct(play, proposal, self.role.weights)
            outputs[name] = proposal.reshape(-1, 2)[play.take]
        return outputs


def shard(task):
    week, shard_id, shard_count = task
    torch.set_num_threads(1)
    source = ROOT / f'data/raw/train/input_2023_w{week}.csv'
    model = Models()
    rows = []
    data = pd.read_csv(source, usecols=serve.HISTORY)
    for idx, ((game, play), hist) in enumerate(data.groupby(KEY[:2], sort=True)):
        if idx % shard_count != shard_id:
            continue
        targets = hist.loc[hist.player_to_predict, ['nfl_id', 'num_frames_output', 'player_role']].drop_duplicates()
        horizon = int(targets.num_frames_output.iloc[0]); count = len(targets)
        requests = pd.DataFrame(dict(game_id=game, play_id=play, nfl_id=np.repeat(targets.nfl_id.to_numpy(), horizon),
                                     frame_id=np.tile(np.arange(1, horizon + 1), count)))
        flipped = mirror_observations(hist)
        original, opposite = model.predict(requests, hist), model.predict(requests, flipped)
        if not rows:
            twice = mirror_observations(flipped)
            np.testing.assert_allclose(hist[['x','y','ball_land_y']], twice[['x','y','ball_land_y']], rtol=0, atol=1e-12)
            for angle in ('dir','o'):
                rad = np.deg2rad(hist[angle]); reflected = np.deg2rad(flipped[angle])
                np.testing.assert_allclose(np.sin(rad), np.sin(reflected), rtol=0, atol=1e-12)
                np.testing.assert_allclose(np.cos(rad), -np.cos(reflected), rtol=0, atol=1e-12)
            second = model.predict(requests, twice)
            for name in SYSTEMS:
                expected = .5 * (original[name] + restore(opposite[name]))
                flipped_mean = .5 * (opposite[name] + restore(second[name]))
                np.testing.assert_allclose(expected, restore(flipped_mean), rtol=0, atol=2e-5)
        output = requests.assign(week=week, player_role=np.repeat(targets.player_role.to_numpy(), horizon))
        for name in SYSTEMS:
            for view, xy in [('native', original[name]), ('reflected', restore(opposite[name]))]:
                output[[f'{name}_{view}_x', f'{name}_{view}_y']] = xy
        rows.append(output)
    print(f'week {week}, shard {shard_id}: {len(rows)} plays', flush=True)
    return pd.concat(rows, ignore_index=True)


def check_cohort(frame):
    require((len(frame), len(frame[KEY[:2]].drop_duplicates()), frame.game_id.nunique()) == COHORT and
            not frame.duplicated(KEY).any(), 'Incomplete or duplicated development keys')


def predict(dest, workers):
    require(workers in (2, 4, 6, 8), 'Use an even worker count in [2,8]')
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic(); count = workers // 2
    tasks = [(w, i, count) for w in (17, 18) for i in range(count)]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        frame = pd.concat(pool.map(shard, tasks)).sort_values(KEY).reset_index(drop=True)
    check_cohort(frame)
    require(np.isfinite(frame.filter(regex='_(x|y)$').to_numpy()).all(), 'Non-finite model output')
    path = dest / 'forecasts.parquet'; frame.to_parquet(path, index=False)
    paths = [Path(__file__), HERE/'protocol.md', ROOT/'research/role_corridor_serving/manifest.json',
             *(ROOT/f'data/raw/train/input_2023_w{w}.csv' for w in (17,18))]
    write(dest/'seal.json', dict(sha256=digest(path), inputs={str(p.relative_to(ROOT)): digest(p) for p in paths},
                                  weights=[HUBER_SHA, serve.ROLE_SHA, serve.HEAD_SHA], workers=workers,
                                  torch_threads_per_worker=1, elapsed_seconds=time.monotonic()-start))


def score(dest):
    seal = json.loads((dest/'seal.json').read_bytes()); path = dest/'forecasts.parquet'
    require(digest(path) == seal['sha256'] and digest(ARCHIVE) == ARCHIVE_SHA, 'Changed forecast bytes')
    for name, sha in seal['inputs'].items():
        require(digest(ROOT/name) == sha, f'Changed dependency: {name}')
    f = pd.read_parquet(path); check_cohort(f)
    raw_paths = [ROOT/f'data/raw/train/output_2023_w{w}.csv' for w in (17,18)]
    y = pd.concat(pd.read_csv(p) for p in raw_paths).sort_values(KEY).reset_index(drop=True)
    a = pd.read_parquet(ARCHIVE).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(f[KEY], y[KEY], check_exact=True)
    pd.testing.assert_frame_equal(f[KEY+['week', 'player_role']], a[KEY+['week', 'player_role']], check_exact=True)
    truth = y[['x','y']].to_numpy(); runs = {}; decomposition = {}; parity = {}
    errors = {}
    for system, ref in [('champion','original_champion'), ('corridor','moving')]:
        native, flipped = (f[[f'{system}_{view}_x', f'{system}_{view}_y']].to_numpy() for view in ('native','reflected'))
        parity[system] = float(np.max(np.abs(native - a[[ref+'_x',ref+'_y']].to_numpy())))
        require(parity[system] < 2e-4, f'{system} one-view forward disagrees with archive')
        for view, xy in [('native', native), ('reflected', flipped), ('mean', .5*(native+flipped))]:
            name = f'{system}_{view}'; e = np.square(xy-truth).mean(axis=1); errors[name] = e
            slices = {'all':np.ones(len(f), bool), 'week17':f.week==17, 'week18':f.week==18,
                      'late_defender':(f.player_role=='Defensive Coverage') & (f.frame_id>10)}
            runs[name] = {s: float(np.sqrt(e[mask].mean())) for s, mask in slices.items()}
        diversity = float(np.square(native-flipped).mean() / 4)
        view_penalty = float((errors[f'{system}_reflected'].mean() - errors[f'{system}_native'].mean()) / 2)
        gain = float(errors[f'{system}_native'].mean() - errors[f'{system}_mean'].mean())
        require(abs(diversity - view_penalty - gain) < 1e-12, 'Squared-error decomposition failed')
        decomposition[system] = dict(diversity=diversity, reflected_view_penalty=view_penalty, net_mse_gain=gain)
    game = pd.DataFrame({'game_id':f.game_id, 'rows':1, **errors}).groupby('game_id').sum()
    samples = np.random.default_rng(0).integers(0,len(game),size=(2000,len(game)))
    den = game.rows.to_numpy()[samples].sum(axis=1)
    def resampled(name): return np.sqrt(game[name].to_numpy()[samples].sum(axis=1)/den)
    pairs = {}
    for candidate, base in [('corridor_mean','corridor_native'),('corridor_mean','champion_mean'),
                            ('champion_mean','champion_native'),('corridor_mean','champion_native')]:
        gain = runs[base]['all']-runs[candidate]['all']; ci = np.quantile(resampled(base)-resampled(candidate), [.025,.975])
        pairs[f'{candidate}_vs_{base}'] = dict(gain_yards=gain, ci95=ci.tolist(), wins=int((game[candidate]<game[base]).sum()))
    with (dest/'games.csv').open('x') as stream: game.to_csv(stream)
    result = dict(scores=runs, paired=pairs, mean_squared_error_decomposition=decomposition, native_max_coordinate_diff_yards=parity,
                  rows=len(f), plays=COHORT[1], games=COHORT[2], forecast_seal=seal, archive_sha256=ARCHIVE_SHA,
                  labels={str(p.relative_to(ROOT)):digest(p) for p in raw_paths})
    write(dest/'result.json', result); print(json.dumps({'scores':runs,'paired':pairs},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['predict','score']); parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6); args = parser.parse_args()
    if args.stage == 'predict': predict(args.output, args.workers)
    else: score(args.output)
