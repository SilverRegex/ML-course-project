"""Build four auxiliary labels and a separate, release-only feature table."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEY = ['game_id', 'play_id', 'nfl_id']
NORM = lambda x: np.linalg.norm(x, axis=-1)


def first_pair(changed, horizon):
    """Future arrays begin at frame 1. Zero denotes censored with no confirmed onset."""
    frames = np.arange(1, changed.shape[1])
    pair = changed[:, :-1] & changed[:, 1:] & (frames[None, :] < horizon[:, None])
    return np.where(pair.any(1), pair.argmax(1) + 1, 0)


def make_features(hist, receiver_hist, ball, horizon):
    # Positions are ordered -6 ... 0, and all vectors come from observed positions.
    pos = hist[:, -1]
    v = (pos - hist[:, -4]) / .3
    old_v = (hist[:, -4] - hist[:, -7]) / .3
    speed = NORM(v)
    u = v / np.maximum(speed[:, None], 1e-8)
    rx = receiver_hist[:, -1]
    rv = (rx - receiver_hist[:, -4]) / .3
    def projection(vector):
        return np.sum(vector * u, axis=-1)
    def radial(gap, dv):
        return np.sum(gap * dv, axis=-1) / np.maximum(NORM(gap), 1e-6)
    a = dict(horizon=horizon, speed=speed, speed_change=speed-NORM(old_v),
             past_forward_speed=projection(old_v), past_curve=NORM(v-old_v), rx_speed=NORM(rv),
             rx_forward_speed=projection(rv), rx_ball_distance=NORM(ball-rx))
    for name, gap, dv in [('receiver', rx-pos, rv-v), ('ball', ball-pos, -v)]:
        a.update({name+'_distance': NORM(gap), name+'_radial': radial(gap,dv),
                  name+'_along': projection(gap), name+'_inertial_distance': NORM(gap+dv)})
    return pd.DataFrame(a)


def make_labels(hist, future, rhist, rfuture, ball, horizon):
    # True coordinates occur only here, never in make_features. Eligibility comes
    # from the declared horizon/masks and physically observable initial velocity.
    joined = np.concatenate([hist[:, -4:], future], axis=1)
    chord = (joined[:, 3:] - joined[:, :-3]) / .3
    speed = NORM(chord)
    s0, later = speed[:, :1], speed[:, 1:]
    cos_num = (chord[:, :1] * chord[:, 1:]).sum(-1)
    turn = (cos_num <= np.cos(np.deg2rad(35))*s0*later) & (later >= 2)
    brake = later <= s0-2
    result = {}
    for name, changed, threshold in [('turn',turn,2), ('brake',brake,3)]:
        time = first_pair(changed, horizon).astype(float)
        time[(s0[:,0] < threshold) | ~np.isfinite(s0[:,0]) | ~np.isfinite(hist[:,-4:]).all((1,2))] = np.nan
        result[name] = time
    predicted = hist[:, -1]+chord[:, 0]
    rpred = rhist[:, -1]+(rhist[:, -1]-rhist[:, -4])/.3
    result['receiver_gap'] = NORM(future[:, 9]-rfuture[:, 9])-NORM(predicted-rpred)
    result['ball_gap'] = NORM(future[:, 9]-ball)-NORM(predicted-ball)
    return pd.DataFrame(result)


def tables():
    cache = ROOT/'data/cache/leading_reference'
    manifest = json.loads((cache/'manifest.json').read_bytes())
    files = {v['path']: v['sha256'] for v in manifest['dataset_files']}
    split_bytes = (cache/'split.json').read_bytes()
    train = pd.DataFrame(json.loads(split_bytes)['training']).astype({'game_id':'int64','play_id':'int64'})
    if len(train) != 12544 or set(train.week) != set(range(1,17)) or train.duplicated(KEY[:2]).any():
        raise ValueError('Wrong training universe')
    def week(item):
        w, plays = item
        def load(prefix, cols):
            path = f'data/raw/train/{prefix}_2023_w{w:02d}.csv'
            raw = (ROOT/path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != files[path]:
                raise ValueError(f'Raw file hash mismatch: {path}')
            d = pd.read_csv(io.BytesIO(raw), usecols=KEY+['frame_id','x','y']+cols)
            d = d.merge(plays[KEY[:2]], on=KEY[:2], validate='many_to_one')
            if (d.duplicated(KEY+['frame_id']).any() or not np.isfinite(d[['x','y']]).all().all()
                    or len(d[KEY[:2]].drop_duplicates()) != len(plays)):
                raise ValueError(f'Unexpected raw keys, coordinates or game/play coverage: {path}')
            return d
        a = load('input', ['player_to_predict','player_role','ball_land_x','ball_land_y','num_frames_output'])
        b = load('output', [])
        a['rel'] = a.frame_id-a.groupby(KEY[:2]).frame_id.transform('max')
        final = a.loc[a.rel==0].copy()
        requested = final[final.player_to_predict].copy()
        if not (set(map(tuple,requested[KEY].to_numpy())) == set(map(tuple,b[KEY].drop_duplicates().to_numpy()))):
            raise ValueError('Requested player sets differ')
        final = final[(final.num_frames_output>10) & (final.player_role.eq('Targeted Receiver') |
                         (final.player_role.eq('Defensive Coverage') & final.player_to_predict))].copy()
        final = final.sort_values(KEY).reset_index(drop=True).rename_axis('slot').reset_index()
        n = len(final); horizon = final.num_frames_output.to_numpy()
        h = a[a.rel >= -6].merge(final[KEY+['slot']],on=KEY,validate='many_to_one')
        hist = np.full((n,7,2),np.nan);hist[h.slot,h.rel+6] = h[['x','y']]
        b = b.merge(final[KEY+['slot','num_frames_output']],on=KEY,validate='many_to_one').sort_values(['slot','frame_id'])
        if (not np.array_equal(b.frame_id,b.groupby('slot').cumcount()+1)
                or not np.array_equal(b.num_frames_output,b.groupby('slot').frame_id.transform('max'))):
            raise ValueError('Unusable requested-player horizon')
        fut = np.full((n,horizon.max(),2),np.nan);fut[b.slot,b.frame_id-1] = b[['x','y']]
        rs = final[final.player_role.eq('Targeted Receiver')][KEY[:2]+['slot']].rename(columns={'slot':'rslot'})
        ds = final[final.player_role.eq('Defensive Coverage')].merge(rs,on=KEY[:2],how='left',validate='many_to_one')
        idx = ds.slot.to_numpy(); ridx = ds.rslot.fillna(n).to_numpy(dtype=int)
        def gather(x):
            return np.concatenate([x, np.full_like(x[:1],np.nan)],axis=0)[ridx]
        ball = ds[['ball_land_x','ball_land_y']].to_numpy()
        feat = make_features(hist[idx],gather(hist),ball,horizon[idx]); target = make_labels(hist[idx],fut[idx],gather(hist),gather(fut),ball,horizon[idx])
        return pd.concat([ds[KEY].reset_index(drop=True), feat, target],axis=1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        table = pd.concat(pool.map(week, train.groupby('week')), ignore_index=True).sort_values(KEY).reset_index(drop=True)
    if len(table)!=15229 or table.duplicated(KEY).any():
        raise ValueError('Long defender universe changed')
    return table, sorted(train.game_id.unique().tolist()), hashlib.sha256(split_bytes).hexdigest()
