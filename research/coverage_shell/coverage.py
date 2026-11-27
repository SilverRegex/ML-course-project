"""Build input-only scene features on the frozen training-game cohort."""
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / 'runtime/coverage_shell'
OLDER = ROOT / 'research/older_history'
KEY = ['game_id', 'play_id', 'nfl_id']
PLAY = KEY[:2]
FROZEN = 'f261e42f49dffb963f15ea67cb8743034ff945f4fd7e4fecaea83ee2a43777f4'
PARENT_RESULT = '153525b73d8f4dd739294b6d761ed00685fbac666289cfe3808884c2a026b9ca'
MANIFEST = 'cd12c663f1a9205544bf151e216eb9c0fd4829ac033c6c1fcf2d9ddb7e4c1d45'
ROLES = {'Defensive Coverage', 'Targeted Receiver', 'Other Route Runner', 'Passer'}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Digest mismatch for {path}')
    return data


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def parent_hashes():
    checked(HERE / 'protocol.md', FROZEN)
    return json.loads(checked(OLDER / 'result.json', PARENT_RESULT))['hashes']


def window_assignments(d, r, target):
    """All defenders by all runners, with one exclusive runner slot and shared area capacity."""
    nd, nr = len(d), len(r)
    relative = r[None] - d[:, None]
    separation = np.linalg.norm(relative, axis=-1).mean(axis=-1)
    drift = np.sqrt(np.square(relative - relative.mean(axis=2, keepdims=True)).sum(axis=-1).mean(axis=-1))
    dv, rv = np.diff(d, axis=1) * 10, np.diff(r, axis=1) * 10
    dv_centered = (dv - dv.mean(axis=1, keepdims=True)).reshape(nd, -1)
    rv_centered = (rv - rv.mean(axis=1, keepdims=True)).reshape(nr, -1)
    denom = np.linalg.norm(dv_centered, axis=1)[:, None] * np.linalg.norm(rv_centered, axis=1)
    corr = np.divide(dv_centered @ rv_centered.T, denom, out=np.zeros_like(denom), where=denom > 1e-10)
    cost = separation / 6. + drift / 2. + (1. - np.clip(corr, -1, 1)) / 2.
    offset = d - d.mean(axis=0, keepdims=True)
    area = 1.5 + np.sqrt(np.square(offset - offset.mean(axis=1, keepdims=True)).sum(axis=-1).mean(axis=1)) / 2.
    hard_cost = np.column_stack((cost, np.broadcast_to(area[:, None], (nd, nd))))
    ix, assigned = linear_sum_assignment(hard_cost)
    assert np.array_equal(ix, np.arange(nd))
    probs = softmax(-2. * np.column_stack((cost, area)), axis=1)
    follows = assigned < nr
    chosen = np.where(follows, assigned, -1)
    tracked = np.flatnonzero(follows)
    relative_velocity = np.full((nd, 2), np.nan)
    relative_velocity[tracked] = rv.mean(axis=1)[chosen[tracked]] - dv.mean(axis=1)[tracked]
    score_margin = np.min(np.delete(np.column_stack((cost, area)), target, axis=1), axis=1) - cost[:, target]
    stats = dict(follows_target=(chosen == target), follows_other=follows & (chosen != target),
                 stays_in_area=~follows, soft_target=probs[:, target], soft_area=probs[:, -1],
                 highest_probability=probs.max(axis=1), target_velocity_correlation=corr[:, target],
                 target_cost_advantage=score_margin, fraction_following=follows.mean(),
                 target_support=probs[:, target].sum(), mean_cost=hard_cost[ix, assigned].mean(),
                 mean_best_correlation=corr.max(axis=1).mean())
    return stats, relative_velocity, chosen


def scene_features(d, r, target, signs):
    """d and r are observed tracks [player, frame, xy]. Return one row per defender."""
    nd = len(d)
    if (min(d.shape[1], r.shape[1]) < 6 or d.shape[1:] != r.shape[1:] or not len(r) or not nd
            or not np.isfinite(d).all() or not np.isfinite(r).all()):
        raise ValueError('Scene requires aligned finite player histories with at least six frames')
    def norm(x):
        return np.linalg.norm(x, axis=-1)
    def vector(table, name, offset):
        xy = offset * signs
        table[name + '_x'], table[name + '_y'] = xy.T
    de, re = d[:, -1], r[:, -1]
    rr = re[None] - de[:, None]
    distances = norm(rr)
    nearest = distances.argmin(axis=1)
    mates = norm(de[None] - de[:, None]); np.fill_diagonal(mates, np.inf)
    nearest_mate = de[mates.argmin(axis=1)] - de if nd > 1 else np.full((nd, 2), np.nan)
    to_target = distances[:, target]
    static = dict(defenders=nd, runners=len(r), closest_is_target=(nearest == target),
                  closer_defenders=(to_target[None] < to_target[:, None]).sum(axis=1),
                  defenders_within_five=(to_target <= 5.).sum(), defenders_within_ten=(to_target <= 10.).sum(),
                  defenders_deeper_than_target=((de[:, 0] - re[target, 0]) * signs[:, 0] > 0).sum(),
                  separation_target=to_target, closest_runner_distance=distances.min(axis=1),
                  second_runner_distance=(np.sort(distances, axis=1)[:, 1] if len(r) > 1 else np.nan))
    vector(static, 'nearest_runner', rr[np.arange(nd), nearest]); vector(static, 'nearest_teammate', nearest_mate)
    for name, side in [('defense', de), ('routes', re)]:
        vector(static, name + '_centroid', side.mean(axis=0) - de)
        static[name + '_depth_spread'], static[name + '_width_spread'] = side.std(axis=0)
    dynamic, states, assignments = {}, [], []
    for name, frames in zip(('early', 'middle', 'late'), np.array_split(np.arange(d.shape[1]), 3), strict=True):
        stats, rel_velocity, assigned = window_assignments(d[:, frames], r[:, frames], target)
        dynamic.update({name + '_' + key: value for key, value in stats.items()})
        vector(dynamic, name + '_assigned_runner_minus_defender_velocity', rel_velocity)
        states.append(stats); assignments.append(assigned)
    for i, name in enumerate(('early_to_middle', 'middle_to_late')):
        old, new = assignments[i:i + 2]
        old_carrier = np.flatnonzero(old == target); new_carrier = np.flatnonzero(new == target)
        dynamic[name + '_changed_assignment'] = old != new
        dynamic[name + '_fraction_changed'] = (old != new).mean()
        dynamic[name + '_changed_target_carrier'] = not np.array_equal(old_carrier, new_carrier)
        dynamic[name + '_target_support_change'] = states[i+1]['target_support'] - states[i]['target_support']
        dynamic[name + '_tracking_fraction_change'] = states[i+1]['fraction_following'] - states[i]['fraction_following']
    return pd.DataFrame(static, index=np.arange(nd)).add_prefix('formation_'), pd.DataFrame(dynamic, index=np.arange(nd)).add_prefix('assignment_')


def build_week(week, file_hash, cohort):
    path = ROOT / f'data/raw/train/input_2023_w{week:02d}.csv'
    cols = KEY + ['frame_id', 'player_role', 'player_side', 'player_to_predict', 'play_direction', 'ball_land_y', 'x', 'y']
    raw = pd.read_csv(io.BytesIO(checked(path, file_hash)), usecols=cols, float_precision='round_trip')
    if (set(raw.player_role) != ROLES or raw[cols].isna().any().any() or
            not raw.player_side.eq('Defense').equals(raw.player_role.eq('Defensive Coverage'))):
        raise ValueError(f'Unexpected participant in week {week}')
    roster = raw.merge(cohort[PLAY].drop_duplicates(), on=PLAY, validate='many_to_one').sort_values(KEY + ['frame_id'])
    tables, counts = [], []
    for (game, play), rows in roster.groupby(PLAY, sort=False):
        first = rows.drop_duplicates('nfl_id')
        n, t = len(first), int(rows.frame_id.max())
        if len(rows) != n*t or not np.array_equal(rows.frame_id.to_numpy().reshape(n,t), np.broadcast_to(np.arange(1,t+1),(n,t))):
            raise ValueError('Player clocks differ')
        coords = rows[['x','y']].to_numpy().reshape(n,t,2)
        roles = first.player_role.to_numpy()
        defense = roles == 'Defensive Coverage'; routes = np.isin(roles, ['Targeted Receiver','Other Route Runner'])
        if (roles == 'Targeted Receiver').sum() != 1 or n != defense.sum() + routes.sum() + 1:
            raise ValueError('Invalid role counts')
        target = int(np.flatnonzero(roles[routes] == 'Targeted Receiver')[0]); ds = coords[defense]
        attack = 1 if first.play_direction.iat[0]=='right' else -1
        sy = np.sign(first.ball_land_y.iat[0] - ds[:, -1, 1]); sy[sy==0] = attack
        signs = np.column_stack((np.full(len(ds),attack), sy))
        form, evolution = scene_features(ds, coords[routes], target, signs)
        tab = pd.concat([form, evolution], axis=1)
        tab[KEY] = first.loc[defense, KEY].to_numpy(); tab['observations']=t
        tables.append(tab); counts.append((int(defense.sum()),int(routes.sum()),int(t)))
    joined = cohort.merge(pd.concat(tables, ignore_index=True), on=KEY+['observations'], how='left',validate='one_to_one')
    if joined.formation_defenders.isna().any(): raise ValueError('Scene missing eligible defender')
    counts=np.array(counts)
    summary = dict(week=week, raw_input_rows=len(raw), raw_roles=raw.player_role.value_counts().to_dict(),
                   cohort_plays=len(counts), cohort_defender_tracks=int(counts[:,0].sum()),
                   cohort_route_runner_tracks=int(counts[:,1].sum()), cohort_requested_focal_tracks=len(joined),
                   observed_defenders_range=[int(counts[:,0].min()),int(counts[:,0].max())],
                   observed_routes_range=[int(counts[:,1].min()),int(counts[:,1].max())])
    return joined, summary


def build():
    start=time.monotonic(); RUN.mkdir(exist_ok=True, parents=True)
    hashes=parent_hashes()
    meta=pd.read_parquet(io.BytesIO(checked(OLDER/'endpoints.parquet',hashes['endpoints.parquet'])),columns=KEY+['week','observations'])
    manifest=json.loads(checked(ROOT/'data/cache/leading_reference/manifest.json', MANIFEST))
    files={row['path']:row['sha256'] for row in manifest['dataset_files']}
    if set(meta.week)!=set(range(1,17)) or meta.duplicated(KEY).any(): raise ValueError('Unexpected cohort')
    tables,summary,inputs=[],[],{}
    with ProcessPoolExecutor(8) as pool:
        jobs=[]
        for week,cohort in meta.groupby('week'):
            rel=f'data/raw/train/input_2023_w{week:02d}.csv'; inputs[rel]=files[rel]
            jobs.append(pool.submit(build_week,int(week),files[rel],cohort))
        for n,job in enumerate(as_completed(jobs),1):
            tab,stats=job.result(); tables.append(tab);summary.append(stats)
            print(f'Built {n}/16 weekly input tables',flush=True)
    out=meta.merge(pd.concat(tables,ignore_index=True),on=KEY+['week','observations'],validate='one_to_one',how='left')
    if out.formation_defenders.isna().any() or np.isinf(out.filter(regex='^(formation_|assignment_)').to_numpy(np.float64)).any(): raise ValueError('Bad scene table')
    out.to_parquet(RUN/'scene.parquet',index=False)
    write_json(HERE/'features.json',dict(protocol_sha256=FROZEN,raw_input_sha256=inputs,metadata_source_sha256=hashes['endpoints.parquet'],
        metadata_columns_read=list(meta),scene_sha256=digest(RUN/'scene.parquet'),source_sha256=digest(Path(__file__)),
        rows=len(out),seconds=time.monotonic()-start,workers=8,formation_features=out.filter(regex='^formation_').columns.tolist(),
        assignment_features=out.filter(regex='^assignment_').columns.tolist(),weeks=sorted(summary,key=lambda x:x['week'])))


if __name__=='__main__':
    build()
