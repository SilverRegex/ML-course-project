"""Bind the retained older-history defender tables and build the matching receiver table."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLDER = ROOT / 'research/older_history'
sys.path.insert(0, str(OLDER))
from build_table import FOLDS_HASH, KEY, MANIFEST_HASH, SPLIT_HASH, checked, features

PROTOCOL = '8a954fb89edd7110b9644f33d1d785df2a8c4cffa817a5d7f40093addcbcec09'
OLDER_RECEIPT = '153525b73d8f4dd739294b6d761ed00685fbac666289cfe3808884c2a026b9ca'
PLAY = KEY[:2]
PHYSICAL = ['player_position', 'player_height', 'player_weight']


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def week_table(item, hashes):
    week, plays = item
    def rows(kind, cols):
        path = f'data/raw/train/{kind}_2023_w{week:02d}.csv'
        raw = pd.read_csv(io.BytesIO(checked(path, hashes[path])), usecols=KEY+['frame_id', 'x', 'y']+cols, float_precision='round_trip')
        selected = raw.merge(plays[PLAY], on=PLAY, validate='many_to_one')
        require(not selected.duplicated(KEY+['frame_id']).any(), 'Duplicate raw keys')
        return selected
    a = rows('input', PHYSICAL+['player_role','player_to_predict','num_frames_output','play_direction','ball_land_x','ball_land_y','s','a','dir','o'])
    a['lag'] = a.groupby(PLAY).frame_id.transform('max') - a.frame_id
    last = a[a.lag.eq(0)].copy()
    defense = last[last.player_role.eq('Defensive Coverage')]
    receivers = last[last.player_role.eq('Targeted Receiver') & last.player_to_predict & last.num_frames_output.ge(15)].copy()
    require(not receivers.duplicated(PLAY).any(), 'Ambiguous targeted receiver')
    # Choose the coverage counterpart using only its observed release distance.
    options = receivers[KEY+['x','y']].merge(defense[KEY+['x','y']], on=PLAY, how='inner', suffixes=('', '_def'), validate='one_to_many')
    options['d2'] = (options.x - options.x_def)**2 + (options.y - options.y_def)**2
    nearest = options.sort_values(PLAY+['d2','nfl_id_def']).drop_duplicates(PLAY)
    rec = receivers.merge(nearest[KEY+['nfl_id_def']], on=KEY, validate='one_to_one')
    relevant = pd.concat([rec[KEY], rec[PLAY+['nfl_id_def']].rename(columns={'nfl_id_def':'nfl_id'})]).drop_duplicates().reset_index(drop=True)
    relevant['slot'] = np.arange(len(relevant))
    track = a.merge(relevant, on=KEY, validate='many_to_one')
    counts = track.groupby('slot').lag.agg(['max','size'])
    require((counts['max']+1).equals(counts['size']), 'Gapped observations')
    xy = np.full((len(relevant), 1+track.lag.max(), 2), np.nan)
    xy[track.slot,-1-track.lag] = track[['x','y']]
    motion = track[track.lag.eq(0)].sort_values('slot')[['s','a','dir','o']].to_numpy()
    rec = rec.merge(relevant, on=KEY, validate='one_to_one').merge(relevant.rename(columns={'nfl_id':'nfl_id_def','slot':'def_slot'}),
                                                                  on=PLAY+['nfl_id_def'], validate='one_to_one')
    rec = rec[rec.slot.map(counts['size']).ge(4) & rec.def_slot.map(counts['size']).ge(4)].reset_index(drop=True)
    i, j = rec.slot.to_numpy(), rec.def_slot.to_numpy()
    require(rec.play_direction.isin(['right','left']).all(), 'Unknown direction')
    recent, _, sign, vel = features(xy[i], xy[j], rec[['ball_land_x','ball_land_y']].to_numpy(), rec.num_frames_output.to_numpy(),
                                    np.where(rec.play_direction.eq('left'), -1, 1), np.stack((motion[i],motion[j]), axis=1))
    meta = rec[KEY+PHYSICAL+['num_frames_output']].copy()
    meta['role'], meta['week'], meta['observations'] = 'receiver', week, recent.observations
    for k, axis in enumerate('xy'):
        meta['release_'+axis], meta['velocity_'+axis], meta['sign_'+axis] = xy[i,-1,k], vel[:,k], sign[:,k]
    out = rows('output', [])
    for e in (15,20):
        targets = out[out.frame_id.eq(e)][KEY+['x','y']].rename(columns={k:f'truth_{e}_{k}' for k in 'xy'})
        meta = meta.merge(targets,on=KEY,how='left',validate='one_to_one',sort=False)
        for axis in 'xy':
            require(np.array_equal(meta.num_frames_output.ge(e),np.isfinite(meta[f'truth_{e}_{axis}'])), 'Receiver endpoint key mismatch')
    return defense[KEY+PHYSICAL], meta, recent, dict(week=int(week), retained_plays=len(plays), requested_receivers=len(last[last.player_to_predict & last.player_role.eq('Targeted Receiver')]),
            reaching_15=len(receivers), with_coverage=len(nearest), eligible_15=len(meta), eligible_20=int(meta.num_frames_output.ge(20).sum()), reaching_20=int(receivers.num_frames_output.ge(20).sum()))


def build():
    start = time.monotonic()
    require(sha(HERE/'protocol.md') == PROTOCOL and sha(OLDER/'result.json') == OLDER_RECEIPT,'Unexpected protocol or original audit')
    old = json.loads((OLDER/'result.json').read_bytes())
    for f in ('recent_features.parquet','endpoints.parquet','oof_predictions.parquet','build_table.py','screen.py','table_receipt.json'):
        require(sha(OLDER/f)==old['hashes'][f], f'Unexpected older-history file {f}')
    manifest = json.loads(checked('data/cache/leading_reference/manifest.json',MANIFEST_HASH))
    hashes = {r['path']:r['sha256'] for r in manifest['dataset_files']}
    roster = pd.DataFrame(json.loads(checked('data/cache/leading_reference/split.json', SPLIT_HASH))['training']).astype({'game_id':'int64','play_id':'int64'})
    folds = json.loads(checked('research/proxy_targets/training_game_screen.json',FOLDS_HASH))['folds']
    assignments = {g:i for i,fold in enumerate(folds) for g in fold}
    require(set(roster.week)==set(range(1,17)) and len(roster)==12544 and set(assignments)==set(roster.game_id) and len(assignments)==240
            and [len(f) for f in folds]==[48]*5, 'Unexpected split or folds')
    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(lambda item: week_table(item, hashes), roster.groupby('week')))
    info, receivers, rec_x = (pd.concat([p[k] for p in parts],ignore_index=True) for k in range(3))
    defenders = pd.read_parquet(OLDER/'endpoints.parquet')
    def_x = pd.read_parquet(OLDER/'recent_features.parquet')
    joined = defenders.merge(info, on=KEY, validate='one_to_one',how='left',indicator=True,sort=False)
    require(joined._merge.eq('both').all() and joined[KEY].equals(defenders[KEY]) and def_x.columns.equals(rec_x.columns),'Defender alignment')
    joined['role'] = 'defender'
    receivers['fold'] = receivers.game_id.map(assignments)
    meta = pd.concat([joined.drop(columns='_merge'),receivers],ignore_index=True)
    base = pd.concat([def_x,rec_x],ignore_index=True)
    require(not meta.duplicated(KEY).any() and meta.fold.equals(meta.game_id.map(assignments)) and np.array_equal(base.observations,meta.observations),'Combined alignment')
    heights = meta.player_height.str.extract(r'^(\d+)-(\d+)$').astype(float)
    require(heights[0].notna().equals(meta.player_height.notna()) and heights[1].dropna().between(0,11).all(),'Malformed height')
    meta['height_inches'] = 12*heights[0]+heights[1]
    meta['position'] = meta.player_position.fillna('UNKNOWN')
    families = {'secondary':'CB DB FS SS S','linebacker':'LB ILB MLB OLB','defensive line':'DE DT NT DL','pass catcher':'WR TE','running back':'RB FB HB'}
    meta['family'] = meta.position.replace({p:family for family,positions in families.items() for p in positions.split()})
    # Preserve ordering of the non-keyed recent inputs by writing one keyed table.
    combined = pd.concat([meta.drop(columns=['observations']),base],axis=1)
    combined.to_parquet(HERE/'tracks.parquet',index=False)
    receipt = dict(protocol_sha256=PROTOCOL, table_sha256=sha(HERE/'tracks.parquet'), old_result_sha256=OLDER_RECEIPT,
                   builder_sha256=sha(Path(__file__)), raw_inputs=old['hashes']['table_receipt.json'], game_folds_sha256=FOLDS_HASH,
                   split_sha256=SPLIT_HASH, retained_plays=len(roster), games=len(assignments), recent_columns=list(base),
                   receiver_coverage=[p[3] for p in parts], defender_coverage=json.loads((OLDER/'table_receipt.json').read_bytes())['coverage'],
                   missing_position=int(meta.player_position.isna().sum()), missing_height=int(meta.height_inches.isna().sum()),
                   missing_weight=int(meta.player_weight.isna().sum()), seconds=time.monotonic()-start)
    write_json(HERE/'table.json', receipt)
    print('Prepared eligible tracks',meta.groupby('role').size().to_dict(),'in',round(receipt['seconds'],1),'s',flush=True)


if __name__=='__main__':
    build()
