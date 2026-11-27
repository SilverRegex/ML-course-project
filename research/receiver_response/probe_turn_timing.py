"""Training-only measurement of a sustained heading change, not tactical intent."""
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
KEY = ['game_id', 'play_id', 'nfl_id']
COS = np.cos(np.deg2rad(35.0))


def detect(xy, length, width):
    # Index 3 is the last observed frame. Use the same backward chord for
    # the pre-pass reference and subsequent frames. No invented padded motion.
    speed = 10 / width * (xy[:, width:] - xy[:, :-width])
    speed = speed[:, 3-width:]
    ref = speed[:, :1]
    norm = np.linalg.norm(speed, axis=-1)
    eligible = np.isfinite(ref).all(axis=(1, 2)) & (norm[:, 0] >= 2)
    dot = (speed * ref).sum(axis=-1)
    changed = (dot <= COS * norm * norm[:, :1]) & (norm >= 2) & eligible[:, None]
    frames = np.arange(1, speed.shape[1] - 1)
    pair = changed[:, 1:-1] & changed[:, 2:] & (frames[None] + 1 <= length[:, None])
    return eligible, np.where(pair.any(axis=1), pair.argmax(axis=1) + 1, 0)


def probe():
    cache = ROOT / 'data/cache/leading_reference'
    manifest = json.loads((cache / 'manifest.json').read_bytes())
    files = {v['path']: v['sha256'] for v in manifest['dataset_files']}
    split = (cache / 'split.json').read_bytes()
    train = pd.DataFrame(json.loads(split)['training']).astype({'game_id': 'int64', 'play_id': 'int64'})
    if len(train) != 12544 or set(train.week) != set(range(1, 17)) or train.duplicated(KEY[:2]).any():
        raise ValueError('Unexpected retained training split')

    def week_tables(item):
        week, plays = item
        def raw(prefix, extra):
            path = f'data/raw/train/{prefix}_2023_w{week:02d}.csv'
            b = (ROOT / path).read_bytes()
            if hashlib.sha256(b).hexdigest() != files[path]:
                raise ValueError(f'Source hash mismatch: {path}')
            d = pd.read_csv(io.BytesIO(b), usecols=KEY + ['frame_id', 'x', 'y'] + extra)
            return d.merge(plays[KEY[:2]], on=KEY[:2], validate='many_to_one')
        a = raw('input', ['player_to_predict', 'player_role'])
        b = raw('output', [])
        if b[KEY[:2]].drop_duplicates().shape[0] != len(plays):
            raise ValueError('Missing retained plays')
        a = a[a.player_to_predict & a.player_role.eq('Defensive Coverage')].copy()
        a['rel'] = a.frame_id - a.groupby(KEY).frame_id.transform('max')
        a = a[a.rel >= -3]
        ids = a[KEY].drop_duplicates().reset_index(drop=True).rename_axis('track').reset_index()
        a = a.merge(ids, validate='many_to_one', on=KEY)
        b = b.merge(ids, validate='many_to_one', on=KEY).sort_values(['track', 'frame_id'])
        if (a.duplicated(['track','rel']).any() or b.track.nunique() != len(ids)
                or not np.array_equal(b.frame_id, b.groupby('track').cumcount()+1)):
            raise ValueError('Duplicate or missing defender target keys')
        length = b.groupby('track').size().reindex(ids.track).to_numpy()
        xy = np.full((len(ids), length.max()+4, 2), np.nan)
        for table, col in ((a,'rel'), (b,'frame_id')):
            v = table[['x','y']].to_numpy()
            if not np.isfinite(v).all():
                raise ValueError('Nonfinite raw coordinate')
            xy[table.track, table[col]+3] = v
        e2, t2 = detect(xy, length, 2)
        e3, t3 = detect(xy, length, 3)
        return pd.DataFrame(dict(length=length, eligible=e2 & e3, t2=t2, t3=t3))

    with ThreadPoolExecutor(max_workers=4) as pool:
        tracks = pd.concat(pool.map(week_tables, train.groupby('week')), ignore_index=True)
    late = tracks[tracks.length > 10]
    joint = late[late.eligible]
    either = joint.t2.gt(0) | joint.t3.gt(0)
    both = joint.t2.gt(0) & joint.t3.gt(0)
    close = both & (joint.t2-joint.t3).abs().le(2)
    return dict(split_sha256=hashlib.sha256(split).hexdigest(),
                manifest_sha256=hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest(),
                conditions='Retained training weeks 1–16 only; one row per forecast defender per play; native 10 Hz coordinates.',
                definition='First of two consecutive future frames with chord speed >=2 yards/s and heading >=35 degrees from final pre-pass chord, using 2- or 3-frame chords. Zero means no detected event before censoring at end of available targets.',
                training_plays=len(train), all_defender_tracks=len(tracks), tracks_beyond_one_second=len(late),
                comparable_long_tracks=len(joint), two_frame_events=int(joint.t2.gt(0).sum()), three_frame_events=int(joint.t3.gt(0).sum()),
                either_event=int(either.sum()), both_event=int(both.sum()), event_jaccard=float(both.sum()/either.sum()),
                within_two_frames_given_both=float(close.sum()/both.sum()), within_two_frames_given_either=float(close.sum()/either.sum()),
                scope='Joint eligibility requires >=2 yards/s at release with both chords. This measures definition sensitivity, not reaction time, causality, forecastability or scoring gain.')


if __name__ == '__main__':
    print(json.dumps(probe(), indent=2, allow_nan=False))
