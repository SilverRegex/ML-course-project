"""Pack pinned weekly observations once; only training packs contain labels."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.context_suffix.run import GAUSSIAN_SHA, gaussian, rd


def pack_week(week, dest, group, files, norm):
    training = week <= 16
    keys = rd.KEYS
    raw = rd.raw_table('input', week, group, files)
    if training:
        labels = rd.raw_table('output', week, group, files).sort_values(keys, ignore_index=True)
        indices = labels.groupby(keys[:2], sort=False).indices
        label_xy = labels[['x', 'y']].to_numpy()
        label_ids = labels.nfl_id.to_numpy()
        label_steps = labels.frame_id.to_numpy()
    inputs, track_rows, anchors, signs, lengths, displacements = [], [], [], [], [], []
    for game, play_id, play in rd.observed_plays(raw, group):
        inputs.append(rd.serving.encode(play, norm))
        count, horizon = play.targets, play.horizon
        track_ids = play.ids[:count]
        anchor = play.release[:count]
        sign = -1 if play.left else 1
        anchors.append(anchor)
        track_rows.append(np.column_stack((np.full(count, game), np.full(count, play_id), track_ids)))
        signs.extend([sign] * count)
        lengths.extend([horizon] * count)
        if training:
            index = indices[game, play_id]
            rd.require(np.array_equal(label_ids[index], np.repeat(track_ids, horizon)) and
                       np.array_equal(label_steps[index], np.tile(np.arange(1, horizon+1), count)), 'Label/request mismatch')
            padded = np.zeros((count, 48, 2), np.float32)
            padded[:, :horizon] = (label_xy[index].reshape(count, horizon, 2) - anchor[:, None]) * sign
            displacements.append(padded)
    arrays = {name: torch.cat([entry[name] for entry in inputs]).numpy() for name in inputs[0]}
    arrays.update(keys=np.concatenate(track_rows), release=np.concatenate(anchors), sign=np.array(signs, np.int8),
                  horizon=np.array(lengths, np.int64))
    if training:
        rd.require(len(labels) == sum(lengths), 'Unexpected training label count')
        arrays['displacement'] = np.concatenate(displacements)
    path = dest / f'week_{week:02}.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    identities = {path: digest for path, digest in files.items() if path.endswith(f'_w{week:02}.csv') and
                  ('input_' in path or training)}
    return dict(week=week, games=int(group.game_id.nunique()), plays=len(inputs), tracks=len(lengths),
                frames=sum(lengths), raw_sha256=identities, sha256=rd.sha(path), bytes=path.stat().st_size)


def run(dest, workers):
    rd.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Pack on CPU')
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    _, norm = gaussian()
    weeks = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
        jobs = []
        for split in ('training', 'validation'):
            roster, files = rd.roster(split)
            for week, group in roster.groupby('week'):
                jobs.append(pool.submit(pack_week, int(week), dest, group, files, norm))
        for job in as_completed(jobs):
            row = job.result()
            weeks.append(row)
            print(f'{len(weeks)}/18 packed: week {row["week"]}, {row["plays"]} plays', flush=True)
    weeks.sort(key=lambda row: row['week'])
    for group, expected in ((weeks[:16], (240,12544,40981,498849)), (weeks[16:], (32,1559,5038,62758))):
        rd.require(tuple(sum(row[name] for row in group) for name in ('games','plays','tracks','frames')) == expected,
                   'Unexpected roster totals')
    rd.write_json(dest/'manifest.json', dict(weeks=weeks, pack_sha256=rd.sha(Path(__file__)),
                  protocol_sha256=rd.sha(HERE/'protocol.md'), gaussian_sha256=GAUSSIAN_SHA,
                  split_sha256=rd.SPLIT_SHA, source_manifest_sha256=rd.MANIFEST_SHA))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    run(args.dest, args.workers)
