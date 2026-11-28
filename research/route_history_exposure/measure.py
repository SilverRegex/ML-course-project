"""Describe fixed model contrasts by available release history; no training or reweighting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']
PREVIOUS = 'research/landmark_control_replay/raw/points.parquet'
LONG = 'runtime/route_progress_clock/monitor/final/comparison/forecasts.parquet'
FILES = {
    PREVIOUS: '1bed1258139bd64de151a8f3d1e4c24da2aafc94940462d3cc2ed3d06c74f4c0',
    LONG: 'da4596d8da4b4a4756ee7b8a5cf8c44f930818e04ce1fe356b42f9a69bbed289',
    'data/raw/train/input_2023_w17.csv': 'c44be941c5072c786cdbdd9f7b1bd66fe3ee64f840ee6f355bc3691dc2def1da',
    'data/raw/train/input_2023_w18.csv': 'ead5883c9d27d4c7e7c2f9162649d23a06f83a0b7b27a70ad117d4dcc99541f2',
    'data/raw/train/output_2023_w17.csv': '7c9e00893a65633f31ea889433da1f0049505ec0aaf1b82d1e3f2351e37fa983',
    'data/raw/train/output_2023_w18.csv': 'f41227db6b7499044619acbc49d4018f81f2fdd3bb26d2f5216f226f84c3825d',
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(frame):
    return frame.set_index(KEY + ['week'], verify_integrity=True).sort_index()


def read_week(week):
    data = ROOT / 'data/raw/train'
    obs = pd.read_csv(data / f'input_2023_w{week}.csv', usecols=KEY)
    check(not obs.duplicated(KEY).any(), 'Duplicate tracking row')
    lengths = obs.groupby(KEY[:3]).frame_id.agg(['min', 'max', 'size'])
    check((lengths['min'] == 1).all() and (lengths['max'] == lengths['size']).all(), 'History gap')
    per_play = lengths['size'].groupby(level=[0, 1]).agg(['min', 'max'])
    check(per_play['min'].equals(per_play['max']), 'Asynchronous roster')
    y = pd.read_csv(data / f'output_2023_w{week}.csv', usecols=KEY + ['x', 'y'], float_precision='round_trip')
    joined = y.join(per_play['max'].rename('history'), on=KEY[:2], validate='many_to_one').assign(week=week)
    check(joined.history.notna().all(), 'Unmatched target play')
    return joined


def range_summary(values):
    return {'min': float(np.min(values)), 'median': float(np.median(values)), 'max': float(np.max(values))}


def run(out):
    for name, expected in FILES.items():
        with (ROOT / name).open('rb') as stream:
            check(hashlib.file_digest(stream, 'sha256').hexdigest() == expected, f'Changed source: {name}')
    truth = indexed(pd.concat([read_week(w) for w in (17, 18)]))
    old, new = [indexed(pd.read_parquet(ROOT / p)) for p in (PREVIOUS, LONG)]
    for frame in (old, new):
        check(frame.index.equals(truth.index), 'Forecast roster differs from raw outcomes')
    check(len(truth) == 62758 and len(truth.index.droplevel([2, 3, 4]).unique()) == 1559, 'Unexpected cohort')
    y = truth[['x', 'y']].to_numpy()
    def xy(df, name):
        v = df[[f'{name}_x', f'{name}_y']].to_numpy()
        check(np.isfinite(v).all(), f'Nonfinite series: {name}')
        return v
    s0, s1 = xy(old, 'seed0'), xy(old, 'seed1')
    t0, t1 = xy(new, 'route_time_seed0'), xy(new, 'route_time_seed1')
    role = xy(old, 'integrated')
    baseline, candidate = xy(old, 'candidate'), xy(new, 'time_with_integrated')
    check(np.max(abs(baseline - (.25*s0+.25*s1+.5*role))) < 1e-10, 'Old blend formula changed')
    check(np.max(abs(candidate - (.25*t0+.25*t1+.5*role))) < 1e-6, 'New blend formula changed')
    models = {'served': (baseline,candidate), 'gaussian_average': ((s0+s1)/2, (t0+t1)/2),
              'gaussian_seed0': (s0,t0), 'gaussian_seed1': (s1,t1)}
    games, game = np.unique(truth.index.get_level_values('game_id'), return_inverse=True)
    check(len(games) == 32 and np.isfinite(y).all(), 'Missing games or coordinates')
    h = truth.history.to_numpy(dtype=int)
    draws = np.random.default_rng(0).integers(0,32,(2000,32))
    report, records, differences = {}, [], {}
    def interval(samples, supported):
        return np.quantile(samples[np.isfinite(samples)], [.025,.975]).tolist() if supported >= 10 else None
    for label, mask in {'all': np.ones(len(y), bool), 'short': h<=20, 'long': h>20}.items():
        count = np.bincount(game[mask], minlength=32)
        supported = int((count > 0).sum()); k = count[draws].sum(1); ok = k > 0
        ids = truth[mask].reset_index().drop_duplicates(KEY[:2]); n = np.minimum(ids.history.to_numpy(), 20)
        capped = np.minimum(ids.history.to_numpy(), 39)
        # The final token consumes 15 samples, right-aligned. Fractional time mixes two adjacent raw frames.
        oldest_age = (np.minimum(n,15)-1)*(capped-1)/np.maximum(n-1,1)
        used_older = oldest_age > 19 + 1e-9
        part = dict(rows=int(count.sum()), plays=len(ids), games=supported,
                    plays_with_receptive_input_before_last_20=int(used_older.sum()),
                    oldest_sample_age_frames_across_plays=range_summary(oldest_age),
                    oldest_native_age_frames_across_plays=range_summary(np.minimum(n,15)-1),
                    bootstrap_draws_without_rows=int((~ok).sum()), models={})
        differences[label] = {}
        for name, (a,b) in models.items():
            totals = [np.bincount(game[mask], weights=np.sum((v[mask]-y[mask])**2, axis=1), minlength=32) for v in (a,b)]
            prev, longer = [float(np.sqrt(v.sum()/(2*count.sum()))) for v in totals]
            dist = np.full(2000, np.nan)
            dist[ok] = (np.sqrt(totals[0][draws[ok]].sum(1)/(2*k[ok])) - np.sqrt(totals[1][draws[ok]].sum(1)/(2*k[ok])))
            differences[label][name] = dist
            part['models'][name] = dict(native=prev, long_clock=longer, gain=prev-longer, ci95=interval(dist,supported))
            records.extend((label,name,int(g),int(c),float(x),float(z)) for g,c,x,z in zip(games,count,*totals, strict=True))
        report[label]=part
    contrast = {}
    for name in models:
        sample = differences['long'][name] - differences['short'][name]
        contrast[name] = dict(gain_difference=report['long']['models'][name]['gain']-report['short']['models'][name]['gain'],
                              ci95=interval(sample,min(report['short']['games'],report['long']['games'])),
                              missing_draws=int(np.isnan(sample).sum()))
    check(abs(report['all']['models']['served']['long_clock']-.4680945764880564)<1e-12,'Campaign score mismatch')
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(records, columns=['stratum','model','game_id','rows','native_sse','long_clock_sse']).to_csv(out/'games.csv',index=False)
    result = dict(protocol_sha256=hashlib.sha256((HERE/'protocol.md').read_bytes()).hexdigest(), files=FILES,
                  scores=report, long_minus_short_gain=contrast, bootstrap_game_draws=2000, seed=0)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for name,r in report.items():
        print(name,r['plays'],r['rows'],r['games'],r['plays_with_receptive_input_before_last_20'],r['models']['served'])
    print('long minus short',contrast['served'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('output',type=Path); run(p.parse_args().output)
