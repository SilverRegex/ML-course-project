"""Apply the frozen reflection decision after all input-only forecasts are sealed."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT/'runtime/kaggle/route_clock0468095'
KEYS = ['game_id','play_id','nfl_id','frame_id']
sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'src')]
from analyze_leading import paired_game_bootstrap


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    blocks = []
    seals = {}
    for week in (17,18):
        for part in range(4):
            directory = RUN/'tta'/f'week{week}_part{part}'
            seal = json.loads((directory/'seal.json').read_bytes())
            if (seal['week'],seal['part'],seal['parts']) != (week,part,4):
                raise ValueError('Wrong shard membership')
            if sha(directory/'forecasts.parquet') != seal['points_sha256'] or not seal['outcome_reads_denied']:
                raise ValueError('Unsealed forecasts')
            if seal['protocol_sha256'] != sha(HERE/'protocol.md'):
                raise ValueError('Changed pre-fit selection rule')
            frame = pd.read_parquet(directory/'forecasts.parquet')
            if len(frame)!=seal['rows'] or not frame.week.eq(week).all():
                raise ValueError('Wrong shard rows')
            blocks.append(frame)
            seals[str(directory.relative_to(ROOT))] = sha(directory/'seal.json')
    frame = pd.concat(blocks,ignore_index=True).sort_values(KEYS,ignore_index=True)
    if len(frame)!=62758 or frame.duplicated(KEYS).any() or frame.game_id.nunique()!=32:
        raise ValueError('Incomplete development coverage')
    reference = pd.read_parquet(ROOT/'research/route_clock_serving/raw/points.parquet').sort_values(KEYS,ignore_index=True)
    if not frame[KEYS].equals(reference[KEYS]):
        raise ValueError('Original release request keys differ')
    delta = float(np.abs(frame[['native_x','native_y']].to_numpy()-reference[['candidate_x','candidate_y']].to_numpy()).max())
    if delta > 1e-12:
        raise ValueError('Native candidate identity differs')
    forecast = RUN/'tta_forecasts.parquet'
    if forecast.exists():
        sealed = json.loads((HERE/'tta_seal.json').read_bytes())
        if sha(forecast) != sealed['points_sha256'] or not pd.read_parquet(forecast).equals(frame):
            raise ValueError('Existing sealed forecast changed')
    else:
        frame.to_parquet(forecast,index=False)
        (HERE/'tta_seal.json').write_text(json.dumps(dict(points_sha256=sha(forecast),shards=seals,
            rows=len(frame),protocol_sha256=sha(HERE/'protocol.md')),indent=2)+'\n')
    truths = [pd.read_csv(ROOT/f'data/raw/train/output_2023_w{week}.csv',usecols=KEYS+['x','y']).assign(week=week)
              for week in (17,18)]
    truth = pd.concat(truths,ignore_index=True).sort_values(KEYS,ignore_index=True)
    if not frame[KEYS+['week']].equals(truth[KEYS+['week']]):
        raise ValueError('Original outcome keys differ')
    actual = truth[['x','y']].to_numpy()
    errors = {name:((frame[[name+'_x',name+'_y']].to_numpy()-actual)**2).mean(1)
              for name in ('native','reflected','averaged')}
    scores = {}
    tables = []
    for name,mask in {'all':np.ones(len(frame),bool),'week17':frame.week.eq(17),'week18':frame.week.eq(18)}.items():
        summary = dict(rows=int(mask.sum()),games=int(frame.loc[mask,'game_id'].nunique()),
            rmse_yards={key:float(np.sqrt(value[mask].mean())) for key,value in errors.items()},
            averaged_gain=paired_game_bootstrap(2*errors['averaged'][mask],2*errors['native'][mask],
                                                frame.loc[mask,'game_id'],resamples=2000,seed=0))
        games = pd.DataFrame({'game_id':frame.loc[mask,'game_id'].to_numpy(),'rows':1,
                             **{key:value[mask] for key,value in errors.items()}}).groupby('game_id').sum()
        summary['games_won'] = int((games.averaged < games.native).sum())
        scores[name] = summary
        tables.append(games.reset_index().assign(scope=name))
    main = scores['all']
    gates = dict(pooled_gain=main['averaged_gain']['improvement_yards']>0,
                 positive_lower=main['averaged_gain']['ci95_low_yards']>0,
                 both_weeks=all(scores[name]['averaged_gain']['improvement_yards']>0 for name in ('week17','week18')))
    result = dict(scores=scores,gates=gates,selected='averaged' if all(gates.values()) else 'native',
                  native_max_coordinate_difference_yards=delta,protocol_sha256=sha(HERE/'protocol.md'),
                  forecast_sha256=sha(forecast),selection_bias='Repeatedly examined development games; no unbiased test claim')
    pd.concat(tables,ignore_index=True).to_csv(HERE/'tta_games.csv',index=False,float_format='%.17g')
    (HERE/'tta_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
