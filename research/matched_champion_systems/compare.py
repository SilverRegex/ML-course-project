"""A fixed 2x2 comparison using original field coordinates; no model or blend fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEY = ['game_id', 'play_id', 'nfl_id', 'frame_id']
SOURCES = {
    'ordinary': ('research/landmark_control_replay/raw/points.parquet', '1bed1258139bd64de151a8f3d1e4c24da2aafc94940462d3cc2ed3d06c74f4c0'),
    'long': ('research/route_clock_serving/raw/points.parquet', '67786c5bb18a5e7b3c3413ce263e45e5c71d94e96d12d812b02a67997e601502'),
    'huber': ('runtime/discovery_slices/champion_temporal_huber/evaluation/final_predictions.parquet', '77b1aaec7ef4a8a741517faaf5acd4093fa3b0b7b38f5a4de244953bf6941bae'),
    'labels17': ('data/raw/train/output_2023_w17.csv', '7c9e00893a65633f31ea889433da1f0049505ec0aaf1b82d1e3f2351e37fa983'),
    'labels18': ('data/raw/train/output_2023_w18.csv', 'f41227db6b7499044619acbc49d4018f81f2fdd3bb26d2f5216f226f84c3825d'),
    'roster': ('research/role_corridor/forecasts.parquet', 'bd82a23d764fbefe7cc958518309128a4af44d2d381fea4412ba27f37c0ac1d0'),
}
PAIRS = {
    'full_vs_three_original': ('long_role', 'ordinary_huber'),
    'long_history_with_role': ('long_role', 'ordinary_role'),
    'long_history_with_huber': ('long_huber', 'ordinary_huber'),
    'role_with_long_history': ('long_role', 'long_huber'),
    'role_with_ordinary_history': ('ordinary_role', 'ordinary_huber'),
    'huber_vs_gaussian_single_seed0': ('huber', 'gaussian'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def data():
    paths = {k: ROOT / name for k, (name, _) in SOURCES.items()}
    for k, path in paths.items():
        require(sha(path) == SOURCES[k][1], f'Changed input: {path}')
    def index(frame):
        return frame.set_index(KEY, verify_integrity=True).sort_index()
    y = index(pd.concat([pd.read_csv(paths[f'labels{w}'], usecols=KEY+['x','y'], float_precision='round_trip').assign(week=w) for w in (17,18)]))
    take = {}
    for k in ('ordinary','long','huber','roster'):
        frame = index(pd.read_parquet(paths[k]))
        require(frame.index.equals(y.index) and np.array_equal(y.week, frame.week), 'Raw keys/week differ: '+k)
        take[k] = frame
    require((len(y),len(y.index.droplevel([2,3]).unique()),y.index.get_level_values('game_id').nunique())==(62758,1559,32),'Unexpected population')
    def xy(k, name):
        v = take[k][[name+'_x', name+'_y']].to_numpy(dtype=np.float64)
        require(np.isfinite(v).all(), 'Nonfinite member: '+k+'/'+name)
        return v
    role=xy('long','role'); huber=xy('huber','pred')
    require(np.array_equal(role, xy('ordinary','integrated')), 'Role member changed across replays')
    require(np.max(abs(huber-xy('roster','original_champion'))) < 2e-6, 'Wrong original Huber member')
    forecasts={'huber':huber,'gaussian':xy('ordinary','seed0')}
    for clock in ('ordinary','long'):
        mean=(xy(clock,'seed0')+xy(clock,'seed1'))*.5
        for member, points in [('huber',huber),('role',role)]:
            forecasts[f'{clock}_{member}']=(mean+points)*.5
        require(np.array_equal(forecasts[f'{clock}_role'],xy(clock,'candidate')), 'Sealed mean did not replay')
    require(set(take['roster'].player_role)=={'Defensive Coverage','Targeted Receiver'},'Unexpected roles')
    return y,forecasts,take['roster'].player_role


def analyze(out):
    y,forecasts,roles=data(); target=y[['x','y']].to_numpy()
    errors=pd.DataFrame({n: ((v-target)**2).sum(1) for n,v in forecasts.items()},index=y.index)
    errors['coordinates']=2
    scopes={'all':np.ones(len(y),bool),'week17':y.week==17,'week18':y.week==18,
            'late_defenders':(roles=='Defensive Coverage') & (y.index.get_level_values('frame_id')>10)}
    results={}; frames=[]
    for name,scope in scopes.items():
        table=errors[scope].groupby('game_id').sum(); count=table.coordinates.to_numpy(); n=len(count)
        idx=np.random.default_rng(0).integers(n,size=(2000,n)); den=count[idx].sum(1)
        mse={k: float(table[k].sum()/count.sum()) for k in forecasts}; rmse={k: float(np.sqrt(v)) for k,v in mse.items()}
        draw={k: np.sqrt(table[k].to_numpy()[idx].sum(1)/den) for k in forecasts}
        gains={}; single_game={k: np.sqrt(table[k].to_numpy()/count) for k in forecasts}
        def record(point,distribution,individual):
            return {'gain_yards':float(point),'ci95':np.quantile(distribution,[.025,.975]).tolist(),
                    'positive_games':int((individual>0).sum())}
        for contrast,(a,b) in PAIRS.items():
            gains[contrast]=record(rmse[b]-rmse[a],draw[b]-draw[a],single_game[b]-single_game[a])
        def interaction(r):
            return (r['long_huber']-r['long_role'])-(r['ordinary_huber']-r['ordinary_role'])
        gains['role_gain_difference_long_minus_ordinary']=record(interaction(rmse),interaction(draw),interaction(single_game))
        hist=.5*((mse['ordinary_huber']-mse['long_huber'])+(mse['ordinary_role']-mse['long_role']))
        role=.5*((mse['ordinary_huber']-mse['ordinary_role'])+(mse['long_huber']-mse['long_role']))
        require(abs(hist+role-(mse['ordinary_huber']-mse['long_role']))<1e-14,'Non-additive allocation')
        results[name]=dict(rows=int(count.sum()/2),games=n,rmse_yards=rmse,contrasts=gains,
                           symmetric_mse_gain_yards2={'long_history':hist,'role_package':role})
        frames.append(table.reset_index().assign(scope=name))
    for name,expected in [('huber',.47903334227097266),('gaussian',.4798731279591866),('ordinary_role',.4693532645212786),('long_role',.4680945762116238)]:
        require(abs(results['all']['rmse_yards'][name]-expected)<1e-12,'Changed numerical anchor: '+name)
    out.mkdir(parents=True,exist_ok=False); pd.concat(frames).to_csv(out/'games.csv',index=False,float_format='%.17g')
    result={'protocol_sha256':sha(HERE/'protocol.md'),'code_sha256':sha(Path(__file__)),'input_sources':SOURCES,
            'game_sums_sha256':sha(out/'games.csv'),'bootstrap':{'resamples':2000,'seed':0},'scopes':results}
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(results['all'],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('output',type=Path); analyze(parser.parse_args().output)
