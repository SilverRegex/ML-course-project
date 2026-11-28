"""Seal the fixed physical means, then score the original weekly request universe."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fit import ARMS, GAUSSIAN_SHA, HERE, PROTO, ROOT, now, rd, read, source_hashes

KEY = rd.KEYS
PREVIOUS = 'a295a3b87514472cefb42855a58a21281d817b34a15865930f0cc1bf23731f60'
ENERGY = '30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b'
SOURCES = {'runtime/weight_interpolation/champion_gaussian_final.pt':GAUSSIAN_SHA,
           'runtime/role_corridor/role_final.pt':rd.serving.ROLE_SHA,
           'research/role_corridor/moving.pt':rd.serving.HEAD_SHA,
           'runtime/role_corridor_energy/fit/player_energy.pt':'6a7ec161ab2b55374875ebe44707b0c444b5bcd50324da29b3f5e4c9be79527d'}
NAMES = ('role_energy','parent','repeat_final','six_tokens','blend_parent','blend_repeat_final','blend_six_tokens')


def xy(frame, name):
    result = frame[[name+'_x',name+'_y']].to_numpy(dtype=np.float64)
    rd.require(np.isfinite(result).all(), name+' has nonfinite coordinates')
    return result


def seal_forecasts(root):
    archive = ROOT/'runtime/objective_transport/forecasts.parquet'
    role = ROOT/'runtime/role_corridor_energy/release/means.parquet'
    rd.require(rd.sha(archive)==PREVIOUS and rd.sha(role)==ENERGY and rd.sha(HERE/'protocol.md')==PROTO,
               'Changed immutable forecast or protocol')
    rd.require(all(rd.sha(ROOT/path)==digest for path,digest in SOURCES.items()),'Changed source weight')
    previous = pd.read_parquet(archive); role = pd.read_parquet(role).sort_values(KEY,ignore_index=True)
    rd.require(previous[KEY].equals(role[KEY]) and not role.duplicated(KEY).any(), 'Baseline key mismatch')
    keys = previous[KEY]; points = {'role_energy':xy(role,'player_energy')}; identities = {}; fit_rows = {}
    source_errors = {'role_energy':np.abs(points['role_energy']-xy(previous,'integrated')).max()}
    for arm in ARMS:
        run = root/arm; seal = read(run/'seal.json'); fit = read(run/'fit.json'); launch = read(run/'launch.json')
        rd.require(rd.sha(run/'forecasts.parquet')==seal['forecast_sha256'] and rd.sha(run/'adapter.pt')==fit['weights_sha256']
                   and rd.sha(run/'fit.json')==seal['fit_sha256'] and rd.sha(run/'launch.json')==fit['launch_sha256']
                   and launch['protocol_sha256']==PROTO and launch['source_sha256']==source_hashes()
                   and launch['packed_manifest_sha256']==rd.sha(root/'packed/manifest.json'), 'Arm seal mismatch')
        members = pd.read_parquet(run/'forecasts.parquet')
        rd.require(members[KEY].equals(keys), 'Adapted keys mismatch')
        native = xy(members,'parent'); points[arm] = xy(members,'adapted')
        if 'parent' in points:
            rd.require(np.array_equal(native,points['parent']), 'Parent changed between arms')
        points['parent'] = native
        identities[arm] = dict(seal_sha256=rd.sha(run/'seal.json'), **seal, **{'weights_sha256':fit['weights_sha256']})
        fit_rows[arm] = {name:fit[name] for name in ('parameters','updates','shuffle_sha256','parent_tensor_sha256','frames','tracks')}
        fit_rows[arm]['initial_sha256'] = launch['initial_sha256']
    rd.require(fit_rows[ARMS[0]]==fit_rows[ARMS[1]] and fit_rows[ARMS[0]]['updates']==1288, 'Unmatched training budgets')
    for arm in ('parent', *ARMS):
        points['blend_'+arm] = (points['role_energy'] + points[arm])*.5
    source_errors.update(parent=np.abs(points['parent']-xy(previous,'gaussian')).max(),
                         blend_parent=np.abs(points['blend_parent']-xy(previous,'direct_mean')).max())
    rd.require(max(source_errors.values()) <= .0002, 'Archived reference forecast mismatch')
    result = keys.copy()
    for name in NAMES:
        result[[name+'_x',name+'_y']] = points[name]
    forecast = root/'forecasts.parquet'; rd.require(not forecast.exists(),'Already sealed')
    result.to_parquet(forecast,index=False)
    rd.write_json(root/'seal.json',dict(protocol_sha256=PROTO, created=now(), models=identities, matched=fit_rows[ARMS[0]],
                  previous_sha256=PREVIOUS, energy_sha256=ENERGY, source_weights=SOURCES, score_code_sha256=rd.sha(Path(__file__)),
                  reference_max_abs_yards=source_errors, forecasts_sha256=rd.sha(forecast), rows=len(result)))


def score(root):
    sys.path[:0] = [str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
    from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors
    from diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth
    forecast = root/'forecasts.parquet'; seal = read(root/'seal.json')
    rd.require(seal['forecasts_sha256']==rd.sha(forecast) and seal['score_code_sha256']==rd.sha(Path(__file__)) and
               seal['protocol_sha256']==rd.sha(HERE/'protocol.md')==PROTO,'Changed seal or protocol')
    frame = pd.read_parquet(forecast)
    truth, raw = read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    rd.require(frame[KEY].equals(truth[KEY]) and not truth.duplicated(KEY).any() and
               (len(truth),truth[KEY[:2]].drop_duplicates().shape[0],truth.game_id.nunique())==(62758,1559,32), 'Raw key mismatch')
    label = truth[['x','y']].to_numpy(); errors = {name:squared_errors(xy(frame,name)-label) for name in NAMES}
    rd.require(abs(pooled_rmse(errors['parent'])-.47987312796291953)<.000002 and
               abs(pooled_rmse(errors['blend_parent'])-.4706903013433474)<.000002,'Parent score replay mismatch')
    scopes = dict(all=np.ones(len(truth),bool),week17=truth.week.eq(17),week18=truth.week.eq(18),
                  receivers=truth.player_role.eq('Targeted Receiver'), defenders=truth.player_role.eq('Defensive Coverage'),
                  late_defenders=truth.player_role.eq('Defensive Coverage')&truth.frame_id.gt(10))
    tables = []; stats = {}
    for scope, mask in scopes.items():
        game = truth.game_id[mask]; grouped = pd.DataFrame(dict(game_id=game.to_numpy(),rows=1,
                  **{name:val[mask] for name,val in errors.items()})).groupby('game_id').sum()
        comparisons = {}
        for prefix in ('','blend_'):
            for candidate, reference in [('six_tokens','repeat_final'),('six_tokens','parent'),('repeat_final','parent')]:
                cand, ref = prefix+candidate,prefix+reference
                comparisons[f'{cand}_vs_{ref}'] = dict(**paired_game_bootstrap(errors[cand][mask],errors[ref][mask],game.to_numpy(),2000,0),
                    wins=int((grouped[cand] < grouped[ref]).sum()), ties=int((grouped[cand] == grouped[ref]).sum()))
        tables.append(grouped.reset_index().assign(scope=scope))
        stats[scope]=dict(rows=int(mask.sum()),games=len(grouped),
                          rmse_yards={name:pooled_rmse(val[mask]) for name,val in errors.items()}, paired=comparisons)
    dest = root/'score'; dest.mkdir(exist_ok=False); totals=dest/'games.csv'
    pd.concat(tables,ignore_index=True).to_csv(totals,index=False,float_format='%.17g')
    all_games=stats['all']; comparisons=all_games['paired']
    rd.write_json(dest/'result.json',dict(protocol_sha256=PROTO, created=now(),seal_sha256=rd.sha(root/'seal.json'),
                  code_sha256=rd.sha(Path(__file__)),games_sha256=rd.sha(totals),raw_sha256=raw,rows=62758,plays=1559,games=32,
                  scopes=stats, target_met=all_games['rmse_yards']['blend_six_tokens']<=.45,
                  advance=comparisons['blend_six_tokens_vs_blend_parent']['improvement_yards']>=.005 and
                  comparisons['blend_six_tokens_vs_blend_repeat_final']['ci95_low_yards']>0))
    print(json.dumps(all_games,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('seal','score')); parser.add_argument('root',type=Path)
    args = parser.parse_args(); (seal_forecasts if args.action=='seal' else score)(args.root)
