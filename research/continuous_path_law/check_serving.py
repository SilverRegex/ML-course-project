"""Smoke-test the isolated mean-only inference interface, one raw play per game."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import FREEZE, HERE, check, configure, dump, read, release, sha
from research.continuous_path_law.serve import ContinuousPointPredictor
from research.seed_objective_ensemble.replay import request


def run(seed):
    _, dest = configure(seed)
    bundle = HERE/'fixed_final'/f'seed_{seed}'
    fit = read(bundle/'fit.json')
    check(fit['freeze'] == sha(FREEZE), 'Wrong head freeze')
    predictor = ContinuousPointPredictor(release.serving.RoleCorridorPredictor(),bundle/'continuous.pt',fit['arms']['continuous']['checkpoint'])
    roster, hashes = release.roster('validation')
    fixture = roster.sort_values(release.KEYS[:2]).drop_duplicates('game_id')
    rng = np.random.default_rng(7519)
    tables = []
    for week, group in fixture.groupby('week'):
        raw = release.raw_table('input',week,group,hashes)
        for (game,play), observed in raw.groupby(release.KEYS[:2]):
            requests, observations = request(game,play,observed,rng)
            table = requests.copy()
            table[['x','y']] = predictor.predict(requests,observations).to_numpy()
            tables.append(table)
    sealed = read(dest/'sealed.json')
    check(sha(dest/'means.parquet') == sealed['artifacts']['means.parquet'],'Changed sealed reference')
    expected = pd.read_parquet(dest/'means.parquet',columns=release.KEYS+['continuous_x','continuous_y'])
    checked = pd.concat(tables).merge(expected,on=release.KEYS,how='left',validate='one_to_one')
    delta = float(np.abs(checked[['x','y']].to_numpy()-checked[['continuous_x','continuous_y']].to_numpy()).max())
    check(len(tables)==32 and delta<=2e-4,'Isolated mean-only serving mismatch')
    receipt = dict(seed=seed,plays=len(tables),rows=len(checked),max_coordinate_difference_yards=delta,
                   shuffled_seed=7519,checkpoint=fit['arms']['continuous']['checkpoint'],sealed_forecast=sealed['artifacts']['means.parquet'],
                   source=sha(Path(__file__)),serving=sha(HERE/'serve.py'))
    dump(bundle/'serving_check.json',receipt)
    print(receipt,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=range(3))
    run(parser.parse_args().seed)
