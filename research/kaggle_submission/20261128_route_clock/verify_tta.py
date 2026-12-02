"""Independently rebuild coordinate RMSE and game intervals without shared score helpers."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    result = json.loads((HERE/'tta_result.json').read_bytes())
    table = pd.read_csv(HERE/'tta_games.csv')
    checks = {}
    for scope in ('all','week17','week18'):
        rows = table.loc[table.scope.eq(scope)].sort_values('game_id')
        expected = result['scores'][scope]
        rmse = {name:float(np.sqrt(rows[name].sum()/rows.rows.sum()))
                for name in ('native','reflected','averaged')}
        generator = np.random.default_rng(0)
        draws = generator.integers(len(rows),size=(2000,len(rows)))
        counts = rows.rows.to_numpy()[draws].sum(1)
        gains = (np.sqrt(rows.native.to_numpy()[draws].sum(1)/counts)
                 -np.sqrt(rows.averaged.to_numpy()[draws].sum(1)/counts))
        interval = np.quantile(gains,[.025,.975])
        delta = max(abs(rmse[name]-expected['rmse_yards'][name]) for name in rmse)
        delta = max(delta,abs(interval[0]-expected['averaged_gain']['ci95_low_yards']),
                    abs(interval[1]-expected['averaged_gain']['ci95_high_yards']),
                    abs(rmse['native']-rmse['averaged']-expected['averaged_gain']['improvement_yards']))
        if delta>1e-12 or int((rows.averaged<rows.native).sum())!=expected['games_won']:
            raise ValueError('Independent coordinate/game statistic disagrees')
        checks[scope] = dict(max_difference_yards=delta,native_rmse=rmse['native'],
            averaged_rmse=rmse['averaged'],gain=rmse['native']-rmse['averaged'],ci95=interval.tolist())
    record = dict(verified=True, source='Independent recomputation from per-game coordinate-mean squared errors',
                  checks=checks,result_sha256=hashlib.sha256((HERE/'tta_result.json').read_bytes()).hexdigest())
    (HERE/'tta_verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
