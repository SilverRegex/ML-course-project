"""Join sealed motion-dictionary forecasts to original weekly outcomes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from study import ARMS,HERE,INPUTS,KEYS,PROTO,ROOT,check,dump,sha

sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'research/role_priority')]
from analyze_leading import squared_errors,pooled_rmse,paired_game_bootstrap
from diagnostics_routing import read_truth,checked_bytes,SNAPSHOT,SNAPSHOT_HASH


def score(run,out):
    seal=json.loads((run/'seal.json').read_bytes());fit=json.loads((run/'fit.json').read_bytes());bank=json.loads((run/'dictionary.json').read_bytes())
    check(seal['fit_sha256']==sha(run/'fit.json') and fit['protocol_sha256']==sha(HERE/'protocol.md')==PROTO and fit['dictionary_sha256']==sha(run/'dictionary.json')
          and seal['forecast_sha256']==sha(run/'forecasts.parquet') and (seal['rows'],seal['validation_sha256'])==(62758,INPUTS['validation']) and all(sha(HERE/n)==v for n,v in fit['source'].items())
          and all(sha(run/(a+'.pt'))==fit['fits'][a]['checkpoint_sha256'] for a in ARMS),'Changed fit, dictionary or forecast')
    f=pd.read_parquet(run/'forecasts.parquet');truth,ids=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)));parent=ROOT/'research/role_corridor_energy/means.parquet'
    check(sha(parent)=='30f8507cfcdc3ac2294c6a6881787efab5704d298e99d43146237f9f7adfe41b','Wrong integrated forecast');ref=pd.read_parquet(parent,columns=KEYS+['player_energy_x','player_energy_y'])
    check(f[KEYS].equals(truth[KEYS]) and ref[KEYS].equals(f[KEYS]) and np.array_equal(f[['parent_x','parent_y']].to_numpy().view('uint64'),ref[['player_energy_x','player_energy_y']].to_numpy().view('uint64')),'Original parent parity or keys failed')
    defender=truth.player_role.eq('Defensive Coverage');check(np.array_equal(f.defender,defender),'Wrong release role');y=truth[['x','y']].to_numpy();e={n:squared_errors(f[[n+'_x',n+'_y']].to_numpy()-y) for n in ('parent',*ARMS)};stats={};parts=[]
    for name,m in {'all':np.ones(len(f),bool),'week17':truth.week.eq(17),'week18':truth.week.eq(18),'receivers':~defender,'defenders':defender,'late_defenders':defender & f.frame_id.gt(10)}.items():
        g=pd.DataFrame(dict(game_id=f.game_id[m],rows=1,**{n:v[m] for n,v in e.items()})).groupby('game_id').sum();pairs={}
        for a,b in [('conditional_shape','expected_mse'),('conditional_shape','parent'),('expected_mse','parent')]:
            pairs[a+'_vs_'+b]=dict(**paired_game_bootstrap(e[a][m],e[b][m],f.game_id[m],2000,0),games_won=int((g[a]<g[b]).sum()))
        stats[name]=dict(rows=int(m.sum()),yards={n:pooled_rmse(v[m]) for n,v in e.items()},paired=pairs);parts.append(g.reset_index().assign(scope=name))
    out.mkdir(parents=True,exist_ok=False);pd.concat(parts).to_csv(out/'games.csv',index=False,float_format='%.17g');p=stats['all']['paired']
    dump(out/'result.json',dict(scores=stats,fit=fit,release=seal,class_counts=bank['training_counts'],temperature=bank['temp'],raw_sha256=ids,
        games=32,plays=1559,raw_parent_coordinates_bitwise_equal=125516,practical_promotion=p['conditional_shape_vs_parent']['improvement_yards']>=.005 and p['conditional_shape_vs_expected_mse']['ci95_low_yards']>0,
        target_reached=stats['all']['yards']['conditional_shape']<=.45,game_totals_sha256=sha(out/'games.csv'),scorer_sha256=sha(Path(__file__))))
    print(json.dumps(stats['all'],indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('run',type=Path);cli.add_argument('out',type=Path);a=cli.parse_args();score(a.run,a.out)
