"""Score only the sealed original-key forecast table and the fixed paired contrasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay import ARCHIVE, ARMS, HERE, PROTO, REFERENCE, ROOT, check, dump, fits, rd, read, sha
from analyze_leading import paired_game_bootstrap, pooled_rmse, squared_errors
from research.role_priority.diagnostics_routing import SNAPSHOT, SNAPSHOT_HASH, checked_bytes, read_truth


def xy(frame,name):
    return frame[[name+'_x',name+'_y']].to_numpy(dtype=np.float64)


def score(root):
    check(root.resolve().is_relative_to(HERE),'Keep output local'); matched=fits(root)
    seal=read(root/'replay/seal.json'); path=root/'replay/forecasts.parquet'
    check(seal['protocol']==PROTO and seal['landlock_abi']>0 and len(seal['denied'])==5 and
          seal['forecast_sha256']==sha(path) and sha(ARCHIVE)==REFERENCE and
          all(sha(ROOT/name)==value for name,value in seal['sources'].items()) and
          all(seal['fits_sha256'][arm]==sha(root/arm/'fit.json') for arm in ARMS),'Changed replay or sources')
    table=pd.read_parquet(path); previous=pd.read_parquet(ARCHIVE)
    check(table[rd.KEYS].equals(previous[rd.KEYS]) and not table.duplicated(rd.KEYS).any(),'Wrong archived keys')
    parity={name:float(np.abs(xy(table,name)-xy(previous,baseline)).max()) for name,baseline in
            [('original','gaussian'),('role_energy','integrated'),('pair_original','direct_mean')]}
    check(max(parity.values())<=.0002,'Changed frozen predictions')
    for name in ('original',*ARMS):
        check(np.array_equal(.5*(xy(table,name)+xy(table,'role_energy')),xy(table,'pair_'+name)),'Unequal blend')
    truth,hashes=read_truth(json.loads(checked_bytes(SNAPSHOT,SNAPSHOT_HASH)))
    check(table[rd.KEYS+['week']].equals(truth[rd.KEYS+['week']]) and
          np.array_equal(table.horizon,truth.groupby(rd.KEYS[:2]).frame_id.transform('max')),'Raw release/label coverage differs')
    names=('original','average','routed','role_energy','pair_original','pair_average','pair_routed')
    labels=truth[['x','y']].to_numpy(); errors={name:squared_errors(xy(table,name)-labels) for name in names}
    defender=truth.player_role.eq('Defensive Coverage')
    subsets=dict(all=np.ones(len(truth),bool),week17=truth.week.eq(17),week18=truth.week.eq(18),
                 receivers=truth.player_role.eq('Targeted Receiver'),defenders=defender,late_defenders=defender&table.frame_id.gt(10),
                 short_flight=table.horizon.le(15),long_flight=table.horizon.gt(15))
    stats={}; games=[]
    for scope,mask in subsets.items():
        group=table.game_id[mask].to_numpy(); totals=pd.DataFrame(dict(game_id=group,rows=1,**{name:value[mask] for name,value in errors.items()})).groupby('game_id').sum()
        games.append(totals.reset_index().assign(scope=scope)); rmse={name:pooled_rmse(value[mask]) for name,value in errors.items()}; pairs={}
        for prefix in ('','pair_'):
            for candidate,reference in [('routed','average'),('routed','original'),('average','original')]:
                first,second=prefix+candidate,prefix+reference
                pairs[first+'_vs_'+second]=dict(**paired_game_bootstrap(errors[first][mask],errors[second][mask],group,2000,0),
                                                wins=int((totals[first]<totals[second]).sum()))
        stats[scope]=dict(rows=int(mask.sum()),plays=len(table.loc[mask,rd.KEYS[:2]].drop_duplicates()),
                          games=len(totals),rmse_yards=rmse,paired=pairs)
    all_rows=stats['all']; check(abs(all_rows['rmse_yards']['pair_original']-.4706903013433474)<=.000002,'Wrong fixed-pair score')
    control=all_rows['paired']['pair_routed_vs_pair_average']; baseline=all_rows['paired']['pair_routed_vs_pair_original']
    dest=root/'scored'; dest.mkdir(exist_ok=False); pd.concat(games).to_csv(dest/'games.csv',index=False,float_format='%.17g')
    result=dict(protocol_sha256=PROTO,seal_sha256=sha(root/'replay/seal.json'),score_sha256=sha(Path(__file__)),
                raw_sha256=hashes, archive_sha256=REFERENCE, baseline_max_abs_yards=parity,fit=matched,scores=stats,
                gates=dict(full_training_warranted=baseline['improvement_yards']>=.001 and control['ci95_low_yards']>0,
                           practical_gain_reached=baseline['improvement_yards']>=.005, absolute_target_reached=all_rows['rmse_yards']['pair_routed']<=.45),
                games_sha256=sha(dest/'games.csv'))
    dump(dest/'result.json',result); print(json.dumps(dict(all=all_rows,gates=result['gates']),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('root',type=Path);score(parser.parse_args().root)
