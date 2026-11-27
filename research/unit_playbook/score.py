"""Independently join the frozen predictions to all original development labels."""
import json
import numpy as np
import pandas as pd
from core import HERE,RUN,ROOT,KEY,ARMS,compare,check,raw_labels,sha,write,squared_errors


def score():
    receipt=json.loads((HERE/'forecast_receipt.json').read_bytes());check(HERE/'seal.json',receipt['seal_sha256']);path=RUN/'predictions.parquet';check(path,receipt['forecasts_sha256']);f=pd.read_parquet(path)
    raw,hashes=raw_labels((17,18));pd.testing.assert_frame_equal(f[KEY+['week']],raw[KEY+['week']],check_dtype=False);assert len(f)==62758 and f.game_id.nunique()==32
    target=raw[['x','y']].to_numpy();errors={a:squared_errors(f[[a+'_x',a+'_y']].to_numpy()-target) for a in ('champion',*ARMS)}
    for a in ARMS:np.testing.assert_array_equal(errors[a][~f.defender],errors['champion'][~f.defender])
    masks={'all':np.ones(len(f),bool),'defenders':f.defender,'late_defenders':f.defender&(f.frame_id>10),'receivers':~f.defender,'week17':f.week==17,'week18':f.week==18}
    pairs=[('unit','pooled'),('unit','shuffled'),('pooled','shuffled')]+[(a,'champion') for a in ARMS];sc={k:compare({a:x[m] for a,x in errors.items()},f.game_id[m],pairs) for k,m in masks.items()}
    sums=pd.DataFrame(errors).assign(game_id=f.game_id,rows=1).groupby('game_id').sum();sums.to_csv(HERE/'games.csv',float_format='%.17g')
    primary=sc['all']['pairs'];pre=json.loads((HERE/'preflight.json').read_bytes());go=pre['positive_over_both'] and all(primary[k]['ci95_low_yards']>0 for k in ('unit_vs_pooled','unit_vs_shuffled')) and primary['unit_vs_champion']['improvement_yards']>0
    write(HERE/'results.json',dict(scores=sc,pursue=bool(go),training_preflight_positive=pre['positive_over_both'],forecast_receipt_sha256=sha(HERE/'forecast_receipt.json'),raw_targets_sha256=hashes,game_sums_sha256=sha(HERE/'games.csv')))
    print(json.dumps(dict(rmse=sc['all']['rmse_yards'],vs_pooled=primary['unit_vs_pooled'],vs_shuffled=primary['unit_vs_shuffled'],pursue=go),indent=2))


if __name__=='__main__':score()
